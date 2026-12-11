import gc
import json
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from typing import Any, Literal

import psutil

from .base import (
    BaseVideoEngine, GenerationRequest, GenerationResult, MemoryStats, StageTimings,
    prepare_square_image,
)
from .wan_lite import _time_method, export_video_mp4


@dataclass
class LTXLiteConfig:
    checkpoint_repo: str = "Lightricks/LTX-Video"
    checkpoint_filename: str = "ltxv-2b-0.9.8-distilled.safetensors"
    text_encoder_id: str = "city96/t5-v1_1-xxl-encoder-bf16"
    scheduler_repo: str = "Lightricks/LTX-Video-0.9.5"
    quantization: Literal["none", "qfloat8", "qint8"] = "qfloat8"
    quantize_transformer: bool = False
    quantize_text_encoder: bool = True
    decode_timestep: float = 0.05
    decode_noise_scale: float = 0.025
    enable_vae_tiling: bool = True
    enable_cpu_offload: bool = True


class LTXLiteEngine(BaseVideoEngine):
    def __init__(self, config: LTXLiteConfig) -> None:
        self.config = config
        self.pipe: Any = None
        self._model_load_sec = 0.0

    def load(self) -> None:
        if self.pipe is not None:
            return
        t0 = time.perf_counter()
        import torch
        from diffusers import (
            AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXImageToVideoPipeline,
            LTXVideoTransformer3DModel,
        )
        from huggingface_hub import hf_hub_download
        from transformers import T5EncoderModel, T5Tokenizer

        cfg = self.config
        single_file = hf_hub_download(cfg.checkpoint_repo, cfg.checkpoint_filename)
        qtype = None
        if cfg.quantization in {"qfloat8", "qint8"}:
            from optimum.quanto import freeze, qfloat8, qint8, quantize

            qtype = qfloat8 if cfg.quantization == "qfloat8" else qint8

        transformer = LTXVideoTransformer3DModel.from_single_file(single_file, torch_dtype=torch.bfloat16)
        if qtype is not None and cfg.quantize_transformer:
            quantize(transformer, weights=qtype)
            freeze(transformer)
            gc.collect()
        vae = AutoencoderKLLTXVideo.from_single_file(single_file, torch_dtype=torch.bfloat16)
        text_encoder = T5EncoderModel.from_pretrained(cfg.text_encoder_id, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        tokenizer = T5Tokenizer.from_pretrained(cfg.text_encoder_id)
        if qtype is not None and cfg.quantize_text_encoder:
            quantize(text_encoder, weights=qtype)
            freeze(text_encoder)
            gc.collect()
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(cfg.scheduler_repo, subfolder="scheduler")
        pipe = LTXImageToVideoPipeline(
            scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, transformer=transformer,
        )
        if cfg.enable_vae_tiling:
            pipe.vae.enable_tiling()
        if cfg.enable_cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        gc.collect()
        self.pipe = pipe
        self._model_load_sec = time.perf_counter() - t0

    def generate(self, req: GenerationRequest) -> GenerationResult:
        pipe = self.pipe
        if pipe is None:
            raise RuntimeError("Load the engine before generating a video.")
        import torch

        cuda = torch.cuda.is_available()

        def clock() -> float:
            if cuda:
                torch.cuda.synchronize()
            return time.perf_counter()

        start = clock()
        gib = 1024**3
        free_ram = psutil.virtual_memory().available / gib
        free_vram = torch.cuda.mem_get_info()[0] / gib if cuda else 0.0
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        img = prepare_square_image(req.image_path, req.width, req.height)
        generator = torch.Generator(device="cuda" if cuda else "cpu").manual_seed(req.seed)
        with ExitStack() as stack:
            encode = stack.enter_context(_time_method(pipe, "encode_prompt", clock))
            decode = stack.enter_context(_time_method(pipe.vae, "decode", clock))
            call_start = clock()
            output = pipe(
                image=img, prompt=req.prompt, negative_prompt=req.negative_prompt or None,
                width=req.width, height=req.height, num_frames=req.num_frames, frame_rate=req.fps,
                num_inference_steps=req.num_inference_steps, guidance_scale=req.guidance_scale,
                decode_timestep=self.config.decode_timestep, decode_noise_scale=self.config.decode_noise_scale,
                generator=generator, output_type="np", return_dict=True,
            )
            call_sec = clock() - call_start
        post_start = time.perf_counter()
        path = export_video_mp4(output.frames[0], req.output_path, fps=req.fps)
        end = time.perf_counter()
        timings = StageTimings(self._model_load_sec, encode[0], max(0.0, call_sec - encode[0] - decode[0]),
                               decode[0], end - post_start, self._model_load_sec + end - start)
        memory = MemoryStats(torch.cuda.max_memory_allocated() / gib if cuda else 0.0,
                             psutil.Process().memory_info().rss / gib, free_vram, free_ram)
        result = GenerationResult(path, timings, memory, {"request": asdict(req), "engine": asdict(self.config)})
        path.with_suffix(".metrics.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        self._model_load_sec = 0.0
        return result

    def unload(self) -> None:
        import torch

        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
