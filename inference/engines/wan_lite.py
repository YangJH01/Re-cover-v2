import gc
import json
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import imageio.v2 as imageio
import numpy as np
import psutil

from .base import (
    BaseVideoEngine, GenerationRequest, GenerationResult, LoRASpec, MemoryStats,
    StageTimings, prepare_square_image,
)


@dataclass
class WanLiteConfig:
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    quantization: Literal["none", "qfloat8", "qint8"] = "qfloat8"
    quantize_text_encoder: bool = True
    loras: list[LoRASpec] = field(default_factory=list)
    fuse_loras: bool = True
    vae_dtype: Literal["float32", "bfloat16"] = "float32"
    enable_vae_tiling: bool = True
    enable_cpu_offload: bool = True


def export_video_mp4(frames: np.ndarray | list[Any], output_path: Path, fps: int) -> Path:
    """Encode RGB frames as H.264, preserving the requested dimensions."""
    pixels = np.asarray(frames)
    if np.issubdtype(pixels.dtype, np.floating):
        if pixels.min() < 0:
            pixels = (pixels + 1) / 2
        pixels = np.rint(np.clip(pixels, 0, 1) * 255)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_path), fps=fps, codec="libx264",
                            pixelformat="yuv420p", macro_block_size=1) as writer:
        for frame in pixels:
            writer.append_data(frame)
    return output_path


def _apply_loras(pipe: Any, cfg: WanLiteConfig) -> None:
    """Load and weight adapters before quantizing the base model."""
    for spec in cfg.loras:
        path = Path(spec.path)
        if path.is_file() or path.suffix.lower() in {".safetensors", ".pt", ".bin"}:
            pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=spec.adapter_name)
        else:
            pipe.load_lora_weights(spec.path, adapter_name=spec.adapter_name)
    pipe.set_adapters([s.adapter_name for s in cfg.loras], adapter_weights=[s.scale for s in cfg.loras])
    if cfg.fuse_loras:
        pipe.fuse_lora(lora_scale=1.0)
        pipe.unload_lora_weights()


@contextmanager
def _time_method(obj: Any, name: str, clock: Callable[[], float]) -> Iterator[list[float]]:
    """Accumulate synchronized calls and restore the original attribute binding."""
    original = getattr(obj, name)
    was_local = name in vars(obj)
    elapsed = [0.0]

    def timed(*args: Any, **kwargs: Any) -> Any:
        start = clock()
        try:
            return original(*args, **kwargs)
        finally:
            elapsed[0] += clock() - start

    setattr(obj, name, timed)
    try:
        yield elapsed
    finally:
        if was_local:
            setattr(obj, name, original)
        else:
            delattr(obj, name)


class WanLiteEngine(BaseVideoEngine):
    def __init__(self, config: WanLiteConfig) -> None:
        self.config = config
        self.pipe: Any = None
        self._model_load_sec = 0.0

    def load(self) -> None:
        """Load Wan once and configure adapters, quantization and device placement."""
        if self.pipe is not None:
            return
        t0 = time.perf_counter()
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
        from transformers import UMT5EncoderModel

        cfg = self.config
        qtype = None
        if cfg.quantization in {"qfloat8", "qint8"}:
            from optimum.quanto import freeze, qfloat8, qint8, quantize

            qtype = qfloat8 if cfg.quantization == "qfloat8" else qint8

        transformer = WanTransformer3DModel.from_pretrained(
            cfg.model_id, subfolder="transformer", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        )
        if cfg.loras:
            pipe_shell = WanImageToVideoPipeline(
                tokenizer=None, text_encoder=None, vae=None, scheduler=None, transformer=transformer,
            )
            _apply_loras(pipe_shell, cfg)
            del pipe_shell
            gc.collect()
        if qtype is not None:
            quantize(transformer, weights=qtype)
            freeze(transformer)
            gc.collect()

        text_encoder = UMT5EncoderModel.from_pretrained(
            cfg.model_id, subfolder="text_encoder", dtype=torch.bfloat16, low_cpu_mem_usage=True,
        )
        if qtype is not None and cfg.quantize_text_encoder:
            quantize(text_encoder, weights=qtype)
            freeze(text_encoder)
            gc.collect()

        vae = AutoencoderKLWan.from_pretrained(
            cfg.model_id, subfolder="vae", torch_dtype=getattr(torch, cfg.vae_dtype), low_cpu_mem_usage=True,
        )
        pipe = WanImageToVideoPipeline.from_pretrained(
            cfg.model_id, transformer=transformer, text_encoder=text_encoder, vae=vae, torch_dtype=torch.bfloat16,
        )
        if cfg.enable_vae_tiling:
            pipe.vae.enable_tiling()
        if cfg.enable_cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        self.pipe = pipe
        gc.collect()
        self._model_load_sec = time.perf_counter() - t0

    def generate(self, req: GenerationRequest) -> GenerationResult:
        """Generate one clip and charge cold load time to the first result."""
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
        generator = torch.Generator(device="cpu").manual_seed(req.seed)
        with ExitStack() as stack:
            encode = stack.enter_context(_time_method(pipe, "encode_prompt", clock))
            decode = stack.enter_context(_time_method(pipe.vae, "decode", clock))
            call_start = clock()
            output = pipe(image=img, prompt=req.prompt, negative_prompt=req.negative_prompt or None,
                          height=req.height, width=req.width, num_frames=req.num_frames,
                          num_inference_steps=req.num_inference_steps, guidance_scale=req.guidance_scale,
                          generator=generator, output_type="np", return_dict=True)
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
        """Release pipeline references and cached CUDA allocations."""
        import torch

        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
