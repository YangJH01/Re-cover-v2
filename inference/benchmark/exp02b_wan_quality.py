"""Run the Wan2.2 quality baseline and evaluate each generated clip."""

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TRIGGER = "l1v32d_fr13ndly_5tyl3"
DEFAULT_LORA = Path(r"D:\LoRA\live2d_wan2.2\live2d_wan2.2.safetensors")
DEFAULT_NEGATIVE_PROMPT = (
    "camera movement, pan, zoom, 3D render, realistic face, pink petals, pink ribbons, "
    "distortion, warped text, flicker, artifacts"
)


@dataclass(frozen=True)
class WanCase:
    image_path: Path
    roi_path: Path | None
    motion_type: str
    prompt: str
    static_boxes: tuple[tuple[float, float, float, float], ...] = ()
    static_border_ratio: float = 0.0
    motion_boxes: tuple[tuple[float, float, float, float], ...] = ()
    motion_polygons: tuple[tuple[tuple[float, float], ...], ...] = ()


GT_ROOT = Path(r"D:\LoRA\REcover-GT-review\strict-review")
WAN_CASES = {
    "waves": WanCase(
        GT_ROOT / "01/2394043899/first-frame.png", GT_ROOT / "01/2394043899/roi.json",
        "unidirectional",
        f"{TRIGGER}, 2D painted ocean wave gently rolling and flowing forward with subtle foam "
        "ripples, static painted orange-pink sky, locked static camera, clean 2D illustration",
    ),
    "pgr_idle": WanCase(
        GT_ROOT / "04/3587742575/first-frame.png", GT_ROOT / "04/3587742575/roi.json",
        "oscillating",
        f"{TRIGGER}, 2D anime character illustration idle animation, gentle hair strands and "
        "sleeve swaying softly in light breeze, subtle calm breathing, keep face expression and "
        "head angle completely steady, static dark background, locked static camera",
    ),
    "yoasobi_idol": WanCase(
        REPO_ROOT / "album_arts" / "yoasobi_idol.jpg", None, "auto",
        f"{TRIGGER}, 2D anime album cover illustration, gentle hair strands and skirt hem "
        "fluttering softly in breeze, subtle stage spotlight shimmer, keep body pose and IDOL "
        "pink lettering completely sharp and static, locked static camera",
    ),
    "detox_jp": WanCase(
        REPO_ROOT / "album_arts" / "DETOX_JP.jpg", None, "unidirectional",
        f"{TRIGGER}, 2D cel-shaded anime rock album cover, three blue hanging flags billowing and "
        "flapping visibly in a strong breeze, thick blue paint strands slowly dripping downward "
        "from the bottom of the flags, moody dark grainy night sky",
        motion_boxes=((0.23, 0.21, 0.78, 0.92),),
        static_boxes=((0.38, 0.05, 0.62, 0.20),),
    ),
    "hotel_origin": WanCase(
        REPO_ROOT / "album_arts" / "hotel_origin.jpg", None, "auto",
        f"{TRIGGER}, vintage hand-drawn 2D illustration of a cozy hotel building, warm golden candlelight "
        "brightly flickering and pulsing inside the five arched yellow windows with curtains gently "
        "swaying, small black monkey silhouette on the roof playfully waving its tail",
        motion_boxes=((0.24, 0.45, 0.74, 0.65), (0.61, 0.12, 0.72, 0.21)),
        static_border_ratio=0.035,
    ),
    "billie_hmhas": WanCase(
        REPO_ROOT / "album_arts" / "billie_hmhas.jpg", None, "unidirectional",
        f"{TRIGGER}, moody deep-blue underwater scene, rippling water surface and shimmering light "
        "reflections across the floating white door at the top, tiny air bubbles slowly rising "
        "upward through the water, person hair and dark loose clothes gently drifting in underwater "
        "current while keeping body steady, locked static camera",
    ),
    "radwimps_yourname": WanCase(
        REPO_ROOT / "album_arts" / "radwimps_yourname.jpg", None, "unidirectional",
        f"{TRIGGER}, 2D anime starry night sky illustration, luminous cyan and magenta comet trail "
        "shimmering and streaming with sparkling stardust particles, soft dark blue clouds slowly "
        "drifting across the night sky",
        static_boxes=((0.015, 0.560, 0.070, 0.785),),
        motion_polygons=(((0.60, 0.0), (1.0, 0.0), (1.0, 0.32), (0.52, 0.95),
                          (0.20, 0.95), (0.22, 0.65)),),
    ),
}


def _quantize_module(mod, qtype):
    if qtype is not None:
        from optimum.quanto import freeze, quantize

        quantize(mod, weights=qtype)
        freeze(mod)
        gc.collect()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=",".join(WAN_CASES))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/exp02b"))
    parser.add_argument("--lora-path", default=str(DEFAULT_LORA))
    parser.add_argument("--lora-scale", type=float, default=0.65)
    parser.add_argument("--quantization", choices=("none", "qfloat8", "qint8"), default="qfloat8")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--static-lock", action="store_true")
    parser.add_argument("--feather-px", type=int, default=8)
    parser.add_argument("--motion-mask", action="store_true")
    parser.add_argument("--motion-feather-px", type=int, default=24)
    parser.add_argument("--anchor-ratio", type=float, default=0.85)
    parser.add_argument("--anchor-strength", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.motion_feather_px < 0:
        parser.error("--motion-feather-px must be nonnegative")
    if not 0 <= args.anchor_ratio <= 1:
        parser.error("--anchor-ratio must be in [0, 1]")
    if not 0 <= args.anchor_strength <= 1:
        parser.error("--anchor-strength must be in [0, 1]")

    cases = {}
    for item in args.cases.split(","):
        name = item.strip()
        if name not in WAN_CASES or name in cases:
            parser.error(f"unknown or repeated case: {name!r}")
        case = WAN_CASES[name]
        for path in (case.image_path, case.roi_path):
            if path is not None and not path.is_file():
                parser.error(f"missing {name} input: {path}")
        cases[name] = case
    use_lora = args.lora_path.lower() != "none"
    if use_lora and not Path(args.lora_path).exists():
        parser.error(f"missing LoRA: {args.lora_path}")

    plan = {**vars(args), "cases": {name: asdict(case) for name, case in cases.items()},
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT}
    if args.dry_run:
        print(json.dumps(plan, default=str, indent=2))
        return 0

    import numpy as np
    import psutil
    import torch
    from PIL import Image
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
    from transformers import AutoTokenizer, UMT5EncoderModel

    from inference.benchmark.eval_sheet import evaluate
    from inference.engines.base import (
        GenerationRequest, GenerationResult, LoRASpec, MemoryStats, StageTimings, prepare_square_image,
    )
    from inference.engines.wan_lite import WanLiteConfig, _apply_loras, _time_method, export_video_mp4
    from inference.static_lock import apply_static_lock
    from inference.motion_mask import (
        build_motion_mask, encode_static_video_latents, make_wan_latent_motion_mask_callback,
        motion_mask_to_latent, motion_roi_boxes,
    )

    loras = [LoRASpec(path=args.lora_path, scale=args.lora_scale, adapter_name="live2d")] if use_lora else []
    cfg = WanLiteConfig(quantization=args.quantization, loras=loras)
    cfg.enable_cpu_offload = False
    qtype = None
    if cfg.quantization != "none":
        from optimum.quanto import qfloat8, qint8

        qtype = qfloat8 if cfg.quantization == "qfloat8" else qint8

    cuda = torch.cuda.is_available()
    if not cuda:
        raise RuntimeError("Resident Wan generation requires CUDA.")
    device = torch.device("cuda")

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    encoded_prompts = {}
    encode_secs = {}
    pipe_te = text_encoder = tokenizer = None
    pipe_shell = pipe = transformer = vae = None
    try:
        t_te_load = clock()
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, subfolder="tokenizer")
        text_encoder = UMT5EncoderModel.from_pretrained(
            cfg.model_id, subfolder="text_encoder", dtype=torch.bfloat16, low_cpu_mem_usage=True,
        )
        _quantize_module(text_encoder, qtype)
        text_encoder.to(device)
        te_load_sec = clock() - t_te_load
        pipe_te = WanImageToVideoPipeline(
            tokenizer=tokenizer, text_encoder=text_encoder, transformer=None, vae=None, scheduler=None,
        )
        do_cfg = args.guidance_scale > 1.0
        for name, case in cases.items():
            t_enc = clock()
            with torch.no_grad():
                pe, npe = pipe_te.encode_prompt(
                    prompt=case.prompt, negative_prompt=DEFAULT_NEGATIVE_PROMPT if do_cfg else None,
                    do_classifier_free_guidance=do_cfg, device=device, dtype=torch.bfloat16,
                )
            encode_secs[name] = clock() - t_enc
            encoded_prompts[name] = (pe.cpu(), npe.cpu() if npe is not None else None)
            del pe, npe

        # Release resident weights in place before allocating the transformer.
        pipe_te = text_encoder = tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()

        t_stage2 = clock()
        transformer = WanTransformer3DModel.from_pretrained(
            cfg.model_id, subfolder="transformer", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        )
        if cfg.loras:
            pipe_shell = WanImageToVideoPipeline(
                tokenizer=None, text_encoder=None, vae=None, scheduler=None, transformer=transformer,
            )
            _apply_loras(pipe_shell, cfg)
            pipe_shell = None
            gc.collect()
        _quantize_module(transformer, qtype)
        transformer.to(device)
        vae = AutoencoderKLWan.from_pretrained(
            cfg.model_id, subfolder="vae", torch_dtype=getattr(torch, cfg.vae_dtype), low_cpu_mem_usage=True,
        )
        vae.to(device)
        vae.enable_tiling()
        pipe = WanImageToVideoPipeline.from_pretrained(
            cfg.model_id, transformer=transformer, text_encoder=None, tokenizer=None, vae=vae,
            torch_dtype=torch.bfloat16,
        )
        stage2_load_sec = clock() - t_stage2

        gib = 1024**3
        for idx, (name, case) in enumerate(cases.items()):
            torch.cuda.reset_peak_memory_stats()
            free_ram = psutil.virtual_memory().available / gib
            free_vram = torch.cuda.mem_get_info()[0] / gib
            req = GenerationRequest(
                image_path=case.image_path, prompt=case.prompt, negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                output_path=args.output_dir / f"{name}.mp4", width=args.width, height=args.height,
                num_frames=args.num_frames, fps=args.fps, num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale, seed=args.seed,
            )
            img = prepare_square_image(req.image_path, req.width, req.height)
            generator = torch.Generator(device="cpu").manual_seed(req.seed)
            pe, npe = encoded_prompts.pop(name)
            pe_dev = pe.to(device)
            npe_dev = npe.to(device) if npe is not None else None
            motion_mask_applied = bool(args.motion_mask and (case.motion_boxes or case.motion_polygons))
            mask_kwargs = {}
            with _time_method(pipe.vae, "decode", clock) as decode:
                call_start = clock()
                if motion_mask_applied:
                    num_latent_frames = (req.num_frames - 1) // pipe.vae_scale_factor_temporal + 1
                    lat_h = req.height // pipe.vae_scale_factor_spatial
                    lat_w = req.width // pipe.vae_scale_factor_spatial
                    init_noise = torch.randn((1, pipe.vae.config.z_dim, num_latent_frames, lat_h, lat_w),
                                             generator=generator, dtype=torch.float32).to(device)
                    mask_hw = build_motion_mask(req.width, req.height, boxes=case.motion_boxes,
                                                polygons=case.motion_polygons, feather_px=args.motion_feather_px)
                    weight = mask_hw[:, :, None]
                    overlay = np.asarray(img.convert("RGB")) * (0.7 - 0.2 * weight) + [0, 255, 0] * (0.5 * weight)
                    Image.fromarray(overlay.round().astype(np.uint8)).save(args.output_dir / f"{name}.motion_mask.png")
                    z_static = encode_static_video_latents(pipe, img, req.height, req.width, req.num_frames,
                                                           device=device, dtype=torch.float32)
                    latent_mask = motion_mask_to_latent(mask_hw, lat_h, lat_w, device=device, dtype=torch.float32)
                    callback = make_wan_latent_motion_mask_callback(
                        z_static, init_noise, latent_mask, req.num_inference_steps,
                        anchor_ratio=args.anchor_ratio, anchor_strength=args.anchor_strength,
                    )
                    mask_kwargs = dict(latents=init_noise.clone(), callback_on_step_end=callback,
                                       callback_on_step_end_tensor_inputs=["latents"])
                output = pipe(
                    image=img, prompt=None, negative_prompt=None, prompt_embeds=pe_dev,
                    negative_prompt_embeds=npe_dev, width=req.width, height=req.height,
                    num_frames=req.num_frames, guidance_scale=req.guidance_scale,
                    num_inference_steps=req.num_inference_steps, generator=generator,
                    output_type="np", return_dict=True, **mask_kwargs,
                )
                if motion_mask_applied:
                    del init_noise, z_static, latent_mask, callback, mask_kwargs
                call_sec = clock() - call_start
            del pe_dev, npe_dev
            post_start = clock()
            frames = output.frames[0]
            static_lock_applied = bool(args.static_lock and (case.static_boxes or case.static_border_ratio > 0))
            if static_lock_applied:
                frames = apply_static_lock(frames, np.asarray(img), boxes=case.static_boxes,
                                           border_ratio=case.static_border_ratio, feather_px=args.feather_px)
            mp4_path = export_video_mp4(frames, req.output_path, fps=req.fps)
            post_sec = clock() - post_start
            del output, frames
            load_sec = te_load_sec + stage2_load_sec if idx == 0 else 0.0
            encode_sec = encode_secs[name]
            timings = StageTimings(
                load_sec, encode_sec, max(0.0, call_sec - decode[0]), decode[0], post_sec,
                load_sec + encode_sec + call_sec + post_sec,
            )
            memory = MemoryStats(torch.cuda.max_memory_allocated() / gib,
                                 psutil.Process().memory_info().rss / gib, free_vram, free_ram)
            result = GenerationResult(mp4_path, timings, memory, {"request": asdict(req), "engine": asdict(cfg)})
            mp4_path.with_suffix(".metrics.json").write_text(
                json.dumps(result.to_dict(), indent=2, allow_nan=False), encoding="utf-8",
            )
            roi_path = case.roi_path
            if roi_path is None:
                roi_dict = {}
                if case.static_boxes:
                    roi_dict["static_text"] = case.static_boxes
                motion = motion_roi_boxes(case.motion_boxes, case.motion_polygons)
                if motion:
                    roi_dict["motion"] = motion
                if roi_dict:
                    roi_path = args.output_dir / f"{name}.roi.json"
                    roi_path.write_text(json.dumps(roi_dict), encoding="utf-8")
            metrics = evaluate(result.video_path, case.image_path, roi_path, args.output_dir,
                               crop="center", vmax=5.0, motion_type=case.motion_type)
            results[name] = {
                "static_lock_applied": static_lock_applied,
                "motion_mask_applied": motion_mask_applied,
                "timings": asdict(result.timings), "memory": asdict(result.memory),
                **{key: metrics[key] for key in (
                    "source_to_f0", "f0_deviation", "motion_metrics", "seam_bundle", "roi_metrics",
                )},
            }
        summary = json.dumps({"plan": plan, "results": results}, default=str, indent=2, allow_nan=False)
        (args.output_dir / "summary.json").write_text(summary, encoding="utf-8")
    finally:
        del pipe_te, text_encoder, tokenizer, pipe_shell, pipe, transformer, vae
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
