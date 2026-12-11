"""Run the Exp 02 LTX looping ablation or print its matrix without loading weights."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
GT = Path(r"D:\LoRA\REcover-GT-review\strict-review")


@dataclass(frozen=True)
class Case:
    image_path: Path
    roi_path: Path | None
    motion_type: str
    prompt: str


CASES = {
    "waves": Case(GT / "01/2394043899/first-frame.png", GT / "01/2394043899/roi.json", "unidirectional",
                  "Subtle seamless ocean wave flowing continuously forward, gentle foam ripples, static painted sky, locked static camera, high detail, live2d animation"),
    "pgr_idle": Case(GT / "04/3587742575/first-frame.png", GT / "04/3587742575/roi.json", "oscillating",
                     "Subtle live2d character idle animation, gentle hair and sleeve sway, calm breathing motion, completely static background architecture, locked static camera"),
    "yoasobi_idol": Case(REPO_ROOT / "album_arts/yoasobi_idol.jpg", None, "auto",
                         "Subtle live2d album cover animation, gentle hair strands and skirt hem fluttering in breeze, soft stage light shimmer, keep IDOL lettering completely sharp and static, locked static camera"),
    "detox_jp": Case(REPO_ROOT / "album_arts/DETOX_JP.jpg", None, "unidirectional",
                     "Subtle live2d album cover animation, blue hanging flag gently waving in breeze, viscous paint drips slowly flowing downward, subtle crowd shimmer, keep DETOX white text and dark sky completely static, locked static camera"),
}
OVERLAP = ("overlap_cosine", "overlap_flow")
METHODS = ("baseline", "soft_end", *OVERLAP, "circular_shift")


def _generate(pipe, cfg, args, case, gen_frames, conditioning):
    import torch
    from inference.engines.wan_lite import _time_method

    cuda = torch.cuda.is_available()

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return perf_counter()

    generator = torch.Generator(device="cuda" if cuda else "cpu").manual_seed(args.seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with _time_method(pipe, "encode_prompt", clock) as encode, _time_method(pipe.vae, "decode", clock) as decode:
        start = clock()
        frames = pipe(**conditioning, prompt=case.prompt, width=args.width, height=args.height,
                      num_frames=gen_frames, frame_rate=args.fps, num_inference_steps=args.steps,
                      guidance_scale=args.guidance_scale, decode_timestep=cfg.decode_timestep,
                      decode_noise_scale=cfg.decode_noise_scale, generator=generator, output_type="np").frames[0]
        elapsed = clock() - start
    peak = torch.cuda.max_memory_allocated() / 1024**3 if cuda else 0.0
    if len(frames) != gen_frames:
        raise RuntimeError(f"Requested {gen_frames} frames, pipeline produced {len(frames)}")
    return frames, dict(inference_sec=elapsed, encode_sec=encode[0], vae_decode_sec=decode[0],
                        denoise_sec=max(0.0, elapsed - encode[0] - decode[0])), peak


def _adr002_checks(metrics, timings):
    seam = metrics["seam_bundle"]
    motion = metrics["motion_metrics"]
    regions = metrics["roi_metrics"] or {}
    ratio = seam["seam_ratio"]
    if ratio is None:
        localized = regions.get("motion", {}).get("seam_ratio")
        seam_ok = localized is not None and localized <= 1.35
    else:
        seam_ok = ratio <= 1.25
    camera = regions.get("static_bg", {}).get("camera_shift_px_max")
    checks = dict(seam_ok=seam_ok, not_static=not motion["is_static_trap"],
                  not_dup=not seam["duplicate_boundary_frame"], not_ping_pong=motion["is_ping_pong_suspect"] is not True,
                  camera_ok=camera is None or camera <= 1.0,
                  under_10s=timings["inference_sec"] + timings["postprocess_sec"] <= 10.0)
    return {**checks, "all_pass": all(checks.values())}


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _export(row, frames, timings, peak, load_sec, args):
    from inference.benchmark.eval_sheet import evaluate
    from inference.engines.wan_lite import export_video_mp4
    from inference.looping import overlap_blend_cosine, overlap_blend_flow

    case = CASES[row["case"]]
    method = row["method"]
    path = args.output_dir / method / (row["case"] + ".mp4")
    start = perf_counter()
    if method in OVERLAP:
        blend = overlap_blend_cosine if method == "overlap_cosine" else overlap_blend_flow
        frames = blend(frames, row["effective_overlap"])
    elif method == "soft_end":
        frames = frames[:-1]
    export_start = perf_counter()
    export_video_mp4(frames, path, args.fps)
    end = perf_counter()
    timings = dict(timings, model_load_sec=load_sec, postprocess_sec=end - start,
                   blend_sec=export_start - start if method in OVERLAP else 0.0, export_sec=end - export_start)
    evaluation = evaluate(path, case.image_path, case.roi_path, path.parent, crop="center", vmax=5.0,
                          motion_type=case.motion_type)
    record = dict(row, output_path=str(path), peak_vram_gib=peak, timings=timings,
                  adr002_checks=_adr002_checks(evaluation, timings))
    if method in OVERLAP:
        record["shared_overgen_frames"] = row["gen_frames"]
    _write_json(path.with_suffix(".metrics.json"), record)
    return record


def _run(args, matrix):
    from diffusers import FlowMatchEulerDiscreteScheduler, LTXConditionPipeline
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    from inference.engines.base import prepare_square_image
    from inference.engines.ltx_lite import LTXLiteConfig, LTXLiteEngine
    from inference.looping import make_ltx_circular_shift_callback

    cfg = LTXLiteConfig()
    engine = LTXLiteEngine(cfg)
    records = []
    try:
        engine.load()
        pipe = engine.pipe
        for group in (("baseline",), OVERLAP, ("circular_shift",), ("soft_end",)):
            rows = [row for row in matrix if row["method"] in group]
            if not rows:
                continue
            if group == ("soft_end",):
                pipe.remove_all_hooks()
                scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(cfg.scheduler_repo, subfolder="scheduler")
                pipe = LTXConditionPipeline(scheduler=scheduler, vae=pipe.vae, text_encoder=pipe.text_encoder,
                                            tokenizer=pipe.tokenizer, transformer=pipe.transformer)
                if cfg.enable_cpu_offload:
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to("cuda")
            for name in dict.fromkeys(row["case"] for row in rows):
                case = CASES[name]
                img = prepare_square_image(case.image_path, args.width, args.height)
                batch = [row for row in rows if row["case"] == name]
                conditioning = {"image": img}
                if group == ("soft_end",):
                    conditions = [LTXVideoCondition(image=img, frame_index=0, strength=1.0),
                                  LTXVideoCondition(image=img, frame_index=args.num_frames - 1, strength=args.end_strength)]
                    conditioning = dict(conditions=conditions, image_cond_noise_scale=args.cond_noise_scale)
                elif group == ("circular_shift",):
                    conditioning.update(callback_on_step_end=make_ltx_circular_shift_callback(
                        (args.num_frames - 1) // pipe.vae_temporal_compression_ratio + 1,
                        args.height // pipe.vae_spatial_compression_ratio, args.width // pipe.vae_spatial_compression_ratio,
                        args.steps, args.shift_per_step), callback_on_step_end_tensor_inputs=["latents"])
                frames, timings, peak = _generate(pipe, cfg, args, case, batch[0]["gen_frames"], conditioning)
                for row in batch:
                    records.append(_export(row, frames, timings, peak, engine._model_load_sec if not records else 0.0, args))
                del frames
        records.sort(key=lambda row: (row["method"], row["case"]))
        _write_json(args.output_dir / "summary.json", records)
    finally:
        engine.unload()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/exp02"))
    for flag, default in (("width", 512), ("height", 512), ("num-frames", 49), ("overlap", 16),
                          ("fps", 16), ("steps", 8), ("seed", 42), ("shift-per-step", 1)):
        parser.add_argument("--" + flag, type=int, default=default)
    for flag, default in (("guidance-scale", 1.0), ("end-strength", 0.85), ("cond-noise-scale", 0.15)):
        parser.add_argument("--" + flag, type=float, default=default)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    def select(csv, allowed):
        names = list(dict.fromkeys(name.strip() for name in csv.split(",")))
        for name in names:
            if name not in allowed:
                parser.error(f"Unknown selection {name!r}. Choose from {', '.join(allowed)}")
        return names

    cases = select(args.cases, CASES)
    methods = select(args.methods, METHODS)
    overgen = 1 + 8 * ((args.num_frames + args.overlap - 1 + 7) // 8)
    effective = overgen - args.num_frames
    if args.num_frames < 3 or min(args.steps, args.fps) < 1:
        parser.error("Need at least three frames and positive steps and fps")
    if min(args.width, args.height) < 1 or args.width % 32 or args.height % 32:
        parser.error("width and height must be positive multiples of 32")
    if set(methods).difference(OVERLAP) and (args.num_frames - 1) % 8:
        parser.error("Direct LTX generation requires 8k + 1 frames")
    if set(methods).intersection(OVERLAP) and (args.overlap < 2 or effective > args.num_frames):
        parser.error("Need overlap >= 2 and effective_overlap <= num_frames")
    matrix = []
    for name in cases:
        case = CASES[name]
        for path in (case.image_path, case.roi_path):
            if path is not None and not path.is_file():
                parser.error(f"Missing input for {name}: {path}")
        for method in methods:
            matrix.append(dict(case=name, method=method, gen_frames=overgen if method in OVERLAP else args.num_frames,
                               effective_overlap=effective if method in OVERLAP else 0,
                               output_frames=args.num_frames - int(method == "soft_end"),
                               dropped_final_frame=method == "soft_end", width=args.width, height=args.height,
                               fps=args.fps, steps=args.steps, seed=args.seed, guidance_scale=args.guidance_scale,
                               end_strength=args.end_strength if method == "soft_end" else None,
                               cond_noise_scale=args.cond_noise_scale if method == "soft_end" else None,
                               shift_per_step=args.shift_per_step if method == "circular_shift" else None))
    if args.dry_run:
        print(json.dumps(matrix, indent=2))
    else:
        _run(args, matrix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
