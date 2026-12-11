import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

from inference.engines.base import GenerationRequest, LoRASpec
from inference.engines.ltx_lite import LTXLiteConfig, LTXLiteEngine
from inference.engines.wan_lite import WanLiteConfig, WanLiteEngine


TEST_CASES = {
    "DETOX_JP.jpg": "Loop fluttering flags, dripping slime and a gently swaying crowd. Keep the DETOX logo fixed.",
    "hotel_origin.jpg": "Loop subtle independent sways in the illustrated figures. Preserve the hotel composition.",
    "yoasobi_idol.jpg": "Loop a gentle breeze through the idol's hair and clothes. Keep the central lettering still.",
    "billie_hmhas.jpg": "Loop underwater ripples and rising bubbles. Preserve the figure's face and silhouette.",
    "radwimps_yourname.jpg": "Loop drifting clouds and shimmering comet particles. Keep the vertical lettering fixed.",
}
TRIGGER = "l1v32d_fr13ndly_5tyl3"
DEFAULT_NEGATIVE_PROMPT = "camera movement, pan, jitter, zoom, distortion, warped text, flicker, artifacts"
DEFAULT_LORA = r"D:\LoRA\live2d_wan2.2\live2d_wan2.2.safetensors"


def _free_vram_gb() -> float | None:
    """Probe the first GPU without importing torch or loading a model."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.mem_get_info()[0] / 1024**3
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return float(probe.stdout.strip()) / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def check_system_readiness(album_dir: Path, image_names: list[str], lora_path: str | None) -> dict[str, Any]:
    """Inspect local inputs and report available resources in binary gigabytes."""
    warnings = []
    images = {name: (album_dir / name).is_file() for name in image_names}
    warnings.extend(f"Missing image: {album_dir / name}" for name, exists in images.items() if not exists)
    lora_exists = None
    if lora_path:
        path = Path(lora_path)
        # Hub repository names can contain dots, optionally after an owner prefix.
        local = (path.exists() or path.anchor or path.suffix.lower() in {".safetensors", ".pt", ".bin"}
                 or lora_path.startswith((".", "~")) or "\\" in lora_path
                 or lora_path.endswith("/") or lora_path.count("/") > 1)
        if local:
            lora_exists = path.is_file() or path.is_dir()
            if not lora_exists:
                warnings.append(f"Missing local LoRA: {path}")
    vram = _free_vram_gb()
    if vram is None:
        warnings.append("Free GPU memory could not be measured.")
    disk_root = Path(album_dir.resolve().anchor)
    try:
        disk_free = shutil.disk_usage(disk_root).free / 1024**3
    except OSError as exc:
        disk_free = None
        warnings.append(f"Cannot inspect disk {disk_root}: {exc}")
    return {"ok": all(images.values()) and lora_exists is not False, "warnings": warnings,
            "free_ram_gb": psutil.virtual_memory().available / 1024**3,
            "free_vram_gb": vram, "free_disk_gb": disk_free, "disk_root": str(disk_root),
            "images": images, "local_lora_exists": lora_exists}


def format_markdown_summary(run_id: str, config: dict[str, Any], results: list[dict[str, Any]]) -> str:
    """Format observed stage timings and memory, leaving visual ratings open."""
    model = Path(LTXLiteConfig.checkpoint_filename).stem if config.get("engine") == "ltx" else config["model_id"]
    lines = [
        f"### {run_id}", "",
        f"{model} ({config['quant']}) · {config['steps']} steps · CFG {config['cfg']} · "
        f"{config['frames']} frames at {config['fps']} fps · {config['width']}×{config['height']}", "",
        "| Image | Load (s) | Encode (s) | Denoise (s) | Decode (s) | Export (s) | Total (s) "
        "| Peak VRAM (GiB) | End RSS (GiB) | Motion / identity | Loop notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for result in results:
        timings = result["timings"]
        memory = result["memory"]
        image = Path(result["metadata"]["request"]["image_path"]).name
        stages = [timings[k] for k in ("model_load_sec", "prompt_encode_sec", "denoise_sec",
                                        "vae_decode_sec", "postprocess_sec", "total_sec")]
        values = stages + [memory["peak_vram_gb"], memory["peak_ram_gb"]]
        lines.append(f"| {image} | " + " | ".join(f"{value:.2f}" for value in values) + " | TBD | TBD |")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark image-to-video engines on the fixed Exp 01 covers.")
    parser.add_argument("--engine", choices=("wan", "ltx"), default="wan")
    parser.add_argument("--quant-ltx-transformer", action="store_true", default=False)
    parser.add_argument("--run-id")
    parser.add_argument("--images", default="DETOX_JP.jpg")
    parser.add_argument("--prompt-override", default=None, help="Replace the per-image prompt for all selected covers.")
    parser.add_argument("--album-dir", default="album_arts")
    parser.add_argument("--output-dir", default="outputs/exp01")
    parser.add_argument("--model-id", default=WanLiteConfig.model_id)
    parser.add_argument("--quant", choices=("none", "qfloat8", "qint8"), default="qfloat8")
    parser.add_argument("--no-quant-te", action="store_true")
    parser.add_argument("--lora-path", default=DEFAULT_LORA)
    parser.add_argument("--lora-scale", type=float, default=0.95)
    parser.add_argument("--no-fuse-lora", action="store_true")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Resolve the benchmark plan and optionally execute it."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.run_id is None:
        args.run_id = f"run1_ltx_{args.quant}" if args.engine == "ltx" else "run1_wan22_qfloat8"
    names = list(TEST_CASES) if args.images == "all" else [n.strip() for n in args.images.split(",")]
    for name in names:
        if name not in TEST_CASES:
            parser.error(f"Unknown cover {name!r}. Choose from {', '.join(TEST_CASES)}.")
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("--run-id must be a single directory name")
    album = Path(args.album_dir)
    target = Path(args.output_dir) / args.run_id
    lora = None if args.engine == "ltx" or args.lora_path.lower() == "none" else args.lora_path
    config = vars(args).copy()
    config.update(images=names, lora_path=lora)
    if args.engine == "ltx":
        config["model_id"] = LTXLiteConfig.checkpoint_repo
    prefix = f"{TRIGGER}, " if lora else ""
    override = (args.prompt_override or "").strip()
    prompts = {name: prefix + (override or "Static camera. " + TEST_CASES[name]) for name in names}
    readiness = check_system_readiness(album, names, lora)
    report = {"run_id": args.run_id, "config": config, "prompts": prompts,
              "negative_prompt": DEFAULT_NEGATIVE_PROMPT, "readiness": readiness}
    if args.dry_run or not readiness["ok"]:
        print(json.dumps(report, indent=2))
        return 0 if readiness["ok"] else 1

    if args.engine == "ltx":
        engine = LTXLiteEngine(LTXLiteConfig(
            quantization=args.quant, quantize_transformer=args.quant_ltx_transformer,
            quantize_text_encoder=not args.no_quant_te,
        ))
    else:
        engine = WanLiteEngine(WanLiteConfig(
            model_id=args.model_id, quantization=args.quant, quantize_text_encoder=not args.no_quant_te,
            loras=[LoRASpec(lora, scale=args.lora_scale)] if lora else [], fuse_loras=not args.no_fuse_lora,
        ))
    results = []
    try:
        engine.load()
        for name in names:
            request = GenerationRequest(
                image_path=album / name, prompt=prompts[name], negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                width=args.width, height=args.height, num_frames=args.frames, fps=args.fps,
                num_inference_steps=args.steps, guidance_scale=args.cfg, seed=args.seed,
                output_path=target / Path(name).with_suffix(".mp4"),
            )
            results.append(engine.generate(request).to_dict())
        (target / "summary.json").write_text(json.dumps({**report, "results": results}, indent=2), encoding="utf-8")
        print(format_markdown_summary(args.run_id, config, results))
    finally:
        engine.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
