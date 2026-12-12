"""Render seamless MP4 loops from RGB covers with a locally trained model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .inputs import grid_size, open_rgb
from .planner import TextGuard, make_plan
from .render import Loop, write_loop


def display_image(image, side):
    """Use even sizes for yuv420p and preserve non-square input."""
    if side < 64 or side > 2048:
        raise ValueError("Use a preview size from 64 to 2048 pixels")
    scale = side / max(image.size)
    size = tuple(max(2, 2 * round(n * scale / 2)) for n in image.size)
    return np.array(image.resize(size, Image.Resampling.LANCZOS))


class CoverAnimator:
    """Load once, then call animate for each new cover."""

    def __init__(self, model: Path, *, device=None, encoder=None, motion_only=False):
        self.guard = TextGuard(model / "ppocr.onnx") if (model / "ppocr.onnx").is_file() else None
        self._lite = None
        self._cuda = None
        if (model / "motion.onnx").is_file():
            if (model / "head.safetensors").is_file():
                raise ValueError("Use separate directories for ONNX and PyTorch checkpoints")
            if encoder is not None or (device is not None and str(device) != "cpu"):
                raise ValueError("The ONNX model runs on CPU with its own encoder")
            from .lite import LitePredictor

            self.device = "cpu"
            self._lite = LitePredictor(model / "motion.onnx", motion_only)
            return

        if not (model / "head.safetensors").is_file():
            raise FileNotFoundError(f"Expected motion.onnx or head.safetensors in {model}")
        import torch

        from .encoder import PatchEncoder
        from .head import load_head
        from .material import load_material

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            self._cuda = torch.cuda
        self.head, self.budget = load_head(model / "head.safetensors", self.device)
        self.material = None
        if (model / "material.safetensors").is_file() and not motion_only:
            self.material = load_material(model / "material.safetensors", self.device)
        weights = encoder or (model / "encoder" if (model / "encoder").is_dir() else None)
        self.encoder = PatchEncoder(weights, self.device)

    def predict(self, image):
        if self._lite is not None:
            return self._lite.predict(image)
        import torch

        with torch.inference_mode():
            grid = grid_size(image.size, self.budget)
            features = self.encoder(image, grid, intermediate=self.head.channels == 768)
            output = self.head(features[None])[0].cpu().numpy()
            materials = {}
            if self.material is not None:
                if self.budget != 1296:
                    features = self.encoder(image, grid_size(image.size, 1296))
                materials = self.material.maps(features)
            return output, materials

    def animate(
        self,
        source: Path,
        dest: Path,
        *,
        side=512,
        seconds=4,
        fps=16,
        strength=1.0,
        layers=True,
        save_maps=False,
        frame_workers=1,
    ):
        count = round(seconds * fps)
        if count < 2 or fps < 1:
            raise ValueError("Choose a duration and frame rate giving at least two frames")
        if source.resolve() == dest.resolve():
            raise ValueError("Input and output must be distinct")
        if self._cuda is not None:
            self._cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        image = open_rgb(source)
        rgb = display_image(image, side)
        decoded = perf_counter()
        output, materials = self.predict(image)
        predicted = perf_counter()
        text = self.guard(rgb) if self.guard else np.zeros(rgb.shape[:2], np.float32)
        plan = make_plan(rgb, output, materials, text, layers=layers)
        loop = Loop(rgb, plan, strength)
        planned = perf_counter()
        write_loop(loop, dest, count, fps, workers=frame_workers)
        done = perf_counter()
        if save_maps:
            maps = {
                "prediction": output,
                "flow": plan.flow,
                "sway": plan.sway,
                "ripple": plan.ripple,
                "guard": plan.guard,
                "light": plan.light,
                "detected_text": text,
            }
            if plan.cutout is not None:
                maps["cutout"] = plan.cutout
            np.savez_compressed(dest.with_suffix(".maps.npz"), **maps)
        return {
            "output": str(dest),
            "width": rgb.shape[1],
            "height": rgb.shape[0],
            "frames": count,
            "frame_workers": frame_workers,
            "fps": fps,
            "subject": plan.subject,
            "cutout": plan.cutout is not None,
            "material_model": bool(materials),
            "text_detector": bool(self.guard),
            "device": str(self.device),
            "runtime": "onnxruntime" if self._lite is not None else "torch",
            "decode_s": decoded - start,
            "predict_s": predicted - decoded,
            "plan_s": planned - predicted,
            "render_encode_s": done - planned,
            "total_s": done - start,
            "peak_mib": self._cuda.max_memory_allocated(self.device) / 2**20
            if self._cuda is not None
            else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument(
        "--model", type=Path, required=True, help="Directory with head.safetensors or motion.onnx"
    )
    parser.add_argument("--encoder", type=Path, help="Local DINOv2 Small directory")
    parser.add_argument("--out", type=Path, default=Path("outputs/cover-motion"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--size", type=int, default=512, help="Longest output side in pixels")
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--frame-workers", type=int, choices=(1, 2, 3, 4), default=1, help="CPU rendering threads per loop"
    )
    parser.add_argument("--strength", type=float, default=1)
    parser.add_argument("--motion-only", action="store_true", help="Disable the optional material model")
    parser.add_argument("--no-layers", action="store_true", help="Use a single warp without cutouts")
    parser.add_argument("--save-maps", action="store_true", help="Save control maps next to each loop")
    args = parser.parse_args()
    if len({p.stem.casefold() for p in args.images}) != len(args.images):
        parser.error("Use distinct filename stems for a batch")
    start = perf_counter()
    animator = CoverAnimator(
        args.model, device=args.device, encoder=args.encoder, motion_only=args.motion_only
    )
    print(json.dumps({"load_s": perf_counter() - start}), flush=True)
    for path in args.images:
        report = animator.animate(
            path,
            args.out / (path.stem + ".mp4"),
            side=args.size,
            seconds=args.seconds,
            fps=args.fps,
            frame_workers=args.frame_workers,
            strength=args.strength,
            layers=not args.no_layers,
            save_maps=args.save_maps,
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
