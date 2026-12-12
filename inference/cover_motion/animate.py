"""Render seamless MP4 loops from RGB covers with a locally trained model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .evidence import ContextPredictor, Evidence
from .inputs import SURFACES, grid_size, open_rgb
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

    def __init__(
        self,
        model: Path,
        *,
        device=None,
        encoder=None,
        motion_only=False,
        cinema=None,
        low_memory=False,
        student=False,
    ):
        self.guard = TextGuard(model / "ppocr.onnx") if (model / "ppocr.onnx").is_file() else None
        self._lite = None
        self._cuda = None
        self.context_path = model / "scene.onnx"
        self.model_dir = model
        self._context = None
        self.motion_only = motion_only
        self.cinema = None
        self.student = student
        self.intent = None
        self.advisor = None
        if student and (cinema is not None or motion_only):
            raise ValueError("Use the student with materials and without the Cinema vision model")
        if low_memory and cinema is None:
            raise ValueError("Low memory vision requires Cinema mode")
        if cinema is not None and motion_only:
            raise ValueError("Cinema requires material maps")
        self._load_predictor(model, device, encoder, motion_only)
        if student and not (self._lite.with_choice if self._lite is not None else self.choice is not None):
            raise ValueError("The student requires an exported motion choice head")
        if student:
            from .cinema.intent import FILE, IntentHead

            if (model / FILE).is_file():
                complete = self._lite.with_details if self._lite is not None else self.details is not None
                if not complete or not self.context_path.is_file():
                    raise ValueError("Student intent requires part predictions and scene.onnx")
                self.intent = IntentHead(model / FILE)
            from .cinema.advisor import FILE as PROPOSAL, Advisor

            if (model / PROPOSAL).is_file():
                if not self.context_path.is_file():
                    raise ValueError("Motion proposals require scene.onnx")
                self.advisor = Advisor(model)
        if cinema is not None:
            if not (self._lite.with_materials if self._lite is not None else self.material is not None):
                raise ValueError("Cinema requires material maps")
            import torch

            from .cinema.vision import Vision

            self.cinema = Vision(cinema, low_memory=low_memory)
            self._cuda = torch.cuda

    def _load_predictor(self, model, device, encoder, motion_only):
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

        from .activity import load_activity
        from .encoder import PatchEncoder
        from .head import load_head
        from .material import load_material
        from .surface import load_surface

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            self._cuda = torch.cuda
        self.head, self.budget = load_head(model / "head.safetensors", self.device)
        self.material = None
        if (model / "material.safetensors").is_file() and not motion_only:
            self.material = load_material(model / "material.safetensors", self.device)
        self.activity = None
        self.response = None
        self.choice = None
        self.actors = None
        self.details = None
        self.points = None
        self.surface = None
        self.depth = None
        if (
            not motion_only
            and (model / "response.safetensors").is_file()
            and not (model / "activity.safetensors").is_file()
        ):
            raise ValueError("Region response requires an activity head")
        if (model / "activity.safetensors").is_file() and not motion_only:
            self.activity = load_activity(model / "activity.safetensors", self.device)
            if (model / "response.safetensors").is_file():
                self.response = load_activity(model / "response.safetensors", self.device, response=True)
        if (model / "surface.safetensors").is_file() and self.material is not None:
            self.surface = load_surface(model / "surface.safetensors", self.device)
        if self.student and self.surface is not None and (model / "choice.safetensors").is_file():
            from .cinema.choice import load_choice

            self.choice = load_choice(model / "choice.safetensors", self.device)
            if (model / "actors.safetensors").is_file():
                from .cinema.actor import load_actors

                self.actors = load_actors(model / "actors.safetensors", self.device)
                if (model / "details.safetensors").is_file():
                    from .cinema.actor import load_details

                    self.details = load_details(model / "details.safetensors", self.device)
        if self.student and (model / "points-v1.npy").is_file():
            from .cinema.actor import PointHead

            if self.details is None:
                raise ValueError("Point instructions require a complete Student model")
            self.points = PointHead(model / "points-v1.npy").eval().to(self.device)
        if (model / "depth.safetensors").is_file() and self.material is not None:
            from .depth import load_depth

            self.depth = load_depth(model / "depth.safetensors", self.device)
        weights = encoder or (model / "encoder" if (model / "encoder").is_dir() else None)
        self.encoder = PatchEncoder(weights, self.device)

    def predict(self, image):
        output, materials, _ = self.analyze(image, studio=False)
        return output, materials

    def analyze(self, image, *, studio=True, context=True):
        use_vision = studio and context and not self.motion_only and self.context_path.is_file()
        compact = studio and not use_vision
        if self._lite is not None:
            output, materials, evidence = self._lite.analyze(
                image, studio, compact=compact, student=self.student
            )
        else:
            output, materials, evidence = self._predict_torch(image, studio, compact)
        if use_vision:
            if self._context is None:
                self._context = ContextPredictor(self.context_path)
            evidence.set_context(self._context(image), "vision")
            if self.intent is not None:
                evidence.intent = self.intent(evidence)
        return output, materials, evidence

    def _predict_torch(self, image, studio, compact):
        import torch

        with torch.inference_mode():
            evidence = Evidence()
            grids = {}
            activity = self.activity if studio else None
            surface = self.surface if studio else None
            detail = 576 if compact and surface is not None else 1296

            def get(budget):
                if budget not in grids:
                    middle = any(
                        m is not None and n == budget and m.channels == 768
                        for m, n in (
                            (self.head, self.budget),
                            (activity, 576),
                            (surface, detail),
                            (self.choice, detail),
                            (self.points, detail),
                        )
                    )
                    grid = grid_size(image.size, budget)
                    if studio and self.depth is not None and detail == budget:
                        grids[budget], depth = self.encoder(
                            image, grid, intermediate=middle, depth=self.depth
                        )
                        evidence.set_depth(depth.cpu().numpy())
                    else:
                        grids[budget] = self.encoder(image, grid, intermediate=middle)
                return grids[budget]

            output = self.head(get(self.budget)[None, : self.head.channels])[0].cpu().numpy()
            materials = {}
            if self.material is not None:
                materials = self.material.maps(get(detail))
            if activity is not None:
                from .lite import inputs

                pixels = torch.from_numpy(inputs(image, 576)["pixels"]).to(self.device)
                evidence.activity = activity(get(576)[None], pixels)[0].cpu().numpy()
                if self.response is not None:
                    evidence.response = self.response(get(576)[None], pixels)[0].sigmoid().cpu().numpy()
            if surface is not None:
                features = get(detail)
                regions, score = surface(features.flatten(1).T[None])
                maps = regions[0].T.sigmoid().reshape(-1, *features.shape[1:]).cpu().numpy()
                evidence.surfaces = dict(zip(SURFACES, maps, strict=True))
                evidence.set_context(score[0].cpu().numpy() * 3 - 12, "student")
                if self.choice is not None:
                    evidence.choices = self.choice(features[None])[0].cpu().numpy()
                if self.actors is not None:
                    from .cinema.roles import ROLES

                    areas = self.actors(features.flatten(1).T[None])[0]
                    maps = areas.T.reshape(-1, *features.shape[1:]).cpu().numpy()
                    evidence.actors = dict(zip(ROLES, maps, strict=True))
                if self.details is not None:
                    from .cinema.roles import DETAILS

                    pieces = self.details(features.flatten(1).T)
                    maps = pieces.T.reshape(-1, *features.shape[1:]).cpu().numpy()
                    evidence.details = dict(zip(DETAILS, maps, strict=True))
                if self.points is not None:
                    logits = self.points(features.flatten(1).T[None])[0]
                    evidence.set_points(logits.T.reshape(-1, *features.shape[1:]).cpu().numpy())
            return output, materials, evidence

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
        save_selection=False,
        frame_workers=1,
        studio=False,
        context=True,
        progress=None,
        frame_progress=None,
        web=False,
        guide=None,
    ):
        """Stage callbacks and optional (submitted frames, total) callbacks run on the caller thread."""
        if guide is not None:
            if not self.student or strength != 1.0:
                raise ValueError("Brush guidance requires Student mode and sets its own strength")
            strength = guide.amount / 100
        count = round(seconds * fps)
        if count < 2 or fps < 1:
            raise ValueError("Choose a duration and frame rate giving at least two frames")
        if not 0 <= strength <= 2:
            raise ValueError("strength must be in [0, 2]")
        if source.resolve() == dest.resolve():
            raise ValueError("Input and output must be distinct")
        studio = studio or self.cinema is not None or self.student
        cuda_device = "cuda:0" if self.cinema is not None else self.device
        if self._cuda is not None:
            self._cuda.reset_peak_memory_stats(cuda_device)
        start = perf_counter()
        image = open_rgb(source)
        rgb = display_image(image, side)
        # Avoid erasing hair-thin strands or printed strokes in thumbnail-sized previews.
        working = display_image(image, 320) if studio and side < 320 else rgb
        decoded = perf_counter()
        if studio and (self.motion_only or not layers):
            raise ValueError("Studio requires materials and layers")
        if progress:
            progress("predict")
        output, materials, evidence = self.analyze(image, studio=studio, context=context)
        predicted = perf_counter()
        text = (
            self.guard(working, small_print=studio) if self.guard else np.zeros(working.shape[:2], np.float32)
        )
        if save_selection:
            from .cinema.affinity import save_selection as store_selection

            dest.parent.mkdir(parents=True, exist_ok=True)
            store_selection(dest.with_suffix(".edit.npz"), evidence, text)
        phases = {}
        if studio:
            from .studio.director import build_scene

            if self.cinema is not None:
                from .cinema.director import compose

                t0 = perf_counter()
                if progress:
                    progress("locate")
                targets = self.cinema.locate(image)
                t1 = perf_counter()
                if progress:
                    progress("segment")
                regions = self.cinema.segment(Image.fromarray(working), targets)
                t2 = perf_counter()
                if progress:
                    progress("compose")
                advice = self.cinema.suggest_motion(image)
                t3 = perf_counter()
                loop = compose(
                    working,
                    output,
                    materials,
                    text,
                    strength,
                    evidence,
                    regions,
                    self.cinema.fill,
                    advice=advice,
                )
                phases = {
                    "locate_s": t1 - t0,
                    "segment_s": t2 - t1,
                    "choice_s": t3 - t2,
                    "compose_s": perf_counter() - t3,
                }
            elif self.student:
                from .cinema.student import build_student

                if progress:
                    progress("compose")

                def automatic():
                    scene = build_student(working, output, materials, text, strength, evidence)
                    if self.advisor is not None:
                        scene = self.advisor(scene, working, output, materials, text, evidence)
                    return scene

                affinity = None
                if guide is not None and guide.picks:
                    from .cinema.affinity import FILE, load_weights

                    affinity = load_weights(self.model_dir / FILE)
                loop = automatic() if guide is None else guide.compose(
                    working, output, materials, text, evidence, strength, automatic, affinity=affinity
                )
            else:
                if progress:
                    progress("compose")
                loop = build_scene(working, output, materials, text, strength, evidence)
            if self.cinema is not None or self.student:
                from .cinema.print_light import pin_print

                pin_print(loop, self.guard)
            if working is not rgb:
                loop.preview = rgb
                loop.info["working_size"] = [working.shape[1], working.shape[0]]
            subject = loop.name
            cutout = loop.cutout
        else:
            plan = make_plan(rgb, output, materials, text, layers=layers)
            loop = Loop(rgb, plan, strength)
            subject = plan.subject
            cutout = plan.cutout
        planned = perf_counter()
        if progress:
            progress("render")
        write_loop(loop, dest, count, fps, workers=frame_workers, web=web, progress=frame_progress)
        done = perf_counter()
        if save_maps:
            maps = {"prediction": output, "detected_text": text}
            if studio:
                maps.update(guard=loop.guard, applied=loop.control, **loop.extra)
                if loop.matte is not None and cutout is None:
                    maps["matte"] = loop.matte
                if evidence.activity is not None:
                    maps["activity"] = evidence.activity
                if evidence.response is not None:
                    maps["response"] = evidence.response
                if self.student:
                    maps["choices"] = evidence.choices
                    if evidence.points is not None:
                        maps["points"] = evidence.points
                    if evidence.intent:
                        maps["intent"] = np.float32(list(evidence.intent.values()))
                    maps.update({"actor_" + k: v for k, v in evidence.actors.items()})
                    maps.update({"part_" + k: v for k, v in evidence.details.items()})
                maps.update({"material_" + k: v for k, v in evidence.surfaces.items()})
                maps.update({"score_" + k: v for k, v in evidence.concepts.items()})
            else:
                maps.update(
                    flow=plan.flow,
                    sway=plan.sway,
                    ripple=plan.ripple,
                    guard=plan.guard,
                    light=plan.light,
                )
            if cutout is not None:
                maps["cutout"] = cutout
            if working is not rgb:
                import cv2

                for name, field in maps.items():
                    if name == "region_masks":
                        maps[name] = np.stack(
                            [
                                cv2.resize(m, rgb.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
                                for m in field
                            ]
                        )
                        continue
                    if np.shape(field) == working.shape[:2]:
                        maps[name] = cv2.resize(field, rgb.shape[:2][::-1], interpolation=cv2.INTER_AREA)
            np.savez_compressed(dest.with_suffix(".maps.npz"), **maps)
        return {
            "output": str(dest),
            "width": rgb.shape[1],
            "height": rgb.shape[0],
            "frames": count,
            "frame_workers": frame_workers,
            "fps": fps,
            "subject": subject,
            "cutout": cutout is not None,
            **({"studio": loop.info} if studio else {}),
            "material_model": bool(materials),
            "text_detector": bool(self.guard),
            "device": str(self.device),
            "runtime": "onnxruntime" if self._lite is not None else "torch",
            **({"cinema": {"device": cuda_device, **phases}} if phases else {}),
            "decode_s": decoded - start,
            "predict_s": predicted - decoded,
            "plan_s": planned - predicted,
            "render_encode_s": done - planned,
            "total_s": done - start,
            "peak_mib": self._cuda.max_memory_allocated(cuda_device) / 2**20
            if self._cuda is not None
            else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Directory with head.safetensors or motion.onnx",
    )
    parser.add_argument("--encoder", type=Path, help="Local DINOv2 Small directory")
    parser.add_argument("--out", type=Path, default=Path("outputs/cover-motion"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--size", type=int, default=512, help="Longest output side in pixels")
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--frame-workers",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="CPU rendering threads per loop",
    )
    parser.add_argument("--strength", type=float, default=1)
    parser.add_argument("--motion-only", action="store_true", help="Disable the optional material model")
    parser.add_argument("--no-layers", action="store_true", help="Use a single warp without cutouts")
    parser.add_argument(
        "--web", action="store_true", help="Encode a smaller streaming copy in place of the master"
    )
    parser.add_argument(
        "--progress", action="store_true", help="Emit JSON lines with stages and submitted frame counts"
    )
    parser.add_argument("--save-maps", action="store_true", help="Save control maps next to each loop")
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Infer the composition and animate related parts together",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use the distilled scene estimate without the optional vision tower",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--cinema",
        type=Path,
        metavar="DIRECTORY",
        help="Use local visual grounding and segmented layers (implies --studio)",
    )
    modes.add_argument(
        "--student",
        action="store_true",
        help="Use the distilled motion choice head and Cinema renderer without a vision generator (implies --studio)",
    )
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Quantize the Cinema language model to NF4 during loading",
    )
    parser.add_argument("--guide", metavar="JSON", help="Student brush instructions for one image")
    parser.add_argument("--save-selection", action="store_true", help="Save private Student edit grids")
    args = parser.parse_args()
    guide = None
    if args.guide is not None:
        from .controls import Guide

        if not args.student or args.strength != 1.0 or len(args.images) != 1:
            parser.error("--guide takes one --student input and sets its own strength")
        try:
            guide = Guide.parse(args.guide)
        except ValueError as exc:
            parser.error(str(exc))
    if args.save_selection and not args.student:
        parser.error("--save-selection requires --student")
    if args.low_memory and not args.cinema:
        parser.error("--low-memory requires --cinema")
    if (args.studio or args.cinema or args.student) and (args.motion_only or args.no_layers):
        parser.error("--studio requires materials and layers")
    if len({p.stem.casefold() for p in args.images}) != len(args.images):
        parser.error("Use distinct filename stems for a batch")
    start = perf_counter()
    animator = CoverAnimator(
        args.model,
        device=args.device,
        encoder=args.encoder,
        motion_only=args.motion_only,
        cinema=args.cinema,
        low_memory=args.low_memory,
        student=args.student,
    )
    print(json.dumps({"load_s": perf_counter() - start}), flush=True)

    def stage(name):
        print(json.dumps({"stage": name}), flush=True)

    def submitted(done, total):
        if done == total or done % max(1, total // 24) == 0:
            print(json.dumps({"submitted": done, "total": total}), flush=True)

    for path in args.images:
        report = animator.animate(
            path,
            args.out / (path.stem + ".mp4"),
            side=args.size,
            seconds=args.seconds,
            fps=args.fps,
            frame_workers=args.frame_workers,
            studio=args.studio,
            context=not args.compact,
            strength=args.strength,
            guide=guide,
            layers=not args.no_layers,
            save_maps=args.save_maps,
            save_selection=args.save_selection,
            web=args.web,
            progress=stage if args.progress else None,
            frame_progress=submitted if args.progress else None,
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
