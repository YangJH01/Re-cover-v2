"""Extract natural-period candidates for human confirmation over three playbacks."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from inference.engines.wan_lite import export_video_mp4
from .eval_sheet import crop_square, dense_flow, load_rois, roi_mask


def resample(path, crop, size, fps):
    cap = cv2.VideoCapture(str(path))
    frames = []
    used = count = 0
    previous = None
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"Missing source frame rate: {path}")
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if count == 0:
                h, w = bgr.shape[:2]
                x, y, side = crop_square(crop, w, h)
                origin = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                last = 0.0
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - origin
            if not np.isfinite(timestamp) or timestamp <= last:
                timestamp = max(count / rate, last + 1 / rate) if count else 0
            # A presentation timestamp starts the display interval of this frame.
            stop = int(np.ceil(timestamp * fps - 1e-6))
            if previous is not None and stop > len(frames):
                frames.extend([previous] * (stop - len(frames)))
                used += 1
            rgb = cv2.cvtColor(bgr[y:y+side, x:x+side], cv2.COLOR_BGR2RGB)
            previous = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS))
            last = timestamp
            count += 1
        if previous is None:
            raise ValueError(f"No decodable frames: {path}")
        stop = int(np.ceil((last + 1 / rate) * fps - 1e-6))
        if stop > len(frames):
            frames.extend([previous] * (stop - len(frames)))
            used += 1
    finally:
        cap.release()
    stats = dict(source_fps=rate, source_frame_count=count, source_width=w, source_height=h,
                 resampled_frame_count=len(frames), duplicated_samples=len(frames)-used,
                 dropped_frames=count-used)
    return np.stack(frames), dict(spec=crop, x=x, y=y, size=side), stats


def search(frames, boxes, args):
    images = np.stack([cv2.resize(f, (128, 128), interpolation=cv2.INTER_AREA)
                       for f in frames]).astype(np.float32) / 255
    lengths = ([args.fixed_frames] if args.fixed_frames is not None else
               range(args.min_frames, min(len(images)-6, args.max_frames)+1))
    lengths = [length for length in lengths if 2 <= length <= len(images)-6]
    if not lengths:
        return []
    mask = roi_mask(boxes, 128, 128) if boxes is not None else np.ones((128, 128), bool)
    if not mask.any():
        return []
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    # Farneback's polynomial solver expects 8-bit intensity contrast.
    flows = [dense_flow(a * 255, b * 255) / 128 for a, b in zip(gray, gray[1:])]
    step = [np.abs(b-a)[mask].mean() for a, b in zip(images, images[1:])]
    motion = [np.linalg.norm(f, axis=2)[mask].mean() for f in flows]
    sums = np.pad(np.cumsum([step, motion], axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    matches = []
    for length in lengths:
        starts = np.arange(2, len(images)-length-3)
        activity = (sums[:, starts+length-1] - sums[:, starts]).max(axis=0) / (length-1)
        valid = activity >= args.min_motion
        if not valid.any():
            continue
        # Each pair contributes to up to five starts. Compute its cost once.
        costs = [cv2.norm(images[i], images[i+length], cv2.NORM_L1) / images[i].size
                 + args.lambda_flow * cv2.norm(flows[i], flows[i+length], cv2.NORM_L1) / flows[i].size
                 for i in range(len(flows)-length)]
        context = np.convolve(costs, np.full(5, 0.2), mode="valid")
        for i in np.flatnonzero(valid & (context <= args.max_cost)):
            matches.append((float(context[i]), int(starts[i]), length, float(activity[i])))
    selected = []
    for cost, start, length, activity in sorted(matches):
        if any(abs(start-r["start_frame"]) < 8 and abs(length-r["length_frames"]) < 6
               for r in selected):
            continue
        wrap = float(np.abs(images[start] - images[start+length-1]).mean())
        selected.append(dict(cost=cost, start_frame=start, length_frames=length,
                             roi_motion=activity, wrap_diff_01=wrap))
        if len(selected) == args.top_k:
            break
    return selected


def verify(path, length, fps):
    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count == 0:
                first = frame.astype(np.float32)
            last = frame
            count += 1
        if count != length or not np.isclose(rate, fps):
            raise ValueError(f"Encoded {path} has {count} frames at {rate} fps, expected {length} at {fps}")
        return dict(decoded_frames=count, decoded_fps=rate,
                    post_encode_wrap_diff_255=float(np.abs(last.astype(np.float32)-first).mean()))
    finally:
        cap.release()


def extract(path, args):
    frames, crop, stats = resample(path, args.crop, args.size, args.fps)
    rois = load_rois(args.roi_config, path.stem)
    candidates = search(frames, rois.get("motion"), args)
    out = args.output_dir / path.stem
    out.mkdir(parents=True, exist_ok=True)
    report = dict(source_video=str(path), crop=crop, target_size=args.size, target_fps=args.fps,
                  interpolation="LANCZOS", resampling=stats, candidates=candidates)
    if candidates:
        report.update(status="candidates_extracted", review_status="candidate")
    else:
        report.update(status="no_valid_loop", reason="No interval met length, motion and boundary cost requirements")
    current_files = set()
    for rank, row in enumerate(candidates, 1):
        name = f"candidate_{rank:02d}"
        start, length = row["start_frame"], row["length_frames"]
        segment = frames[start:start+length]
        mp4 = export_video_mp4(segment, out / f"{name}.mp4", args.fps)
        png = out / f"{name}_f0.png"
        Image.fromarray(segment[0]).save(png)
        current_files.update((mp4.name, png.name))
        row.update(rank=rank, candidate_id=name, mp4_path=str(mp4), f0_path=str(png),
                   duration_sec=length/args.fps, **verify(mp4, length, args.fps))
        if args.export_49f_variant:
            indices = np.arange(49) * length // 49
            derivative = export_video_mp4(segment[indices], out / f"{name}_derivative_49f.mp4", args.fps)
            current_files.add(derivative.name)
            row["derivative_49f"] = dict(path=str(derivative), speed_ratio=length/49,
                                         note="speed_altered_derivative")
    # Only the extractor's ranked outputs belong to this run.
    generated = re.compile(r"candidate_(?:0[1-9]|[1-9][0-9]+)(?:\.mp4|_f0\.png|_derivative_49f\.mp4)")
    for artifact in out.glob("candidate_*"):
        if artifact.name not in current_files and generated.fullmatch(artifact.name) and artifact.is_file():
            artifact.unlink()
    (out / "loop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/gt_candidates"))
    p.add_argument("--crop", default="center")
    p.add_argument("--size", default=512, type=int)
    p.add_argument("--fps", default=16, type=int)
    p.add_argument("--min-frames", default=32, type=int)
    p.add_argument("--max-frames", default=80, type=int)
    p.add_argument("--fixed-frames", type=int)
    p.add_argument("--top-k", default=3, type=int)
    p.add_argument("--roi-config", type=Path)
    p.add_argument("--lambda-flow", default=0.5, type=float)
    p.add_argument("--min-motion", default=0.004, type=float)
    p.add_argument("--max-cost", default=0.12, type=float)
    p.add_argument("--export-49f-variant", action="store_true")
    args = p.parse_args(argv)
    if min(args.size, args.fps, args.top_k) < 1 or args.size % 2:
        p.error("size must be positive and even for yuv420p; fps and top-k must be positive")
    if args.fixed_frames is None and not 2 <= args.min_frames <= args.max_frames:
        p.error("expected 2 <= min-frames <= max-frames")
    if args.fixed_frames is not None and args.fixed_frames < 2:
        p.error("fixed-frames must be at least 2")
    extensions = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}
    paths = sorted(f for f in args.input.iterdir() if f.is_file() and f.suffix.lower() in extensions
                   ) if args.input.is_dir() else [args.input]
    if not paths:
        p.error(f"No input videos in {args.input}")
    for path in paths:
        extract(path, args)


if __name__ == "__main__":
    main()
