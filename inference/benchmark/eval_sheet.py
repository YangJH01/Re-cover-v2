"""Measure loop diagnostics and render human and score-blind review sheets.

Human checklist values are pass, fail, or unknown.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


COLORS = {"motion": "#59e783", "static_text": "#4ce3f5", "static_bg": "#ffe45e"}
CHECKLIST = ("boundary_continuity", "required_object_motion", "directional_temporal_naturalness",
             "structure_composition_preservation", "text_static_preservation")


def crop_square(spec, width, height):
    side = min(width, height)
    offsets = {"left": 0, "right": width-side, "center": (width-side)//2}
    if spec.strip().lower() in offsets:
        return offsets[spec.strip().lower()], (height-side)//2, side
    try:
        x, y, side = map(int, spec.split(","))
    except ValueError as exc:
        raise ValueError(f"Expected center, left, right, or x,y,size; got {spec!r}") from exc
    if min(x, y) < 0 or side <= 0 or x+side > width or y+side > height:
        raise ValueError(f"Crop {spec!r} exceeds {width}x{height} or has invalid size")
    return x, y, side


def load_rois(path, *stems):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not any(key in data for key in COLORS):
        data = next((data[s] for s in (*stems, "default") if s in data), {})
    result = {}
    for key in COLORS.keys() & data.keys():
        boxes = np.asarray(data[key], dtype=float).reshape(-1, 4).clip(0, 1)
        result[key] = [box for box in boxes if box[0] < box[2] and box[1] < box[3]]
    return result


def rectangles(boxes, w, h):
    for x1, y1, x2, y2 in boxes:
        yield int(x1*w), int(y1*h), math.ceil(x2*w), math.ceil(y2*h)


def roi_mask(boxes, w, h):
    mask = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in rectangles(boxes, w, h):
        mask[y1:y2, x1:x2] = True
    return mask


def dense_flow(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def blur(image):
    return cv2.GaussianBlur(image, (11, 11), 1.5)


def ssim_against(first):
    a = first.astype(np.float32)
    mu = blur(a)
    variance = blur(a*a) - mu*mu
    c1, c2 = (0.01*255)**2, (0.03*255)**2

    def compare(frame):
        b = frame.astype(np.float32)
        mb = blur(b)
        covariance = blur(a*b) - mu*mb
        numerator = (2*mu*mb+c1) * (2*covariance+c2)
        denominator = (mu*mu+mb*mb+c1) * (variance+(blur(b*b)-mb*mb)+c2)
        return (numerator / denominator).mean(axis=2)

    return compare


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"Loop evaluation requires at least two decoded frames in {path}")
    return frames, fps


def edge_map(gray):
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                         cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def camera_metrics(grays, mask):
    h, w = mask.shape
    points = cv2.goodFeaturesToTrack(grays[0], 150, 0.015, 3, mask=mask.astype(np.uint8))
    shifts, angles = [], []
    if points is not None and len(points) >= 6:
        for gray in grays[1:]:
            tracked, status, _ = cv2.calcOpticalFlowPyrLK(grays[0], gray, points, None)
            if tracked is None:
                continue
            xy = tracked[:, 0]
            valid = (status.ravel() == 1) & ((xy >= 0) & (xy < [w, h])).all(axis=1)
            if valid.sum() < 6:
                continue
            matrix, _ = cv2.estimateAffinePartial2D(points[valid], tracked[valid], method=cv2.RANSAC)
            if matrix is not None:
                shifts.append(math.hypot(*matrix[:, 2]) * 512/w)
                angles.append(abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))))
    return dict(camera_status="ok" if shifts else "unknown", camera_shift_px_max=max(shifts, default=None),
                camera_rot_deg_max=max(angles, default=None))


def analyze(frames, rois, motion_type="auto"):
    h, w = frames[0].shape[:2]
    fw = min(w, 256)
    fh = max(1, round(h*fw/w))
    masks = {k: roi_mask(boxes, w, h) for k, boxes in rois.items() if boxes}
    flow_masks = {k: roi_mask(rois[k], fw, fh) for k in masks}
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    small = [cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA) for g in grays]
    first = frames[0].astype(np.float32)
    compare = ssim_against(first)
    edges = edge_map(grays[0]) if "static_text" in masks else None
    steps, deviations, similarities = [], [], []
    text_l1, text_ssim, text_edge, bg_l1, motion_steps = [], [], [], [], []
    # Accumulate flow statistics without retaining a dense field per frame.
    count = len(frames)-1
    mid = count//2
    halves = np.zeros((2, fh, fw, 2), np.float32)
    motion_map = np.zeros((fh, fw), np.float32)
    prev = first
    for t in range(1, count+1):
        cur = frames[t].astype(np.float32)
        step = np.abs(cur-prev)
        diff = np.abs(cur-first)
        similarity = compare(cur)
        steps.append(float(step.mean()))
        deviations.append(float(diff.mean()))
        similarities.append(float(similarity.mean()))
        field = dense_flow(small[t-1], small[t]) * (512/fw)
        if t == 1:
            first_flow = field
        halves[int(t > mid)] += field
        motion_map += np.linalg.norm(field, axis=2)
        if "motion" in masks:
            motion_steps.append(step[masks["motion"]].mean())
        if "static_bg" in masks:
            bg_l1.append(diff[masks["static_bg"]].mean())
        if "static_text" in masks:
            mask = masks["static_text"]
            text_l1.append(diff[mask].mean())
            text_ssim.append(similarity[mask].mean())
            text_edge.append(np.abs(edge_map(grays[t])-edges)[mask].mean())
        prev = cur
    motion_map /= count
    halves[0] /= max(mid, 1)
    halves[1] /= count-mid
    norms = [np.linalg.norm(v) for v in halves]
    cosine = float(np.sum(halves[0]*halves[1])/(norms[0]*norms[1]+1e-8)) if min(norms) >= 1e-4 else 0.
    median = float(np.median(steps))
    seam = deviations[-1]
    wrap = dense_flow(small[-1], small[0]) * (512/fw)
    delta = np.linalg.norm(wrap - (field+first_flow)*0.5, axis=2)
    bundle = dict(abs_seam_diff=seam, interior_step_median=median,
                  interior_step_p95=float(np.percentile(steps, 95)), interior_step_max=max(steps),
                  max_jump_frame_idx=int(np.argmax(steps))+1,
                  seam_percentile_in_interior=float(100*np.mean(np.asarray(steps) <= seam)),
                  seam_ratio=seam/median if median >= 0.5 else None, boundary_flow_delta=float(delta.mean()),
                  duplicate_boundary_frame=seam < 0.05 and median >= 0.5)
    flow_mean = float(motion_map.mean())
    motion = dict(flow_mean=flow_mean, flow_p90=float(np.percentile(motion_map, 90)),
                  active_area_ratio=float(np.mean(motion_map >= 0.25)), half_flow_cosine=cosine,
                  motion_type=motion_type,
                  is_ping_pong_suspect=None if motion_type == "oscillating" else bool(cosine < -0.5))
    regions = {}
    if motion_steps:
        values = motion_map[flow_masks["motion"]]
        motion_flow_mean = float(values.mean())
        motion_step_median = float(np.median(motion_steps))
        motion_seam = float(diff[masks["motion"]].mean())  # Final frame against the first.
        regions["motion"] = dict(flow_mean=motion_flow_mean, step_diff_mean=float(np.mean(motion_steps)),
                                 active_area_ratio=float(np.mean(values >= 0.25)), abs_seam_diff=motion_seam,
                                 step_median=motion_step_median,
                                 seam_ratio=motion_seam/motion_step_median if motion_step_median >= 0.5 else None)
        motion.update(static_trap_scope="motion_roi", is_static_trap=bool(motion_step_median < 0.5 and motion_flow_mean < 0.15))
    else:
        motion.update(static_trap_scope="global", is_static_trap=bool(median < 0.5 and flow_mean < 0.15))
    if text_l1:
        regions["static_text"] = dict(f0_l1_max=float(max(text_l1)), f0_ssim_min=float(min(text_ssim)),
                                      edge_diff_max=float(max(text_edge)))
    if bg_l1:
        regions["static_bg"] = dict(f0_l1_mean=float(np.mean(bg_l1)),
                                    flow_mean=float(motion_map[flow_masks["static_bg"]].mean()),
                                    **camera_metrics(grays, masks["static_bg"]))
    metrics = dict(seam_bundle=bundle, motion_metrics=motion, roi_metrics=regions or None,
                   f0_deviation=dict(l1_end=seam, l1_max=max(deviations), ssim_end=similarities[-1],
                                     ssim_min=min(similarities)), checklist_template=dict.fromkeys(CHECKLIST, "unknown"))
    return metrics, motion_map, steps


def heatmap(values, vmax, palette):
    levels = np.rint(np.clip(values/vmax, 0, 1)*255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(cv2.applyColorMap(levels, palette), cv2.COLOR_BGR2RGB))


def scorecard(draw, x, metrics, steps, font):
    seam, motion = metrics["seam_bundle"], metrics["motion_metrics"]
    values = {k: seam[k] for k in ("abs_seam_diff", "interior_step_median", "seam_ratio",
                                    "seam_percentile_in_interior")}
    values.update({k: motion[k] for k in ("flow_mean", "active_area_ratio", "half_flow_cosine", "is_static_trap")})
    values["f0_ssim_min"] = metrics["f0_deviation"]["ssim_min"]
    for group, key in (("motion", "seam_ratio"), ("static_text", "edge_diff_max"), ("static_bg", "camera_shift_px_max")):
        region = (metrics["roi_metrics"] or {}).get(group)
        if region:
            values[f"{group}.{key}"] = region[key]
    for i, (key, value) in enumerate(values.items()):
        label = "N/A" if value is None else str(value) if isinstance(value, bool) else f"{value:.3f}"
        draw.text((x, 30+15*i), f"{key}  {label}", font=font, fill="#edefef")
    jump = seam["max_jump_frame_idx"]
    draw.text((x, 217), f"Step diff   peak F{jump} (gold)   seam (red)", font=font, fill="white")
    samples = [*steps, seam["abs_seam_diff"]]
    ymax = max(max(samples), 0.01)
    points = [(x+round(i*245/(len(samples)-1)), 282-round(v*42/ymax)) for i, v in enumerate(samples)]
    draw.line(points, fill="#78bfe7", width=2)
    for (px, py), color in [(points[jump-1], "#ffcb50"), (points[-1], "#ff6363")]:
        draw.ellipse((px-3, py-3, px+3, py+3), fill=color)


def render(out, stem, frames, metrics, motion_map, steps, rois, vmax):
    canvas = Image.new("RGB", (1120, 782), "#141418")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    def tile(image, x, y, width, height, label):
        draw.text((x+5, y), label, fill="white", font=font)
        image = ImageOps.contain(image, (width-8, height-22), Image.Resampling.LANCZOS)
        canvas.paste(image, (x+(width-image.width)//2, y+20))

    f0 = Image.fromarray(frames[0])
    overlay = ImageDraw.Draw(f0)
    for key, boxes in rois.items():
        for l, t, r, b in rectangles(boxes, *f0.size):
            overlay.rectangle((l, t, r-1, b-1), outline=COLORS[key])
    diff = np.abs(frames[-1].astype(np.float32)-frames[0].astype(np.float32)).mean(axis=2)
    tile(f0, 0, 4, 280, 245, "F0")
    tile(heatmap(diff, 40, cv2.COLORMAP_INFERNO), 280, 4, 280, 245, "Boundary difference | fixed scale 0-40")
    tile(heatmap(motion_map, vmax, cv2.COLORMAP_TURBO), 560, 4, 280, 245, "Mean motion | 512 px reference")
    gradient = np.linspace(0, vmax, 220)[None, :].repeat(8, axis=0)
    canvas.paste(heatmap(gradient, vmax, cv2.COLORMAP_TURBO), (590, 254))
    draw.text((590, 264), "0", font=font, fill="white")
    draw.text((751, 264), f"{vmax:g} px/f", font=font, fill="white")
    n = len(frames)
    jump = metrics["seam_bundle"]["max_jump_frame_idx"]
    indices = [max(0,n-3), n-2, n-1, 0, 1, min(2,n-1), jump]
    for i, idx in enumerate(indices):
        label = "Max jump" if i == 6 else "End" if i < 3 else "Start"
        tile(Image.fromarray(frames[idx]), 160*i, 303, 160, 151, f"{label}  F{idx}")
    draw.line((480, 302, 480, 453), fill="#ffcb50", width=3)
    for i, idx in enumerate(np.linspace(0, n-1, 8).round().astype(int)):
        tile(Image.fromarray(frames[idx]), 280*(i%4), 458+162*(i//4), 280, 160, f"F{idx}")
    blind = canvas.copy()
    panel = ImageDraw.Draw(blind)
    panel.text((846, 6), "BLIND EVAL (NO SCORES)", fill="white", font=font)
    for i, (key, color) in enumerate(COLORS.items()):
        panel.text((846, 48+24*i), key, fill=color, font=font)
    blind.save(out / f"{stem}.vlm_sheet.png", compress_level=1)
    draw.text((846, 6), "Loop diagnostics", fill="white", font=font)
    scorecard(draw, 846, metrics, steps, font)
    canvas.save(out / f"{stem}.eval_sheet.png", compress_level=1)


def evaluate(path, source, config, out, crop, vmax, motion_type="auto"):
    frames, fps = read_video(path)
    h, w = frames[0].shape[:2]
    rois = load_rois(config, path.stem, source.stem if source else None)
    metrics, motion_map, steps = analyze(frames, rois, motion_type)
    metrics["video_info"] = dict(video_path=str(path), num_frames=len(frames), fps=fps, width=w, height=h)
    metrics["source_to_f0"] = None
    if source is not None:
        with Image.open(source) as image:
            rgb = image.convert("RGB")
        if rgb.width*h != rgb.height*w or crop.strip().lower() not in {"center", "left", "right"}:
            x, y, side = crop_square(crop, *rgb.size)
            rgb = rgb.crop((x, y, x+side, y+side))
        aligned = np.asarray(rgb.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
        metrics["source_to_f0"] = dict(l1_255=float(np.abs(aligned-frames[0].astype(np.float32)).mean()),
                                      ssim=float(ssim_against(aligned)(frames[0]).mean()))
    out.mkdir(parents=True, exist_ok=True)
    render(out, path.stem, frames, metrics, motion_map, steps, rois, vmax)
    (out / f"{path.stem}.eval.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--source-image", type=Path)
    p.add_argument("--roi-config", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--crop", default="center")
    p.add_argument("--flow-vmax", type=float, default=5.0)
    p.add_argument("--motion-type", choices=("auto", "unidirectional", "oscillating"), default="auto")
    args = p.parse_args(argv)
    if not np.isfinite(args.flow_vmax) or args.flow_vmax <= 0:
        p.error("flow-vmax must be finite and positive")
    batch = args.video.is_dir()
    paths = sorted(f for f in args.video.iterdir() if f.is_file() and f.suffix.lower() == ".mp4") if batch else [args.video]
    if not paths:
        p.error(f"No MP4 files in {args.video}")
    for path in paths:
        source = args.source_image
        if source and source.is_dir():
            source = next((f for f in sorted(source.iterdir()) if f.stem == path.stem
                           and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}), None)
        elif batch and source and source.stem != path.stem:
            source = None
        evaluate(path, source, args.roi_config, args.output_dir or path.parent, args.crop, args.flow_vmax,
                 motion_type=args.motion_type)


if __name__ == "__main__":
    main()
