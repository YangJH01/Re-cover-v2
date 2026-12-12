"""Deterministic RGB rendering from a learned single-image motion plan."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import tau
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import imageio.v2 as imageio
import numpy as np

from inference.motion_field import FlowField

from .planner import Plan, blur, smoothstep


def _shift(image, x, y):
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _foreground(image, mask):
    # Fill behind the cutout once, rather than estimating a different background
    # for every frame. Sample premultiplied color at the moving edge.
    hole = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    background = cv2.inpaint(image, hole, 3, cv2.INPAINT_NS)
    alpha = blur(mask.astype(np.float32), 0.55)
    rgba = np.dstack([image * alpha[..., None], alpha])
    return background.astype(np.float32), rgba


class Loop:
    """Evaluate any normalized time. Export only indices 0 through N-1."""

    def __init__(self, image, plan: Plan, strength=1.0):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected RGB uint8 source")
        if not 0 <= strength <= 2:
            raise ValueError("strength must be in [0, 2]")
        self.image = image
        h, w = image.shape[:2]
        u = min(h, w) / 512
        self.y, self.x = np.indices((h, w), dtype=np.float32)
        x, y = self.x / w, self.y / h
        self.strength = strength
        self.guard = plan.guard[..., None]
        self.plate = image.astype(np.float32)
        self.layer = None
        self.flow = None
        self.ripple = None
        self.wind = None
        if plan.cutout is not None and plan.sway.max() > 0.04:
            self.plate, self.layer = _foreground(image, plan.cutout)
        if np.max(np.abs(plan.flow)) > 0.02:
            # Two half-cycle pairs with a smoothly varying blend hide simultaneous resets.
            phase = 0.5 + 0.27 * np.sin(tau * (1.35 * x + y)) + 0.21 * np.cos(tau * (x - 1.6 * y))
            self.flow = FlowField(
                plan.flow[:, :, 0] * w * 0.065 * strength,
                plan.flow[:, :, 1] * h * 0.065 * strength,
                phase_mix=phase,
            )
        self.water = plan.subject == "water"
        if plan.ripple.max() > 0.04:
            refraction = 5.8 if self.water else 3.1
            self.ripple = (
                plan.ripple * (refraction * u * strength),
                tau * (y * 5.4 + x * 0.63),
                tau * (y * 2.1 - x * 1.6),
            )
        if plan.sway.max() > 0.04:
            control = plan.sway
            if self.layer is not None:
                # Extend displacement across the edge of the moving foreground.
                # Alpha, not the velocity, cuts out the moved object.
                radius = max(1, round(7 * u))
                control = blur(cv2.dilate(control, np.ones((radius * 2 + 1,) * 2, np.uint8)), max(0.8, 5 * u))
            else:
                control = blur(control, max(1.0, 5 * u))
            ax, ay = plan.axis.transpose(2, 0, 1)
            if plan.subject == "hair":
                iy = np.nonzero(plan.sway > 0.4)[0]
                start, end = np.percentile(iy, [4, 92]).tolist() if iy.size else (0, h)
                anchor = smoothstep(self.y, start - 0.04 * h, max(end, start + 1))
                control = control * (0.08 + 0.92 * anchor)
                angle = tau * (1.35 * y + 0.28 * x)
                dx, dy = 7.5 + ax, 2.1 + ay
            elif plan.subject == "fabric":
                angle = tau * (1.85 * x + 0.62 * y)
                dx, dy = 3.2 + ax, 5.8 + ay
                if self.layer is None:
                    control = control * 0.34
            else:
                angle = tau * (0.65 * x + 1.05 * y)
                dx, dy = 2.6 + 2.8 * ax, 1.3 + 2.8 * ay
            amount = control * (u * strength)
            self.wind = (amount * dx, amount * dy, angle, tau * (x * 0.8 + y * 1.6), control)
        self.light = plan.light * strength * 11
        self.light_phase = tau * (x * 1.07 - y * 0.58)
        self.highlight = None
        if plan.subject == "low-confidence":
            # Avoid inventing a displacement when the controls are weak. Sweep
            # light over existing highlights, keeping their hue and geometry.
            radiance = self.plate * plan.light[..., None]
            self.highlight = (radiance * 0.12 + blur(radiance, 6 * u) * 0.07) * strength
            self.light.fill(0)

    def frame(self, t):
        if not np.isfinite(t):
            raise ValueError("Expected finite time")
        if self.strength == 0:
            return self.image.copy()
        p = t % 1.0
        angle = tau * p
        bg = self.plate if self.flow is None else self.flow.render(self.plate, p)
        if self.ripple is not None:
            amount, a, b = self.ripple
            dx = amount * (np.sin(a - 2 * angle) + 0.4 * np.sin(b + angle))
            dy = amount * (0.45 * np.cos(a - 2 * angle) + 0.6 * np.cos(b + angle))
            bg = _shift(bg, self.x - dx, self.y - dy)
        if self.wind is not None:
            ax, ay, a, b, control = self.wind
            s = np.sin(a - 2 * angle)
            dx = ax * (0.80 * s + 0.25 * np.sin(b - angle))
            dy = ay * (0.78 * np.cos(a - 2 * angle) + 0.31 * np.sin(b + angle))
            source = bg if self.layer is None else self.layer
            warped = _shift(source, self.x - dx, self.y - dy)
            shading = (1 + self.strength * 0.036 * control * s)[..., None]
            if self.layer is None:
                bg = warped * shading
            else:
                bg = bg * (1 - warped[..., 3:]) + warped[..., :3] * shading
        sweep = np.sin(self.light_phase + angle)
        glow = self.light * sweep
        if self.ripple is not None and self.water:
            # Caustic highlights follow the same periodic basis as refraction.
            amount, a, b = self.ripple
            glint = np.cos(a - 2 * angle + 0.8 * np.sin(b + angle))
            glow += amount * (0.43 * glint + 1.9 * np.maximum(glint, 0) ** 8)
        result = bg + glow[..., None]
        if self.highlight is not None:
            result += self.highlight * sweep[..., None]
        result += (self.image - result) * self.guard
        return np.rint(result).clip(0, 255).astype(np.uint8)

    def frames(self, count, *, workers=1):
        if count < 2:
            raise ValueError("A loop needs at least two frames")
        if workers not in (1, 2, 3, 4):
            raise ValueError("Use one to four frame workers")
        if workers == 1:
            for i in range(count):
                yield self.frame(i / count)
            return
        # Each frame reads the same immutable plan. Bound the number of
        # in-flight frames and send them to the encoder in presentation order.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for i in range(count):
                pending.append(pool.submit(self.frame, i / count))
                if len(pending) == workers:
                    yield pending.popleft().result()
            for frame in pending:
                yield frame.result()


def write_loop(loop: Loop, path: Path, count: int, fps: int, *, workers=1, web=False, progress=None):
    """Stream frames and replace the destination only after encoding succeeds."""
    if path.suffix.lower() != ".mp4" or count < 2 or fps < 1:
        raise ValueError("Expected .mp4 output, at least two frames, and positive fps")
    if any(n % 2 for n in loop.image.shape[:2]):
        raise ValueError("H.264 4:2:0 requires even image dimensions")
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as f:
        pending = Path(f.name)
    try:
        # The master keeps fixed quantization. A delivery copy spends more bits
        # at the wrap to reduce the last P-frame vs first I-frame discontinuity.
        encoder = ["-qp", "2", "-x264-params", "ipratio=1.0", "-bf", "0", "-preset", "fast"]
        if web:
            encoder = ["-crf", "15", "-g", str(count), "-bf", "3"]
            if count >= 6:
                encoder += ["-x264-params", f"zones=0,1,q=2/{count - 2},{count - 1},q=2"]
        # ImageIO skips close on an exception. Release FFmpeg before unlinking on Windows.
        with closing(
            imageio.get_writer(
                str(pending),
                fps=fps,
                codec="libx264",
                quality=None,
                pixelformat="yuv420p",
                macro_block_size=1,
                output_params=encoder + ["-movflags", "+faststart"],
            )
        ) as writer:
            for index, frame in enumerate(loop.frames(count, workers=workers), 1):
                writer.append_data(frame)
                if progress is not None:
                    progress(index, count)
        video = cv2.VideoCapture(str(pending))
        try:
            if round(video.get(cv2.CAP_PROP_FRAME_COUNT)) != count or not video.read()[0]:
                raise OSError("Encoder did not produce a complete readable loop")
        finally:
            video.release()
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
