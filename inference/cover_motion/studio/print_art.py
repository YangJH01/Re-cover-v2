"""Animate pigment and continuous traces on printed artwork without moving complete OCR boxes."""

from math import sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, smooth


def horizontal_trace(im):
    """Find a bright waveform crossing a dark field, including ambiguous central glyphs."""
    h, w = im.shape[:2]
    v = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    if (v < 55).mean() < 0.66:
        return
    lines = v > 138
    count = lines.sum(1)
    y = np.flatnonzero(count > 0.026 * w)
    if y.size < 0.072 * h or np.ptp(y) > 0.52 * h:
        return
    selected = lines[y[0] : y[-1] + 1]
    if np.any(selected, axis=0).mean() < 0.84:
        return
    contours = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not any(cv2.boundingRect(c)[2] > 0.49 * w for c in contours):
        return
    return (y[0].item() + y[-1].item()) * 0.5


class TraceScene(Scene):
    """A continuous pulse through the existing line. The time parameter is not audio input."""

    def __init__(self, s, strength, center):
        super().__init__(s.image, strength, "signal-line", np.zeros_like(s.guard))
        x = self.x / self.w
        height = self.y - center
        self.centre = center
        self.position = height
        self.control = 1 - smooth(np.abs(height) / self.h, 0.22, 0.41)
        self.phase = tau * x
        self.gain = 0.7 + 0.36 * blur(s.motion, max(0.5, 9 * self.unit))
        self.inertia = 0.75 + 0.25 * s.color
        self.info = {"baseline": round(center, 2)}

    def draw(self, p, angle):
        power = self.strength
        beat = (
            0.23 * np.cos(self.phase - 2 * angle)
            + 0.15 * np.sin(3 * self.phase - 3 * angle)
            + 0.075 * sin(5 * angle + 0.37)
        )
        swell = np.exp(5.33 * (np.cos(self.phase - angle) - 1))
        amp = np.exp((beat + 0.19 * swell) * self.gain * power * self.control)
        shift = (0.0045 * self.w) * power * np.sin(self.phase * 1.8 - angle) * self.control
        x = self.x + shift
        y = self.centre + self.position / amp
        rgb = cv2.remap(self.image, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101).astype(
            np.float32
        )
        halo = blur(rgb, max(0.6, self.unit * 5))
        return rgb + halo * (power * 0.57 * self.inertia * self.control * swell)[..., None]


def row_pigment(image):
    """Recover long runs of similar print colors even when a word box covers the background."""
    h, w = image.shape[:2]
    r, g, b = (image.astype(np.int32) // 24).transpose(2, 0, 1)
    code = (r * 11 + g) * 11 + b
    active = image.max(2) > 88
    ids = np.arange(h)[:, None] * 1331 + code
    hist = np.bincount(ids[active], minlength=h * 1331).reshape(h, 1331).astype(np.float32)
    hist = cv2.blur(hist, (3, max(3, round(h * 0.019))))
    dominant = hist.argmax(1)
    strength = smooth(hist.max(1) / w, 0.012, 0.064)
    colors = np.stack((dominant // 121, (dominant // 11) % 11, dominant % 11), 1).astype(np.float32) * 24 + 12
    gap = np.linalg.norm(image - colors[:, None], axis=2)
    ink = (1 - smooth(gap, 20, 63)) * strength[:, None]
    if ink.mean() > 0.56:
        # On a predominantly flat colored background the mode describes
        # the substrate. Falling back to pale glyphs prevents horizontal bars.
        return smooth(image.min(2).astype(np.float32), 188, 237)
    return ink


class PrintScene(Scene):
    def __init__(self, s, strength):
        f = s.image.astype(np.float32)
        brightness = f.mean(2)
        self.paper = bool((brightness > 206).mean() > 0.6)
        # Typography is the subject on a printed page. Keep the stroke coordinates fixed.
        super().__init__(
            s.image, strength, "ink-sweep" if self.paper else "spectral-type", np.zeros_like(s.guard)
        )
        x, y = self.x / self.w, self.y / self.h
        self.f = f
        self.handwriting = False
        if self.paper:
            substrate = np.percentile(f[::4, ::4], 94, axis=(0, 1)).astype(np.float32)
            self.under = substrate
            hue = np.ptp(f, 2)
            accented = hue > max(38, float(np.percentile(hue, 99)))
            self.accent = (
                np.median(f[accented], axis=0).astype(np.float32)
                if accented.any()
                else np.array([52.0, 98.0, 139.0], np.float32)
            )
            self.control = smooth(substrate.mean().item() - brightness, 6.0, 90.0)
            self.original_ink = smooth(hue, 15.0, 73.0)
            colored = smooth(hue, 32, 97) * s.guard
            if colored.mean() > 0.009 and colored.sum() > 0.38 * (self.control * s.guard).sum():
                self.handwriting = True
                self.control = colored
                self.phase = tau * (0.37 * x + 0.89 * y)
                self.energy = 0.62 + 0.38 * s.color
                self.extra["lettering"] = colored
                self.info = {"ink": "color"}
                return
            rows = self.control.mean(1)
            spectrum = np.abs(np.fft.rfft(rows - rows.mean()))
            hi = min(self.h // 6, 75)
            freq = int(spectrum[5:hi].argmax()) + 5 if hi > 5 else 6
            line = (np.floor(y * freq + 0.12) + 0.5) / freq
            self.phase = tau * (line * 1.14 + x * 0.13)
            self.energy = 0.68 + 0.32 * s.color
            self.info = {"lines": freq}
        else:
            ink = row_pigment(self.image)
            self.extra["lettering"] = ink
            source = f * (1 - ink[..., None])
            self.substrate = blur(source, max(0.9, self.unit * 7))
            weight = brightness * (1 - ink) * (0.45 + 0.55 * s.color)
            cx = float((x * weight).sum() / max(1, float(weight.sum())))
            cy = float((y * weight).sum() / max(1, float(weight.sum())))
            radius = np.hypot(x - cx, y - cy)
            # Wide variations on a smooth gradient, faster ripples on a busy print.
            spread = float(np.mean(f[::4, ::4].std(axis=(0, 1))))
            scale = smooth(spread, 25, 68)
            self.phase = tau * (radius * (0.73 + 2.01 * scale) + 0.28 * x - 0.096 * y)
            self.control = (0.27 + 0.73 * s.color) * (1 - 0.84 * ink)
            self.control *= 0.46 + 0.54 * scale
            self.spectrum = tau * (y + 0.86 * x)
            # RGB rotation around the neutral gray axis, leaving paper and gray ink neutral.
            self.base = brightness[:, :, None]
            self.parallel = f - self.base
            self.cross = np.stack(
                (f[:, :, 2] - f[:, :, 1], f[:, :, 0] - f[:, :, 2], f[:, :, 1] - f[:, :, 0]), 2
            ) / np.sqrt(np.float32(3))
            self.info = {"printed_fraction": round(float(ink.mean()), 3)}

    def draw(self, p, angle):
        strength = self.strength
        if self.handwriting:
            wave = np.cos(self.phase - angle)
            light = np.exp(5.2 * (wave - 1))
            gain = self.energy * self.control * strength
            ink = self.f * (1 - (gain * (0.16 + 0.37 * np.sin(self.phase - angle)))[..., None])
            return ink + (self.under - ink) * (0.56 * gain * light)[..., None]
        if self.paper:
            pos = self.phase - angle
            reveal = np.exp(5.3 * (np.cos(pos + 0.43) - 1))
            accent = np.exp(15.2 * (np.cos(pos) - 1))
            gain = self.energy * self.control * (1 - self.original_ink)
            result = self.f + (self.under - self.f) * (0.55 * strength * reveal * gain)[..., None]
            result += (self.accent - result) * (0.91 * strength * accent * gain).clip(0, 1)[..., None]
            return result
        wave = np.cos(self.phase - 2 * angle)
        shine = np.exp(2.8 * (wave - 1))
        tint = strength * (0.38 * np.sin(self.spectrum - angle) + 0.22 * wave) * self.control
        rgb = self.base + np.cos(tint)[..., None] * self.parallel + np.sin(tint)[..., None] * self.cross
        rgb *= 1 + (strength * (0.19 * wave - 0.04) * self.control)[..., None]
        rgb += self.substrate * (0.69 * strength * self.control * shine)[..., None]
        return rgb
