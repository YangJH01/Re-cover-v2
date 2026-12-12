"""Choose motions from learned scene evidence and verify that the required geometry exists."""

import cv2
import numpy as np

from ..evidence import Evidence
from ..planner import SUPPORT_FLOOR, blur, isolate, peak, refine_cutout
from .buoyancy import BuoyancyScene, underwater_candidate
from .core import patch, smooth, soft_guard
from .fabric import FabricScene, banner
from .hair import HairScene
from .ink import InkScene, prepare_ink
from .meteor import MeteorScene, find_meteor
from .planes import foreground, relief
from .ribbon import RibbonScene, ribbon_mask


class Signals:
    """Fuse the original motion prior, two temporal estimates and optional visual context."""

    def __init__(self, image, prediction, materials, detected, evidence):
        self.image = image
        h, w = image.shape[:2]
        self.grid = (w, h)
        self.unit = min(w, h) / 640
        self.detected = detected
        self.guard = soft_guard(detected, self.unit)
        self.prediction = prediction
        self.context = evidence.concepts
        self.source = evidence.source
        self.axes = None
        self.depth = patch(self.grid, evidence.depth) if evidence.depth is not None else None
        self.maps = dict(evidence.surfaces)
        for name, a in materials.items():
            b = self.maps.get(name)
            self.maps[name] = a if b is None else 0.46 * a + 0.54 * b
        if evidence.activity is None:
            base = prediction[4:].max(0)
            motion = base
            color = materials.get("light", base)
        else:
            motion, color = evidence.activity[:2]
            if len(evidence.activity) == 4:
                self.axes = evidence.activity[2:]
        self.motion = self.relative(motion)
        self.color = self.relative(color)

    def relative(self, logits):
        smoothed = blur(logits, 0.65)
        lo, hi = np.percentile(smoothed, [9, 94]).tolist()
        return patch(self.grid, smooth(smoothed, lo, max(hi, lo + 0.15)))

    def score(self, *names):
        """A ranking margin within this cover. It is not a calibrated probability."""
        if not self.context:
            return 0.0
        s = max(self.context.get(name, -40) for name in names)
        margin = s - max(self.context.values())
        return smooth(margin, -4.0, -0.15) * smooth(s, -11.0, -7.0)

    def field(self, name):
        return patch(self.grid, self.maps[name]) if name in self.maps else np.zeros_like(self.guard)

    def peak(self, name):
        return peak(self.maps[name]) if name in self.maps else 0.0

    def describe(self, scene):
        if self.axes is not None:
            a, b = [patch(self.grid, blur(z, 0.85)) for z in self.axes]
            norm = np.hypot(a, b)
            gain = smooth(norm, 0.28, 0.76)
            scale = gain / np.maximum(0.01, norm)
            scene.steering = (a * scale, b * scale, gain)
            scene.info["axis_confident_fraction"] = round(float(np.mean(gain > 0.5)), 4)
        scene.info.update(
            context=self.source, cues=sorted(self.context, key=self.context.get, reverse=True)[:5]
        )
        scene.extra.update(motion_rank=self.motion, color_rank=self.color)
        if self.depth is not None:
            scene.extra["depth"] = self.depth
        return scene


def principal(signals, strength):
    s = signals
    image = s.image
    m = s.maps
    # A weak global classifier should not veto strong, verifiable source geometry.
    compact = s.source != "vision"
    if s.peak("sky") > 0.38 and (s.score("meteor") > 0.12 or compact):
        trail = find_meteor(image)
        if trail is not None:
            scene = MeteorScene(image, strength, s.guard, trail)
            scene.track *= 0.78 + 0.42 * s.color
            return scene
    if (s.score("submerged") > 0.15 or compact) and underwater_candidate(image, m):
        near = relief(s)[0] if s.depth is not None else None
        scene = BuoyancyScene(image, strength, m, s.guard, near)
        scene.strengths *= 0.78 + 0.39 * patch(scene.strengths.shape[::-1], s.motion)
        return scene
    if s.score("banner", "type") > 0.10 or compact:
        seg = ribbon_mask(image, s.detected, m["fabric"])
        if seg is not None:
            scene = RibbonScene(image, strength, s.detected, seg, s.motion)
            return scene
    if s.peak("fabric") > 0.11 and (
        s.score("flag", "drop", "fabric") > 0.20 or (compact and s.peak("hair") < 0.40)
    ):
        # Judge the relative support for the object independently of how
        # strongly a generic fabric warp would move it. Reject shapes without
        # several long, continuous, pigmented strands.
        prior = blur(m["fabric"] + 0.65 * m["flag"] - 0.5 * m["apparel"] - 0.3 * m["type"], 1).clip(0, 1)
        # Graph cut on dense hatch patterns is costly. Recover the thin
        # cross-sections from full-resolution pigment after a coarse cut.
        scale = min(1.0, 192 / max(s.grid))
        small = (
            image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )
        segment = isolate(small, prior, wide=True)
        if segment is not None:
            segment = cv2.resize(segment, s.grid, interpolation=cv2.INTER_NEAREST_EXACT)
            confidence = patch(s.grid, smooth(prior / max(peak(prior), 0.01), SUPPORT_FLOOR, 0.9))
            segment = refine_cutout(image, segment, confidence)
        shape = prepare_ink(image, segment)
        if shape is not None:
            scene = InkScene(image, strength, s.guard, shape)
            scene.envelope *= 0.85 + 0.38 * s.motion[scene.bounds]
            return scene
    if s.score("flag") > 0.44 and s.peak("flag") > 0.11:
        cloth = banner(s)
        if cloth is not None:
            return FabricScene(s, strength, cloth)
    if s.peak("hair") > 0.43 and (s.peak("figure") > 0.30 or s.peak("face") > 0.38):
        portrait = s.score("hair", "face", "illustration", "apparel", "figure")
        # A broad wash of paint can resemble hair to the distilled probe.
        # Check for fine structure when both clothing and scene evidence are weak.
        if compact and s.peak("apparel") < 0.3 and s.score("hair") < 0.4:
            region = s.field("hair") > 0.58 * s.peak("hair")
            luminance = image.mean(2, dtype=np.float32)
            contrast = np.abs(luminance - blur(luminance, max(0.8, 4 * s.unit)))
            if not region.any() or np.percentile(contrast[region], 90) < 16:
                return None
        if not s.context or (portrait > 0.25 and s.score("abstract", "waves", "line", "feather") < 0.5):
            scene = HairScene(image, strength, m, s.detected, s.depth)
            scene.strands *= 0.88 + 0.34 * s.motion
            scene.bloom *= (0.76 + 0.48 * s.color)[..., None]
            return scene
    return foreground(s, strength)


def build_scene(image, prediction, materials, detected, strength=1.0, evidence=None):
    if not materials:
        raise ValueError("Studio requires material maps")
    if not 0 <= strength <= 2:
        raise ValueError("strength must be in [0, 2]")
    s = Signals(image, prediction, materials, detected, evidence or Evidence())
    scene = principal(s, strength)
    if scene is None:
        from .ambient import ambient

        scene = ambient(s, strength)
    return s.describe(scene)
