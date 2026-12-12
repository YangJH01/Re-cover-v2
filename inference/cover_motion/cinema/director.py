"""Arbitrate grounded subjects, regional motion predictions and verified Studio geometry."""

import cv2
import numpy as np

from ..studio.ambient import AtmosphereScene, ambient
from ..studio.core import patch, smooth
from ..studio.director import Signals, principal
from ..studio.flame import FlameScene
from ..studio.water import TideScene
from .featured import dripping_paint, enrich
from .garment import garment
from .graphics import (
    DotsScene,
    RadianceScene,
    SphereScene,
    WheelScene,
    center,
    circle_evidence,
    color_disk,
    dots,
    light_source,
)
from .pigment import GrainScene, PigmentScene, grain
from .print_light import caption_margin, hard_surface
from .rain import Shower
from .select import animal_scene, find, object_scene
from .shore import shore
from .silhouette import StreamerScene, silhouettes
from .weather import WeatherScene


class Direction(Signals):
    def __init__(self, image, prediction, materials, detected, evidence):
        super().__init__(image, prediction, materials, detected, evidence)
        self.intent = ""
        self.student = False
        if evidence.response is None:
            self.persistence = np.full(image.shape[:2], 0.18, np.float32)
            self.energy = self.persistence
            return
        if (
            evidence.response.ndim != 3
            or evidence.response.shape[0] != 4
            or not evidence.response.size
            or not np.isfinite(evidence.response).all()
            or (evidence.activity is not None and evidence.activity.shape[1:] != evidence.response.shape[1:])
        ):
            raise ValueError("Expected four finite response maps")
        motion, _light, persistence, energy = evidence.response
        self.persistence = patch(self.grid, persistence)
        self.energy = patch(self.grid, energy)
        if evidence.activity is not None:
            # Relative movement kept its advantage on held-out artwork.
            # Average probabilities before stretching the range within this image.
            prior = 1 / (1 + np.exp(-evidence.activity[0].clip(-24, 24)))
            self.motion = self.relative((motion + prior) * 0.5)


def artwork(s, regions, strength):
    image = s.image
    if s.intent == "spin" and s.score("circle") > 0.52:
        for item in find(regions, "spoke dial wheel"):
            if 0.04 < item.mask.mean() < 0.49:
                return RadianceScene(s, strength, "orbit-light", regions, origin=center(item.mask))
    if s.score("meteor", "space") > 0.45:
        anchors = find(regions, "burst plume explosion lattice sphere trail")
        points = find(regions, "shooting craft meteor comet rocket")
        if anchors and points:
            x, y = center(anchors[0].mask)
            a, b = center(points[0].mask)
            if np.hypot(a - x, b - y) > 0.18 * min(s.grid):
                return RadianceScene(s, strength, "streak", regions, origin=(x, y), travel=(a, b))
    # Look for a size-consistent family of marks before moving any one of them.
    if s.detected.mean() < 0.18 and s.score("type") < 0.68:
        grid = dots(image)
        if grid is not None:
            return DotsScene(s, strength, grid)
    # Require both radial support and little or no overlap with printed text.
    if s.score("type") < 0.7 and (
        s.score("circle", "sphere", "space", "abstract") > 0.12
        or find(regions, "disc circle wheel globe orb")
    ):
        for circle in circle_evidence(image):
            score, x, y, r, count = circle
            if score < 0.90:
                continue
            radius = min(r, 0.45 * min(image.shape[:2]))
            i, j = np.ogrid[: image.shape[0], : image.shape[1]]
            area = (i - y) ** 2 + (j - x) ** 2 < radius**2
            if not area.any() or s.guard[area].mean() > 0.09:
                continue
            faces = find(regions, "portrait eye face hand")
            if any(np.mean(subject.mask[area]) > 0.05 for subject in faces):
                continue
            if count >= 4 or (r < 0.22 * min(s.grid) and not find(regions, "planet globe")):
                return WheelScene(s, strength, circle, regions)
        if s.score("circle", "sphere") > 0.5 and s.score("abstract") > 0.31:
            disk = color_disk(image)
            if disk is not None:
                _, cx, cy, r, _ = disk
                y, x = np.ogrid[: image.shape[0], : image.shape[1]]
                if s.guard[(x - cx) ** 2 + (y - cy) ** 2 < r * r].mean() < 0.045:
                    return WheelScene(s, strength, disk, regions)
    thumb = image[::4, ::4].astype(np.float32)
    flat = (abs(thumb - np.median(thumb, (0, 1))).max(2) < 36).mean()
    if (flat > 0.58 and (s.detected.mean() > 0.12 or s.score("type") > 0.6)) or (
        find(regions, "geometric polygon diagram") and s.score("line") > 0.40
    ):
        return RadianceScene(s, strength, "ink-light", regions)
    if s.score("glow") > 0.35 and (s.peak("building") > 0.3 or find(regions, "streetlight sign lamp neon")):
        return RadianceScene(s, strength, "street-lights", regions)
    if (
        find(regions, "ring orbit triangle arc prism nebula diamond")
        and s.score("space", "glow", "prism") > 0.27
    ):
        return RadianceScene(s, strength, "orbit-light", regions)
    if find(regions, "burst core beam ray energy streak") and s.score("glow", "light", "space", "sun") > 0.19:
        return RadianceScene(s, strength, "radiating", regions)
    if (
        find(
            regions,
            "bloom swirl aura spiral vortex smoke plume gradient liquid pigment texture",
        )
        and s.score("abstract", "fluid", "petals") > 0.08
        and s.guard.mean() < 0.18
    ):
        return PigmentScene(s, strength, regions, "color-bloom")
    return None


def protect_burner(scene):
    """Only heat emission can move over rows of repeated hardware."""
    u = scene.unit
    h, w = scene.image.shape[:2]
    if scene.candle or scene.matte.mean() < 0.034:
        return
    gray = cv2.cvtColor(scene.image, cv2.COLOR_RGB2GRAY)
    dots = cv2.HoughCircles(
        cv2.medianBlur(gray, 3),
        cv2.HOUGH_GRADIENT,
        1,
        max(4, 15 * u),
        param1=100,
        param2=23,
        minRadius=max(2, round(6 * u)),
        maxRadius=max(5, round(17 * u)),
    )
    if dots is None or len(dots[0]) < 9:
        return
    x, y, r = dots[0].T
    inside = scene.control[y.astype(int).clip(0, h - 1), x.astype(int).clip(0, w - 1)] > 0.15
    rows = []
    for j in np.flatnonzero(inside):
        near = (abs(y - y[j]) < 0.5 * r[j]) & inside
        if np.count_nonzero(near) >= 4 and np.ptp(x[near]) > 7 * r[j]:
            rows.append(j)
    if len(rows) < 7 or np.ptp(y[rows]) < 2 * np.median(r[rows]):
        return
    # The outlines are stationary. Brightness changes and moving embers remain.
    spread = np.zeros_like(scene.matte)
    x0, y0 = np.minimum.reduce(dots[0][rows, :2] - r[rows, None], axis=0)
    x1, y1 = np.maximum.reduce(dots[0][rows, :2] + r[rows, None], axis=0)
    cv2.rectangle(spread, (round(x0), round(y0)), (round(x1), round(y1)), 1, -1)
    distance = cv2.distanceTransform(1 - spread, cv2.DIST_L2, 5)
    fixed = 1 - smooth(distance, 0, 30 * u)
    scene.extra["under_glow"] = fixed
    for roi, power, *_ in scene.plumes:
        power *= 1 - fixed[roi]


def direct(s, regions, strength, fill):
    scene = principal(s, strength)
    if scene is None:
        scene = ambient(s, strength)
    animal = animal_scene(s, regions, strength)
    if animal is not None:
        return animal
    if scene.name in (
        "viscous-fabric",
        "meteor",
        "buoyancy",
        "printed-ribbon",
        "wind-hair",
    ):
        return enrich(scene, s, regions, fill)
    if scene.name == "rising-fire" and s.intent != "flame":
        # A red print or bright window is not sufficient evidence for sparks.
        if s.score("fluid", "waves") > 0.50 and s.peak("water") > 0.41 and not find(regions, "fire flame"):
            return GrainScene(s, strength, regions)
        if (
            max(s.peak("building"), s.peak("window")) > 0.36
            and s.peak("flame") < 0.24
            and not find(regions, "candle wick fire")
        ):
            return RadianceScene(s, strength, "street-lights", regions)
    if (s.intent == "flame" and find(regions, "candle wick")) or (
        s.student and any(r.label == "vertical flame" for r in regions)
    ):
        sources = []
        for part in find(regions, "flame fire"):
            mask = part.mask
            box = cv2.boundingRect(mask)
            if not (part.quality > 0.65 and 0.0003 < mask.mean() < 0.08 and box[3] > box[2]):
                continue
            if s.guard[mask > 0].mean() > 0.15 or any(np.any(mask & other) for other, _ in sources):
                continue
            sources.append((mask, box))
        if sources:
            return FlameScene(s, strength, sources, candle=True)
    if (
        scene.name == "tide"
        and isinstance(scene, TideScene)
        and (s.intent == "water" or s.student and s.peak("water") > 0.55)
    ):
        for boat in find(regions, "ship boat sailboat kayak canoe"):
            if boat.quality < 0.68 or not 0.002 < boat.mask.mean() < 0.20:
                continue
            x, y, w, h = cv2.boundingRect(boat.mask)
            if min(x, y, scene.w - x - w, scene.h - y - h) > 16 * s.unit:
                scene.carry(boat.mask)
                return scene
    lamp = light_source(s, regions, strength)
    if lamp is not None:
        return lamp
    if scene.name in (
        "floating-lights",
        "forest-light",
        "light-sweep",
        "atmosphere",
        "paper-motion",
        "texture-glide",
    ):
        if s.intent == "flow" and s.score("line") > 0.52 and not find(regions, "face hand person"):
            return GrainScene(s, strength, regions)
        if (
            s.score("light") > 0.64
            and s.peak("light") > 0.39
            and find(regions, "light lamp")
            and s.peak("window") > 0.24
        ):
            return RadianceScene(s, strength, "street-lights", regions)
        if s.score("circle") > 0.60 and s.score("type") > 0.55:
            for score, cx, cy, r, count in circle_evidence(s.image):
                if score < 1.18 or count < 4 or not 0.19 * min(s.grid) < r < 0.44 * min(s.grid):
                    continue
                yy, xx = np.ogrid[: s.image.shape[0], : s.image.shape[1]]
                disk = np.hypot(yy - cy, xx - cx)
                scene = RadianceScene(s, strength, "orbit-light", regions, origin=(cx, cy))
                scene.guard = np.maximum(scene.guard, smooth(disk, 0.81 * r, 0.995 * r))
                scene.control *= 1 - scene.guard
                return scene
    surface = hard_surface(s, regions, strength, scene)
    if surface is not None:
        return surface
    if scene.name == "solar-bands" and s.score("circle") > 0.42:
        rings = [circle for circle in circle_evidence(s.image) if circle[-1] >= 5 and circle[0] >= 1.21]
        if rings:
            return WheelScene(s, strength, rings[0], regions)
    if (
        s.student
        and s.score("rain") > 0.73
        and s.peak("water") > 0.33
        and find(regions, "sky cloud")
        and find(regions, "water")
    ):
        return Shower(s, strength)
    if scene.name == "rising-smoke" and not find(regions, "raindrop rain"):
        return scene
    if scene.name == "feather" and not find(regions, "smoke vapor mist"):
        return scene
    if scene.name in ("light-sweep", "atmosphere", "grounded", "suspended"):
        group = silhouettes(s, regions, strength)
        if group is not None:
            return group
    if scene.name == "atmosphere" and s.score("flag", "fabric") > 0.17:
        flags = [
            r
            for r in find(regions, "sail pennant flag streamer")
            if r.quality > 0.78 and 0.0004 < r.mask.mean() < 0.045 and r.action == "flutter"
        ]
        if flags and (len(flags) > 1 or s.guard[flags[0].mask > 0].mean() < 0.08):
            return StreamerScene(s, strength, flags)
    if scene.name == "window-light" and s.intent == "air" and s.peak("sky") > 0.50:
        return WeatherScene(s, strength, regions, "moving-mist", preserve_lines=True)
    if scene.name == "floating-lights" and (
        find(regions, "ground floor")
        and s.score("stars", "glow") < 0.25
        or s.peak("figure") > 0.35
        and s.score("line", "building") > 0.45
    ):
        return AtmosphereScene(s, strength, fixed_lines=True)
    drape = garment(s, regions, strength, fill)
    if drape is not None:
        return drape
    if s.score("moon", "sphere", "planet") > 0.25:
        for orb in find(regions, "moon sphere planet globe"):
            _, _, w, h = cv2.boundingRect(orb.mask)
            if 0.12 < orb.mask.mean() < 0.81 and 0.87 < w / h < 1.16 and s.guard[orb.mask > 0].mean() > 0.07:
                return SphereScene(s, strength, orb)
    if scene.name in (
        "molten",
        "cascade",
        "solar-bands",
        "eclipse",
        "spectrum",
        "signal-line",
        "vortex",
        "pulse",
        "medallions",
        "ink-flame",
        "snowfall",
        "wind-fabric",
        "graphic-waves",
        "rising-fire",
        "afloat",
        "window-light",
    ):
        return scene
    pigment = dripping_paint(s, regions, strength, fill)
    if pigment is not None:
        return pigment
    # A tiny leaf in an image full of foliage is not a stand-alone prop.
    if (
        s.intent == "foliage"
        and s.peak("foliage") > 0.33
        and s.score("type") > 0.38
        and find(regions, "plant leaf")
    ):
        return WeatherScene(s, strength, regions, "canopy")
    if scene.name == "paper-motion" and find(regions, "tree leaf foliage") and s.peak("sky") > 0.25:
        return WeatherScene(s, strength, regions, "canopy", preserve_lines=True)
    alternative = object_scene(s, regions, strength, fill)
    if alternative is not None:
        return alternative
    if find(regions, "raindrops rain raindrop") and s.score("rain") > 0.26 and s.peak("water") > 0.3:
        return Shower(s, strength)
    if (
        find(regions, "feather smoke plume vapor")
        and s.peak("building") < 0.35
        and (s.score("smoke") > 0.32 or find(regions, "plume"))
    ):
        return PigmentScene(s, strength, regions, "rolling-plume")
    if s.intent == "flow" and find(regions, "swirl vortex spiral") and s.score("fluid", "abstract") > 0.33:
        return PigmentScene(s, strength, regions, "color-bloom")
    flowing = grain(s, regions, strength)
    if flowing is not None:
        return flowing
    shoreline = shore(s, regions, strength)
    if shoreline is not None:
        return shoreline
    clouds = find(regions, "cloud sky mist haze fog smoke")
    trees = find(regions, "tree foliage leaf leaves palm forest grass plant")
    if (
        s.peak("building") > 0.36
        and s.peak("sky") > 0.38
        and (clouds or s.score("sky") > 0.24)
        and scene.name != "rising-smoke"
    ):
        return WeatherScene(s, strength, regions, "moving-mist")
    if (s.peak("foliage") > 0.39 and trees and (s.score("circle", "line") < 0.3 or find(trees, "frond"))) or (
        clouds and s.peak("cloud") > 0.5 and s.peak("sky") > 0.46 and s.peak("water") < 0.49
    ):
        return WeatherScene(s, strength, regions, "canopy")
    if scene.name in (
        "light-sweep",
        "paper-motion",
        "floating-lights",
        "spectral-type",
        "atmosphere",
        "texture-glide",
        "cloud-drift",
        "rolling-ink",
        "suspended",
        "sky-disc",
        "grounded",
        "ink-sweep",
    ):
        design = artwork(s, regions, strength)
        if design is not None:
            return design
    # Rigid type is a last fallback. It must never discard a supported
    # moving layer elsewhere on the cover.
    if scene.name == "light-sweep" and scene.flow is not None and s.score("type") > 0.55:
        return AtmosphereScene(s, strength, fixed_lines=True)
    return scene


def compose(
    image,
    prediction,
    materials,
    text,
    strength,
    evidence,
    regions,
    fill,
    *,
    advice=None,
):
    if not materials:
        raise ValueError("Cinema requires material maps")
    s = Direction(image, prediction, materials, text, evidence)
    s.student = bool(advice and advice.get("source") == "student" and evidence.actors)
    s.intent = advice["motion"] if advice else ""
    scene = direct(s, regions, strength, fill)
    if isinstance(scene, FlameScene):
        protect_burner(scene)
    if advice:
        scene.info["advice"] = advice
    if scene.name in (
        "snowfall",
        "floating-lights",
        "light-sweep",
        "canopy",
        "moving-mist",
    ):
        scene.guard = np.maximum(scene.guard, caption_margin(s))
    if scene.name == "light-sweep":
        scene.guard = np.maximum(scene.guard, np.clip((image.min(2).astype(np.float32) - 195) / 49, 0, 1))
    if scene.name == "orbit-light":
        for item in find(regions, "circle disc orb sphere"):
            if item.action == "protect" and item.mask.mean() < 0.65:
                scene.guard = np.maximum(scene.guard, item.mask)
    if evidence.response is not None:
        scene.extra.update(persistence=s.persistence, relative_motion=s.energy)
    scene.info.update(
        regions=[
            {
                "label": r.label,
                "box": list(r.target.box),
                "intent": r.action,
                "quality": round(float(r.quality), 4),
                "area": round(float(r.mask.mean()), 4),
            }
            for r in regions
        ],
    )
    if regions:
        scene.extra["regions"] = np.maximum.reduce([r.mask for r in regions])
        scene.extra["region_masks"] = np.stack([r.mask for r in regions])
    return s.describe(scene)
