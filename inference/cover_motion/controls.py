"""Optional local brush edits shared by CLI, upload admission and cache identity."""

import json
import math
from dataclasses import asdict, dataclass

ACTIONS = ("auto", "float", "wind", "water", "flow", "body", "air", "light", "orbit", "spin")


@dataclass(frozen=True)
class Guide:
    action: str
    amount: int
    angle: int
    strokes: tuple[tuple[str, int, tuple[tuple[int, int], ...]], ...]

    def encode(self):
        return json.dumps(asdict(self), separators=(",", ":"))

    @property
    def picks(self):
        return [coords[0] for mode, _, coords in self.strokes if mode == "pick"]

    @classmethod
    def parse(cls, text):
        """A bounded list of normalized strokes, not a path or a serialized model."""
        if not isinstance(text, str) or len(text) > 6144 or not text.isascii():
            raise ValueError("Invalid brush input")
        try:
            spec = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ValueError("Invalid brush input") from exc
        if not isinstance(spec, dict) or set(spec) != {"action", "amount", "angle", "strokes"}:
            raise ValueError("Invalid brush options")
        action, amount, angle, strokes = (spec[k] for k in ("action", "amount", "angle", "strokes"))
        if (
            action not in ACTIONS
            or type(amount) is not int
            or not 25 <= amount <= 175
            or type(angle) is not int
            or not 0 <= angle < 360
            or not isinstance(strokes, list)
            or len(strokes) > 32
        ):
            raise ValueError("Invalid brush options")
        result = []
        used = 0
        picks = 0
        for stroke in strokes:
            if not isinstance(stroke, list) or len(stroke) != 3:
                raise ValueError("Invalid stroke")
            mode, radius, points = stroke
            if (
                mode not in ("move", "hold", "pick")
                or (action == "auto" and mode == "move")
                or type(radius) is not int
                or not 5 <= radius <= (500 if action == "spin" and mode == "move" else 350)
                or not isinstance(points, list)
                or not points
            ):
                raise ValueError("Invalid stroke")
            if mode == "pick":
                picks += 1
                if action in ("auto", "float", "spin") or len(points) != 1 or picks > 8:
                    raise ValueError("Invalid point selection")
                radius = 15
            used += len(points)
            if used > 384 or any(
                not isinstance(p, list)
                or len(p) != 2
                or any(type(t) is not int or not 0 <= t <= 1000 for t in p)
                for p in points
            ):
                raise ValueError("Invalid brush coordinates")
            result.append((mode, radius, tuple(tuple(p) for p in points)))
        if action != "auto" and not picks and not any(mode == "move" for mode, _, _ in result):
            raise ValueError("Draw the moving area first")
        if action in ("auto", "float", "water", "orbit"):
            angle = 0
        elif action == "spin":
            angle = 180 if angle >= 180 else 0
        return cls(action, amount, angle, tuple(result))

    def masks(self, shape):
        import cv2
        import numpy as np

        h, w = shape
        layers = {key: np.zeros(shape, np.uint8) for key in ("move", "hold")}
        scale = min(h, w) / 1000
        for mode, radius, points in self.strokes:
            target = layers["move" if mode == "pick" else mode]
            path = np.rint(np.array(points) * [(w - 1) / 1000, (h - 1) / 1000]).astype(np.int32)
            r = max(1, round(scale * radius))
            if len(path) == 1:
                cv2.circle(target, tuple(path[0]), r, 1, -1)
            else:
                cv2.polylines(target, [path], False, 1, 2 * r)
        motion = layers["move"]
        fixed = layers["hold"]
        if self.action not in ("auto", "float") and not self.picks:
            fixed |= 1 - motion
        return motion.astype(np.float32), fixed.astype(np.float32)

    @staticmethod
    def floating(s, strength, power, guard):
        import cv2
        import numpy as np

        from .cinema.guidance import build_field
        from .cinema.matting import Inpaint
        from .cinema.objects import ObjectScene
        from .cinema.student import proposal
        from .planner import isolate

        # Treat a broad stroke as a seed. Only the central part is certain
        # foreground. Search a limited distance beyond its original outline.
        seed = np.uint8((power > 0) & (guard < 0.5))
        if 0.006 < seed.mean() < 0.70:
            inside = cv2.distanceTransform(seed, cv2.DIST_L2, 5)
            outside = cv2.distanceTransform(1 - seed, cv2.DIST_L2, 5)
            radius = max(float(inside.max()), min(seed.shape) * 0.034)
            hint = np.clip(0.64 + 0.36 * (inside - outside) / radius, 0, 1)
            hint[guard > 0.35] = 0
            layer = isolate(s.image, hint, wide=True)
            if layer is not None and np.count_nonzero(layer & seed) >= 0.46 * seed.sum():
                part = proposal("selection", "float", layer, 1.0)
                scene = ObjectScene(s, strength, "hover", [part], Inpaint())
                scene.guard = np.maximum(scene.guard, guard)
                return scene
        # The brush can still move a connected patch in place if the cut fails.
        return build_field(s, "body", strength, power, np.maximum(guard, 1 - power))

    def compose(self, rgb, output, materials, text, evidence, strength, original, *, affinity=None):
        import numpy as np

        from .cinema.director import Direction
        from .cinema.guidance import build_field
        from .planner import blur

        power, fixed = self.masks(rgb.shape[:2])
        fade = blur(fixed, max(0.8, min(fixed.shape) / 100))
        guard = np.maximum(fixed, fade)
        if self.action == "spin":
            from .cinema.rotor import Turntable

            scene = Turntable(rgb, strength, power, fixed, self.angle == 180)
        elif self.action == "auto":
            scene = original()
            scene.guard = np.maximum(scene.guard, guard)
            scene.control = scene.control * (1 - guard)
        else:
            hint = Direction(rgb, output, materials, text, evidence)
            if self.picks:
                from .cinema.affinity import area, grids, locate

                if affinity is None:
                    raise ValueError("Point selection requires affinity-v1.npy")
                prob = locate(grids(evidence), affinity, self.action, self.picks)
                power = area(rgb, prob, power, hint.guard)
                guard = np.maximum(guard, hint.guard)
            theta = math.radians(self.angle)
            direction = (math.cos(theta), math.sin(theta))
            if self.action == "float":
                scene = self.floating(hint, strength, power, guard)
            else:
                scene = build_field(hint, self.action, strength, power, guard, direction)
        if self.picks:
            scene.info["picks"] = len(self.picks)
            scene.extra["selection"] = power
        scene.info["brush"] = self.action
        scene.extra["brush_hold"] = fixed
        return scene
