"""Optional signals used when composing a scene. V1 exports omit these."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .inputs import CONCEPTS


@dataclass
class Evidence:
    activity: np.ndarray | None = None
    surfaces: dict[str, np.ndarray] = field(default_factory=dict)
    concepts: dict[str, float] = field(default_factory=dict)
    source: str = "base"
    depth: np.ndarray | None = None
    response: np.ndarray | None = None
    choices: np.ndarray | None = None
    actors: dict[str, np.ndarray] = field(default_factory=dict)
    details: dict[str, np.ndarray] = field(default_factory=dict)
    intent: dict[str, float] = field(default_factory=dict)
    points: np.ndarray | None = None

    def set_points(self, logits):
        from .cinema.roles import POINTS

        if (
            logits.ndim != 3
            or logits.shape[0] != len(POINTS)
            or not logits.size
            or not np.isfinite(logits).all()
            or (self.actors and logits.shape[1:] != next(iter(self.actors.values())).shape)
        ):
            raise ValueError("Expected matching finite point logits")
        scores = np.exp(logits - logits.max(axis=0))
        self.points = scores / scores.sum(axis=0)

    def set_depth(self, raw):
        """Relative inverse depth, with image-dependent extremes trimmed. Nearer is brighter."""
        if raw.ndim != 2 or not raw.size or not np.isfinite(raw).all():
            raise ValueError("Invalid relative depth")
        lo, hi = np.percentile(raw, [1.5, 98.5]).tolist()
        self.depth = np.clip((raw.astype(np.float32) - lo) / max(0.001, hi - lo), 0, 1)

    def set_context(self, scores, source):
        if scores.shape != (len(CONCEPTS),) or not np.isfinite(scores).all():
            raise ValueError("Invalid global scene scores")
        self.concepts = dict(zip(CONCEPTS, map(float, scores), strict=True))
        self.source = source


class ContextPredictor:
    """Run an optional quantized visual classifier once per cover."""

    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("format") != "cover-concepts-v1" or meta.get("concepts") != ",".join(CONCEPTS):
            raise ValueError("Expected a matching concept bank")

    def __call__(self, image):
        pixels = np.asarray(
            image.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR),
            np.float32,
        )
        data = np.ascontiguousarray((pixels / 127.5 - 1).transpose(2, 0, 1)[None])
        return self.session.run(["subjects"], {"pixels": data})[0][0]
