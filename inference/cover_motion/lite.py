"""CPU inference for the exported cover model. No PyTorch imports."""

import numpy as np

from .evidence import Evidence
from .inputs import (
    CONCEPTS,
    DEPTH_FORMAT,
    MATERIALS,
    MEAN,
    RESPONSE_CHANNELS,
    REVISION,
    STD,
    SURFACES,
    grid_size,
    resize_grid,
)

FORMAT = "cover-motion-onnx-v1"


def inputs(image, budget):
    rgb = np.asarray(resize_grid(image, grid_size(image.size, budget)), np.float32) / 255
    pixels = (rgb - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return {"pixels": np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])}


class LitePredictor:
    def __init__(self, path, motion_only=False):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if (
            meta.get("format") != FORMAT
            or meta.get("encoder_revision") != REVISION
            or meta.get("budget") not in ("576", "1296")
            or meta.get("materials") not in ("", ",".join(MATERIALS))
        ):
            raise ValueError("Expected an exported cover-motion ONNX model")
        self.budget = int(meta["budget"])
        self.with_materials = bool(meta["materials"]) and not motion_only
        if (
            meta.get("surfaces", "") not in ("", ",".join(SURFACES))
            or meta.get("concepts", "") not in ("", ",".join(CONCEPTS))
            or meta.get("activity", "") not in ("", "flow,color,cos2,sin2")
            or meta.get("depth", "") not in ("", DEPTH_FORMAT)
            or meta.get("response", "") not in ("", RESPONSE_CHANNELS)
            or (meta.get("response") and not meta.get("activity"))
            or bool(meta.get("surfaces")) != bool(meta.get("concepts"))
        ):
            raise ValueError("Unexpected studio channels")
        self.with_surfaces = bool(meta.get("surfaces")) and self.with_materials
        self.with_activity = bool(meta.get("activity")) and not motion_only
        self.with_depth = bool(meta.get("depth")) and self.with_materials
        self.with_response = bool(meta.get("response")) and self.with_activity
        self.run_options = ort.RunOptions()
        self.run_options.only_execute_path_to_fetches = True

    def predict(self, image):
        output, materials, _ = self.analyze(image, studio=False)
        return output, materials

    def analyze(self, image, studio=True, *, compact=False):
        detail = 576 if compact and studio and self.with_surfaces else 1296
        queries = {self.budget: ["controls"]}
        if self.with_materials:
            queries.setdefault(detail, []).append("materials")
        if studio and self.with_activity:
            queries.setdefault(576, []).append("activity")
        if studio and self.with_response:
            queries[576].append("response")
        if studio and self.with_surfaces:
            queries[detail].extend(["surfaces", "concepts"])
        if studio and self.with_depth:
            queries[detail].append("depth")
        result = {}
        for budget, names in queries.items():
            values = self.session.run(names, inputs(image, budget), self.run_options)
            result.update((k, v[0]) for k, v in zip(names, values, strict=True))
        evidence = Evidence(activity=result.get("activity"), response=result.get("response"))
        if "depth" in result:
            evidence.set_depth(result["depth"][0])
        if "surfaces" in result:
            evidence.surfaces = dict(zip(SURFACES, result["surfaces"], strict=True))
            evidence.set_context(result["concepts"], "student")
        materials = dict(zip(MATERIALS, result["materials"], strict=True)) if self.with_materials else {}
        return result["controls"], materials, evidence
