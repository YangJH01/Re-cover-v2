"""CPU inference for the exported cover model. No PyTorch imports."""

import numpy as np

from .inputs import MATERIALS, MEAN, REVISION, STD, grid_size, resize_grid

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
        self.run_options = ort.RunOptions()
        self.run_options.only_execute_path_to_fetches = True

    def predict(self, image):
        data = inputs(image, self.budget)
        if self.with_materials and self.budget == 1296:
            controls, scores = self.session.run(["controls", "materials"], data, self.run_options)
        else:
            (controls,) = self.session.run(["controls"], data, self.run_options)
            if not self.with_materials:
                return controls[0], {}
            (scores,) = self.session.run(["materials"], inputs(image, 1296), self.run_options)
        return controls[0], dict(zip(MATERIALS, scores[0], strict=True))
