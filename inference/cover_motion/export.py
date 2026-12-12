"""Package a locally trained model for CPU inference with ONNX Runtime."""

import argparse
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch.nn import functional as F

from .encoder import PatchEncoder
from .head import load_head
from .inputs import MATERIALS, PATCH, REVISION
from .lite import FORMAT, LitePredictor
from .material import load_material


class Graph(torch.nn.Module):
    """Evaluate one patch grid. The runtime requests the relevant output at each resolution."""

    def __init__(self, source):
        super().__init__()
        self.encoder = PatchEncoder(source / "encoder", "cpu").model
        self.encoder.set_attn_implementation("eager")
        self.head, self.budget = load_head(source / "head.safetensors", "cpu")
        path = source / "material.safetensors"
        self.material = load_material(path, "cpu") if path.is_file() else None

    def forward(self, pixels):
        multi = self.head.channels == 768
        output = self.encoder(pixels, output_hidden_states=multi)
        height, width = pixels.shape[-2:]
        h, w = height // PATCH, width // PATCH
        last = F.normalize(output.last_hidden_state[:, 1:], dim=2)
        features = last
        if multi:
            middle = F.normalize(output.hidden_states[8][:, 1:], dim=2)
            features = torch.cat((last, middle), dim=2)
        controls = self.head(features.transpose(1, 2).reshape(1, self.head.channels, h, w))
        if self.material is None:
            return controls
        scores = self.material(last).sigmoid().transpose(1, 2)
        return controls, scores.reshape(1, len(MATERIALS), h, w)


def write_model(source, dest, bits):
    graph = Graph(source).eval().requires_grad_(False)
    outputs = ["controls"]
    if graph.material is not None:
        outputs.append("materials")
    axes = {"pixels": {2: "height", 3: "width"}}
    axes.update({name: {2: "rows", 3: "cols"} for name in outputs})
    path = dest / "motion.onnx"
    torch.onnx.export(
        graph,
        (torch.zeros(1, 3, 252, 448),),
        str(path),
        dynamo=False,
        input_names=["pixels"],
        output_names=outputs,
        dynamic_axes=axes,
        opset_version=17,
    )
    if bits == 8:
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            MatMulNBitsQuantizer,
            QuantFormat,
        )

        # Preserve floating-point activations and the convolutional motion head.
        quantizer = MatMulNBitsQuantizer(
            str(path),
            bits=8,
            block_size=64,
            is_symmetric=True,
            quant_format=QuantFormat.QOperator,
            op_types_to_quantize=("MatMul",),
        )
        quantizer.process()
        model = quantizer.model.model
    else:
        model = onnx.load(path)
    onnx.helper.set_model_props(
        model,
        {
            "format": FORMAT,
            "encoder_revision": REVISION,
            "budget": str(graph.budget),
            "materials": ",".join(MATERIALS) if graph.material is not None else "",
            "matmul_weight_bits": str(bits),
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    LitePredictor(path)
    for name in ("ppocr.onnx", "Apache-2.0.txt", "OpenCV-PP-OCR-LICENSE.txt"):
        if (source / name).is_file():
            shutil.copyfile(source / name, dest / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PyTorch model with a local encoder/ directory")
    parser.add_argument("dest", type=Path, help="New output directory")
    parser.add_argument("--bits", type=int, choices=(8, 32), default=8)
    args = parser.parse_args()
    if args.dest.exists():
        parser.error("Choose a new output directory")
    if not (args.source / "encoder" / "config.json").is_file():
        parser.error("A local DINOv2 Small encoder/ is required")
    torch.set_num_threads(4)
    logging.disable(logging.INFO)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.dest.parent) as tmp:
        path = Path(tmp) / "bundle"
        path.mkdir()
        write_model(args.source, path, args.bits)
        path.rename(args.dest)
    print(f"Saved {args.dest} ({(args.dest / 'motion.onnx').stat().st_size:,} bytes for motion.onnx)")


if __name__ == "__main__":
    main()
