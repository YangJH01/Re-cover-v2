"""Package a locally trained model for CPU inference with ONNX Runtime."""

import argparse
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch.nn import functional as F

from .activity import load_activity
from .cinema.actor import PointHead, load_actors, load_details
from .cinema.choice import load_choice
from .cinema.roles import DETAILS, POINTS, ROLES
from .cinema.vision import CHOICES
from .depth import load_depth
from .encoder import PatchEncoder
from .head import load_head
from .inputs import (
    CONCEPTS,
    DEPTH_FORMAT,
    MATERIALS,
    PATCH,
    RESPONSE_CHANNELS,
    REVISION,
    SURFACES,
)
from .lite import FORMAT, LitePredictor
from .material import load_material
from .surface import load_surface


class Graph(torch.nn.Module):
    """Evaluate one patch grid. The runtime requests the relevant output at each resolution."""

    def __init__(self, source):
        super().__init__()
        self.encoder = PatchEncoder(source / "encoder", "cpu").model
        self.encoder.set_attn_implementation("eager")
        self.head, self.budget = load_head(source / "head.safetensors", "cpu")
        path = source / "material.safetensors"
        self.material = load_material(path, "cpu") if path.is_file() else None
        path = source / "activity.safetensors"
        self.activity = load_activity(path, "cpu") if path.is_file() else None
        path = source / "response.safetensors"
        self.response = load_activity(path, "cpu", response=True) if path.is_file() else None
        if self.response is not None and self.activity is None:
            raise ValueError("Region response requires an activity head")
        path = source / "surface.safetensors"
        self.surface = load_surface(path, "cpu") if path.is_file() else None
        path = source / "depth.safetensors"
        self.depth = load_depth(path, "cpu") if path.is_file() else None
        if self.surface is not None and self.material is None:
            raise ValueError("Studio requires the base material head")
        path = source / "choice.safetensors"
        self.choice = load_choice(path, "cpu") if path.is_file() else None
        if self.choice is not None and self.surface is None:
            raise ValueError("Motion choices require surface predictions")
        path = source / "actors.safetensors"
        self.actors = load_actors(path, "cpu") if path.is_file() else None
        if self.actors is not None and self.choice is None:
            raise ValueError("Object proposals require motion choices")
        path = source / "details.safetensors"
        self.details = load_details(path, "cpu") if path.is_file() else None
        if self.details is not None and self.actors is None:
            raise ValueError("Part detectors require actor predictions")

        path = source / "points-v1.npy"
        self.points = PointHead(path) if path.is_file() else None
        if self.points is not None and self.details is None:
            raise ValueError("Point instructions require a complete Student model")

    def forward(self, pixels):
        multi = any(
            net is not None and net.channels == 768
            for net in (self.head, self.activity, self.surface, self.choice, self.points)
        )
        output = self.encoder(pixels, output_hidden_states=multi or self.depth is not None)
        height, width = pixels.shape[-2:]
        h, w = height // PATCH, width // PATCH
        last = F.normalize(output.last_hidden_state[:, 1:], dim=2)
        features = last
        if multi:
            middle = F.normalize(output.hidden_states[8][:, 1:], dim=2)
            features = torch.cat((last, middle), dim=2)
        spatial = features.transpose(1, 2).reshape(1, -1, h, w)
        result = [self.head(spatial[:, : self.head.channels])]
        if self.material is not None:
            scores = self.material(last).sigmoid().transpose(1, 2)
            result.append(scores.reshape(1, len(MATERIALS), h, w))
        if self.activity is not None:
            result.append(self.activity(spatial, pixels))
        if self.surface is not None:
            regions, context = self.surface(features)
            result.extend(
                [
                    regions.sigmoid().transpose(1, 2).reshape(1, len(SURFACES), h, w),
                    context * 3 - 12,
                ]
            )
        if self.depth is not None:
            result.append(self.depth(output.hidden_states, h, w))
        if self.response is not None:
            result.append(self.response(spatial, pixels).sigmoid())
        if self.choice is not None:
            result.append(self.choice(spatial))
        if self.actors is not None:
            maps = self.actors(features)
            result.append(maps.transpose(1, 2).reshape(1, len(ROLES), h, w))
        if self.details is not None:
            maps = self.details(features)
            result.append(maps.transpose(1, 2).reshape(1, len(DETAILS), h, w))
        if self.points is not None:
            maps = self.points(features)
            result.append(maps.transpose(1, 2).reshape(1, len(POINTS), h, w))
        return tuple(result) if len(result) > 1 else result[0]


def write_model(source, dest, bits):
    graph = Graph(source).eval().requires_grad_(False)
    outputs = ["controls"]
    if graph.material is not None:
        outputs.append("materials")
    if graph.activity is not None:
        outputs.append("activity")
    if graph.surface is not None:
        outputs.extend(["surfaces", "concepts"])
    if graph.depth is not None:
        outputs.append("depth")
    if graph.response is not None:
        outputs.append("response")
    if graph.choice is not None:
        outputs.append("choices")
    if graph.actors is not None:
        outputs.append("actors")
    if graph.details is not None:
        outputs.append("details")
    if graph.points is not None:
        outputs.append("points")
    axes = {"pixels": {2: "height", 3: "width"}}
    axes.update({name: {2: "rows", 3: "cols"} for name in outputs if name not in ("concepts", "choices")})
    if graph.depth is not None:
        axes["depth"] = {2: "depth_rows", 3: "depth_cols"}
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
            "surfaces": ",".join(SURFACES) if graph.surface is not None else "",
            "concepts": ",".join(CONCEPTS) if graph.surface is not None else "",
            "activity": "flow,color,cos2,sin2" if graph.activity is not None else "",
            "depth": DEPTH_FORMAT if graph.depth is not None else "",
            "response": RESPONSE_CHANNELS if graph.response is not None else "",
            "choices": ",".join(CHOICES) if graph.choice is not None else "",
            "actors": ",".join(ROLES) if graph.actors is not None else "",
            "details": ",".join(DETAILS) if graph.details is not None else "",
        },
    )
    if graph.points is not None:
        point_spec = model.metadata_props.add()
        point_spec.key = "points"
        point_spec.value = ",".join(POINTS)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    LitePredictor(path)
    for name in (
        "ppocr.onnx",
        "Apache-2.0.txt",
        "OpenCV-PP-OCR-LICENSE.txt",
        "scene.onnx",
        "intent-v1.npy",
    ):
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
