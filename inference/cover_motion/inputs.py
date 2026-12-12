"""Shared image and feature conventions for both inference runtimes."""

import math
from pathlib import Path

from PIL import Image, ImageOps

REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH = 14
DEPTH_FORMAT = "cover-depth-v1"
RESPONSE_CHANNELS = "motion,light,persistence,relative"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MATERIALS = (
    "fabric",
    "hair",
    "sky",
    "water",
    "fire",
    "foliage",
    "face",
    "type",
    "figure",
    "light",
    "flag",
    "apparel",
    "falls",
)

SURFACES = MATERIALS + (
    "banner",
    "building",
    "window",
    "cloud",
    "meteor",
    "drop",
    "waves",
    "sun",
    "flame",
    "smoke",
    "mountain",
    "skyline",
    "feather",
    "sand",
    "sphere",
    "stars",
)
CONCEPTS = (
    "figure",
    "hair",
    "face",
    "apparel",
    "fabric",
    "flag",
    "banner",
    "drop",
    "meteor",
    "submerged",
    "water",
    "waves",
    "lake",
    "falls",
    "sky",
    "cloud",
    "stars",
    "mountain",
    "sun",
    "moon",
    "fire",
    "smoke",
    "snow",
    "rain",
    "leaves",
    "forest",
    "petals",
    "building",
    "window",
    "sand",
    "light",
    "feather",
    "sphere",
    "circle",
    "line",
    "prism",
    "abstract",
    "fluid",
    "type",
    "music",
    "animal",
    "machine",
    "glow",
    "space",
    "landscape",
    "illustration",
)


def grid_size(image_size, budget=1296):
    """Return a patch grid (width, height), preserving the composition."""
    w, h = image_size
    if min(w, h) < 1 or not 1 / 4 <= w / h <= 4:
        raise ValueError("Expected a cover with aspect ratio from 1:4 to 4:1")
    return round(math.sqrt(budget * w / h)), round(math.sqrt(budget * h / w))


def open_rgb(path: Path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resize_grid(image: Image.Image, grid):
    w, h = grid
    return image.convert("RGB").resize((w * PATCH, h * PATCH), Image.Resampling.BICUBIC)
