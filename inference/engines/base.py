from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


@dataclass
class LoRASpec:
    path: str
    adapter_name: str = "live2d"
    scale: float = 1.0


@dataclass
class GenerationRequest:
    image_path: Path
    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    num_frames: int = 49
    fps: int = 16
    num_inference_steps: int = 24
    guidance_scale: float = 5.0
    seed: int = 42
    output_path: Path = Path("outputs/out.mp4")


@dataclass
class StageTimings:
    model_load_sec: float
    prompt_encode_sec: float
    denoise_sec: float
    vae_decode_sec: float
    postprocess_sec: float
    total_sec: float


@dataclass
class MemoryStats:
    peak_vram_gb: float
    peak_ram_gb: float
    start_free_vram_gb: float
    start_free_ram_gb: float


def _serialize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    return value


@dataclass
class GenerationResult:
    video_path: Path
    timings: StageTimings
    memory: MemoryStats
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible metrics, including nested request paths."""
        return _serialize(asdict(self))


class BaseVideoEngine(ABC):
    @abstractmethod
    def load(self) -> None:
        """Load the configured model."""

    @abstractmethod
    def generate(self, req: GenerationRequest) -> GenerationResult:
        """Generate and measure one video."""

    @abstractmethod
    def unload(self) -> None:
        """Release the loaded model."""


def prepare_square_image(image_path: Path, width: int, height: int) -> Image.Image:
    """Center-crop the source to the target aspect ratio and resize in RGB."""
    with Image.open(image_path) as source:
        return ImageOps.fit(source.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
