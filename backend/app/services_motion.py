"""Local CPU animation, isolated so a timed-out job cannot keep rendering over its retry."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from .config import Settings

MAX_UPLOAD = 12 * 1024 * 1024
FRAMES = 144


class MotionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def normalize_cover(raw: bytes) -> bytes:
    """Decode one still, normalize orientation and remove embedded metadata before storage."""
    from PIL import Image, ImageOps

    if not 0 < len(raw) <= MAX_UPLOAD:
        raise ValueError("표지 파일은 12MB 이하여야 해요.")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as im:
            w, h = im.size
            if w * h > 16_000_000 or not 0.25 <= w / h <= 4 or getattr(im, "is_animated", False):
                raise ValueError(
                    "정지 이미지 한 장, 최대 1,600만 화소, 가로세로 비율 1:4~4:1을 사용해 주세요."
                )
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.info.clear()
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", compress_level=1)
            return buf.getvalue()
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("읽을 수 있는 JPEG, PNG 또는 WebP 표지를 선택해 주세요.") from exc


class MotionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        model = settings.motion_model
        if not model or not (model / "motion.onnx").is_file():
            raise RuntimeError("COVER_MOTION_MODEL must point to the Student ONNX directory")
        self.model = model
        self.affinity = model / "affinity-v1.npy"
        self.can_pick = self.affinity.is_file()
        self.anchor = model / "anchor-v1.npy"
        self.version = self._version()

    def _version(self) -> str:
        root = self.settings.project_root / "inference"
        files = [root / "motion_field.py", *sorted((root / "cover_motion").rglob("*.py")), Path(__file__)]
        files.extend(
            self.model / name
            for name in (
                "motion.onnx", "ppocr.onnx", "scene.onnx", "intent-v1.npy",
                "affinity-v1.npy", "anchor-v1.npy", "proposal-v1.npy",
            )
            if (self.model / name).is_file()
        )
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.name.encode())
            with path.open("rb") as src:
                digest.update(hashlib.file_digest(src, "sha256").digest())
        return f"student:{self.settings.workflow_version}:{digest.hexdigest()}"

    async def render(
        self,
        image_filename: str,
        cache_key: str,
        render_dir: Path,
        phase_callback: Callable[[str], Awaitable[None]],
        sampling_progress_callback: Callable[[float], Awaitable[None]],
        guide: str | None = None,
    ) -> tuple[Path, Path]:
        source = self.settings.inputs_dir / image_filename
        video, thumb = render_dir / "video.mp4", render_dir / "thumb.jpg"
        # The output name already contains the 64-digit cache key. Nesting it
        # under that same key crosses Windows MAX_PATH in deep installations.
        # A sibling staging area stays on the same volume for atomic replace.
        with tempfile.TemporaryDirectory(dir=render_dir.parent) as folder:
            staging = Path(folder)
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                "inference.cover_motion",
                str(source),
                "--model",
                str(self.model),
                "--student",
                *(["--guide", guide] if guide is not None else []),
                *(["--save-selection"] if self.can_pick else []),
                "--out",
                str(staging),
                "--web",
                "--progress",
                "--size",
                "640",
                "--fps",
                "24",
                "--seconds",
                "6",
                "--frame-workers",
                "4",
                cwd=self.settings.project_root,
                stdout=asyncio.subprocess.PIPE,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                await asyncio.wait_for(
                    self._watch(process, phase_callback, sampling_progress_callback),
                    self.settings.render_timeout_sec,
                )
            except TimeoutError as exc:
                raise MotionError(
                    "MOTION_TIMEOUT", "생성 제한 시간이 지나 작업을 중단했어요. 다시 시도해 주세요."
                ) from exc
            finally:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
            await phase_callback("assembling")
            output = staging / (source.stem + ".mp4")
            if process.returncode or not output.is_file():
                raise MotionError(
                    "MOTION_RENDER_FAILED", "CPU 영상 생성에 실패했어요. 모델과 입력 이미지를 확인해 주세요."
                )
            await phase_callback("postprocessing")
            await asyncio.to_thread(self._thumbnail, source, staging / "thumb.jpg")
            if self.can_pick:
                (staging / (source.stem + ".edit.npz")).replace(render_dir / "edit.npz")
            (staging / "thumb.jpg").replace(thumb)
            output.replace(video)
        return video, thumb

    def selection(self, key: str, guide=None) -> bytes | dict[str, list[int]]:
        """Re-use this job's cached features without returning them to the client."""
        from inference.cover_motion.animate import display_image
        from inference.cover_motion.cinema.affinity import load_weights, preview, suggestions
        from inference.cover_motion.inputs import open_rgb

        folder = self.settings.renders_dir / key
        meta = json.loads((folder / "meta.json").read_text("utf8"))
        if meta["cache_key"] != key or meta["workflow_version"] != self.version:
            raise ValueError("Stale selection")
        data = (folder / "edit.npz").read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["files"]["edit.npz"]:
            raise ValueError("Corrupt selection")
        source = self.settings.inputs_dir / f"album_{key}.png"
        rgb = display_image(open_rgb(source), 640)
        if guide is None:
            return suggestions(io.BytesIO(data), rgb, self.anchor if self.anchor.is_file() else None)
        return preview(rgb, guide, io.BytesIO(data), load_weights(self.affinity))

    @staticmethod
    def _thumbnail(source: Path, dest: Path):
        from PIL import Image

        with Image.open(source) as im:
            im.thumbnail((360, 360), Image.Resampling.LANCZOS)
            im.convert("RGB").save(dest, quality=90)

    @staticmethod
    async def _watch(process, phase, progress):
        assert process.stdout is not None
        async for line in process.stdout:
            event = json.loads(line)
            if event.get("stage") == "predict":
                await phase("prompting")
            elif event.get("stage") == "render":
                await phase("sampling")
            elif "submitted" in event:
                await progress(event["submitted"] / FRAMES)
        await process.wait()
