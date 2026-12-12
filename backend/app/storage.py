from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import Settings
from .services_motion import MAX_UPLOAD


class Storage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ensure_directories()

    def ensure_directories(self) -> None:
        for path in (
            self.settings.data_dir,
            self.settings.inputs_dir,
            self.settings.renders_dir,
            self.settings.jobs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        if self.settings.motion_model is None:
            self.settings.comfy_input_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_cache_key(
        album_art_bytes: bytes,
        workflow_version: str,
        render_preset: str,
        album_identity: str | None = None,
    ) -> str:
        # Keep album_identity in signature for backward compatibility with callers.
        _ = album_identity
        digest = hashlib.sha256()
        digest.update(album_art_bytes)
        digest.update(workflow_version.encode("utf-8"))
        digest.update(render_preset.encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def compute_album_identity_cache_key(
        album_identity: str,
        workflow_version: str,
        render_preset: str,
    ) -> str:
        digest = hashlib.sha256()
        digest.update(f"album:{album_identity}".encode())
        digest.update(workflow_version.encode("utf-8"))
        digest.update(render_preset.encode("utf-8"))
        return digest.hexdigest()

    def render_dir(self, cache_key: str) -> Path:
        return self.settings.renders_dir / cache_key

    def cache_exists(self, cache_key: str) -> bool:
        render_dir = self.render_dir(cache_key)
        video = render_dir / "video.mp4"
        meta = render_dir / "meta.json"
        if not (video.is_file() and meta.is_file()):
            return False
        if not self.settings.motion_model:
            return True
        try:
            state = json.loads(meta.read_text("utf8"))
            if state["cache_key"] != cache_key:
                return False
            names = ["video.mp4", "thumb.jpg"]
            if "edit.npz" in state["files"] or (self.settings.motion_model / "affinity-v1.npy").is_file():
                names.append("edit.npz")
            for name in names:
                with (render_dir / name).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != state["files"][name]:
                        return False
        except (OSError, ValueError, TypeError, KeyError):
            return False
        return True

    def result_urls(self, cache_key: str) -> tuple[str, str]:
        return (
            f"/static/renders/{cache_key}/video.mp4",
            f"/static/renders/{cache_key}/thumb.jpg",
        )

    async def download_album_art(self, album_art_url: str, timeout_sec: int = 30) -> tuple[bytes, str]:
        if self.settings.motion_model:
            # The local engine accepts the music search provider's artwork and direct uploads.
            src = urlsplit(album_art_url)
            if (
                src.scheme != "https"
                or not (src.hostname or "").endswith(".mzstatic.com")
                or src.port not in (None, 443)
                or src.username is not None
                or src.password is not None
            ):
                raise ValueError("검색 결과의 표지를 선택하거나 이미지 파일을 직접 열어 주세요.")
            async with (
                httpx.AsyncClient(timeout=timeout_sec, follow_redirects=False) as client,
                client.stream("GET", album_art_url) as response,
            ):
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(content) + len(chunk) > MAX_UPLOAD:
                        raise ValueError("이미지가 너무 커요.")
                    content.extend(chunk)
            return bytes(content), ".png"
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            response = await client.get(album_art_url)
            response.raise_for_status()

        content_type = response.headers.get("content-type", "").split(";")[0].strip()
        ext = mimetypes.guess_extension(content_type) or ".jpg"
        if ext == ".jpe":
            ext = ".jpg"

        return response.content, ext

    def persist_album_art(self, content: bytes, cache_key: str, ext: str) -> str:
        filename = f"album_{cache_key}{ext}"
        local_input = self.settings.inputs_dir / filename
        comfy_input = self.settings.comfy_input_dir / filename

        local_input.write_bytes(content)
        if self.settings.motion_model is None:
            shutil.copy2(local_input, comfy_input)

        return filename

    def ensure_render_dir(self, cache_key: str) -> Path:
        render_dir = self.render_dir(cache_key)
        render_dir.mkdir(parents=True, exist_ok=True)
        return render_dir

    def write_meta(self, cache_key: str, data: dict[str, Any]) -> None:
        render_dir = self.ensure_render_dir(cache_key)
        meta_path = render_dir / "meta.json"
        if self.settings.motion_model:
            data["files"] = {}
            names = ["video.mp4", "thumb.jpg"]
            if (render_dir / "edit.npz").is_file():
                names.append("edit.npz")
            for name in names:
                with (render_dir / name).open("rb") as f:
                    data["files"][name] = hashlib.file_digest(f, "sha256").hexdigest()
        temporary = meta_path.with_suffix(".partial")
        temporary.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")
        temporary.replace(meta_path)

    def write_job(self, job_id: str, data: dict[str, Any]) -> None:
        path = self.settings.jobs_dir / f"{job_id}.json"
        temporary = path.with_suffix(".partial")
        temporary.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")
        temporary.replace(path)

    def delete_job(self, job_id: str) -> None:
        path = self.settings.jobs_dir / f"{job_id}.json"
        if path.exists():
            path.unlink()

    def load_jobs(self) -> dict[str, dict[str, Any]]:
        jobs: dict[str, dict[str, Any]] = {}
        for path in self.settings.jobs_dir.glob("*.json"):
            try:
                jobs[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
        return jobs
