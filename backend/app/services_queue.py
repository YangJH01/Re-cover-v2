from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial

from .config import Settings
from .schemas import (
    RenderCreateRequest,
    RenderCreateResponse,
    RenderError,
    RenderResult,
    RenderStatusResponse,
    RenderTrackInfo,
)
from .services_comfy import ComfyError, ComfyService
from .services_motion import MotionError, MotionService, normalize_cover
from .storage import Storage

log = logging.getLogger(__name__)

PHASE_PROGRESS = {
    "queued": 0,
    "preparing": 8,
    "prompting": 15,
    "sampling": 20,
    "assembling": 93,
    "postprocessing": 97,
    "done": 100,
    "error": 100,
}


SAMPLING_PROGRESS_START = PHASE_PROGRESS["sampling"]
SAMPLING_PROGRESS_END = PHASE_PROGRESS["assembling"] - 1


@dataclass
class JobRecord:
    job_id: str
    status: str
    phase: str
    progress: int
    track: dict[str, str]
    result: dict[str, str | None]
    error: dict[str, str | None]
    cache_key: str | None
    image_filename: str | None
    created_at: str
    updated_at: str
    guide: str | None = None

    def to_status(self, queue_position: int, estimated_wait_sec: int) -> RenderStatusResponse:
        return RenderStatusResponse(
            job_id=self.job_id,
            status=self.status,  # type: ignore[arg-type]
            phase=self.phase,  # type: ignore[arg-type]
            progress=self.progress,
            queue_position=queue_position,
            estimated_wait_sec=estimated_wait_sec,
            track=RenderTrackInfo(**self.track),
            result=RenderResult(**self.result),
            error=RenderError(**self.error),
        )


class RenderQueueService:
    def __init__(self, settings: Settings, storage: Storage, renderer: ComfyService | MotionService) -> None:
        self.settings = settings
        self.storage = storage
        self.renderer = renderer
        self.version = renderer.version if isinstance(renderer, MotionService) else settings.workflow_version
        self.inflight: dict[str, list[str]] = {}
        self.decode_slots = asyncio.Semaphore(2)
        self.jobs: dict[str, JobRecord] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.lock = asyncio.Lock()
        self.worker_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self.inflight.clear()
        self.queue = asyncio.Queue()
        self._load_existing_jobs()
        self.worker_task = asyncio.create_task(self._worker(), name="render-queue-worker")

    async def stop(self) -> None:
        if self.worker_task:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass

    def _now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _load_existing_jobs(self) -> None:
        existing = self.storage.load_jobs()
        for job_id, raw in existing.items():
            record = JobRecord(**raw)
            if record.status in {"queued", "processing"}:
                record.status = "failed"
                record.phase = "error"
                record.progress = PHASE_PROGRESS["error"]
                record.error = {
                    "code": "RESTART_INTERRUPTED",
                    "message": "job was interrupted by server restart",
                }
                record.updated_at = self._now()
                self.storage.write_job(job_id, asdict(record))
            self.jobs[job_id] = record

    async def create_job(
        self,
        req: RenderCreateRequest,
        upload: bytes | None = None,
        guide: str | None = None,
    ) -> RenderCreateResponse:
        preset = self.settings.render_preset
        if guide is not None:
            if not self.settings.motion_model or upload is None:
                raise ValueError("직접 고른 표지에만 영역을 지정할 수 있어요.")
            from inference.cover_motion.controls import Guide

            try:
                edit = Guide.parse(guide)
                if edit.picks and (not isinstance(self.renderer, MotionService) or not self.renderer.can_pick):
                    raise ValueError("No point selector installed")
                guide = edit.encode()
            except ValueError as exc:
                raise ValueError("영역 설정을 확인해 주세요. 선을 줄이거나 다시 그려 주세요.") from exc
            preset += ":guide-v1:" + hashlib.sha256(guide.encode("ascii")).hexdigest()
        if upload is None:
            data, ext = await self.storage.download_album_art(req.album_art_url)
        else:
            if not self.settings.motion_model:
                raise ValueError("직접 열기는 CPU 모드에서 사용할 수 있어요.")
            data, ext = upload, ".png"
        if self.settings.motion_model:
            async with self.decode_slots:
                data = await asyncio.to_thread(normalize_cover, data)
            ext = ".png"
        key = self.storage.compute_cache_key(data, self.version, preset)
        candidates = [key]
        if req.album_id and self.settings.motion_model is None:
            legacy = self.storage.compute_album_identity_cache_key(
                req.album_id, self.version, self.settings.render_preset
            )
            if legacy != key:
                candidates.append(legacy)
        job_id = str(uuid.uuid4())
        # A single queue owns admission and publication. A duplicate track keeps
        # its own metadata and job id but follows the same render and progress.
        async with self.lock:
            active = self.inflight.get(key)
            cached = (
                None
                if active
                else next((item for item in candidates if self.storage.cache_exists(item)), None)
            )
            source = None
            leader = None
            if cached:
                key = cached
                video, thumbnail = self.storage.result_urls(key)
                status, phase = "completed", "done"
            else:
                video = thumbnail = None
                if active:
                    leader = self.jobs[active[0]]
                    source = leader.image_filename
                    status, phase = leader.status, leader.phase
                else:
                    source = self.storage.persist_album_art(data, key, ext)
                    status, phase = "queued", "queued"
            track = req.model_dump()
            if upload is not None:
                track["album_art_url"] = thumbnail or f"/static/inputs/{source}"
            now = self._now()
            job = JobRecord(
                job_id=job_id,
                status=status,
                phase=phase,
                progress=leader.progress if leader else PHASE_PROGRESS[phase],
                track=track,
                result={"video_url": video, "thumbnail_url": thumbnail, "cache_key": key},
                error={"code": None, "message": None},
                cache_key=key,
                image_filename=source,
                guide=guide,
                created_at=now,
                updated_at=now,
            )
            self.storage.write_job(job_id, asdict(job))
            self.jobs[job_id] = job
            if not cached:
                self.inflight.setdefault(key, []).append(job_id)
                if not leader:
                    self.queue.put_nowait(job_id)
        return RenderCreateResponse(
            job_id=job_id,
            status=job.status,
            cache_hit=cached is not None,
            joined=leader is not None,
            poll_url=f"{self.settings.api_prefix}/renders/{job_id}",
        )

    def _publish(self, job: JobRecord):
        group = self.inflight.get(job.cache_key or "", [job.job_id])
        terminal = job.status in {"completed", "failed"}
        if terminal:
            self.inflight.pop(job.cache_key or "", None)
        for job_id in group:
            target = self.jobs[job_id]
            if target is not job:
                target.status, target.phase, target.progress = job.status, job.phase, job.progress
                target.result, target.error = job.result.copy(), job.error.copy()
                target.updated_at = job.updated_at
            # All live clients observe the same counters. On restart the existing
            # recovery path fails either queued or processing records.
            if terminal or target is job:
                try:
                    self.storage.write_job(job_id, asdict(target))
                except OSError:
                    # In particular, never kill the only worker while reporting a disk-full error.
                    log.exception("Failed to persist render job %s", job_id)

    async def get_job(self, job_id: str) -> RenderStatusResponse | None:
        async with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            queue_position = self._queue_position(job)

        estimated_wait = 0
        if job.status == "queued":
            estimated_wait = max(0, queue_position) * self.settings.estimated_job_sec

        return job.to_status(queue_position=queue_position, estimated_wait_sec=estimated_wait)

    async def list_history(self, limit: int = 6, include_failed: bool = False) -> list[JobRecord]:
        async with self.lock:
            records = list(self.jobs.values())

        if include_failed:
            filtered = [record for record in records if record.status in {"completed", "failed"}]
        else:
            filtered = [record for record in records if record.status == "completed"]

        def sort_key(record: JobRecord) -> tuple[float, float]:
            return (
                self._parse_iso_timestamp(record.updated_at),
                self._parse_iso_timestamp(record.created_at),
            )

        filtered.sort(key=sort_key, reverse=True)
        return filtered[:limit]

    async def clear_history(self, include_failed: bool = False) -> int:
        async with self.lock:
            target_ids = [
                job_id
                for job_id, record in self.jobs.items()
                if record.status == "completed" or (include_failed and record.status == "failed")
            ]
            for job_id in target_ids:
                self.jobs.pop(job_id, None)
                self.storage.delete_job(job_id)
        return len(target_ids)

    @staticmethod
    def _parse_iso_timestamp(value: str | None) -> float:
        if not value:
            return 0.0
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            return 0.0

    def _queue_position(self, job: JobRecord) -> int:
        if job.status == "processing":
            return 0
        if job.status != "queued":
            return 0

        queued_ids = list(self.queue._queue)
        try:
            return queued_ids.index(self.inflight.get(job.cache_key or "", [job.job_id])[0]) + 1
        except ValueError:
            return 1

    async def _update_phase(self, job_id: str, phase: str) -> None:
        async with self.lock:
            job = self.jobs[job_id]
            job.phase = phase
            job.progress = PHASE_PROGRESS[phase]
            job.updated_at = self._now()
            if phase != "queued":
                job.status = "processing"
            self._publish(job)

    async def _update_sampling_progress(self, job_id: str, ratio: float) -> None:
        ratio = max(0.0, min(1.0, ratio))
        mapped = SAMPLING_PROGRESS_START + round((SAMPLING_PROGRESS_END - SAMPLING_PROGRESS_START) * ratio)
        async with self.lock:
            job = self.jobs[job_id]
            if job.phase != "sampling" or job.status not in {"processing", "queued"}:
                return
            if mapped <= job.progress:
                return
            job.progress = mapped
            job.status = "processing"
            job.updated_at = self._now()
            self._publish(job)

    async def _complete_job(self, job_id: str, cache_key: str) -> None:
        video_url, thumb_url = self.storage.result_urls(cache_key)
        async with self.lock:
            job = self.jobs[job_id]
            job.status = "completed"
            job.phase = "done"
            job.progress = PHASE_PROGRESS["done"]
            job.result = {"video_url": video_url, "thumbnail_url": thumb_url, "cache_key": cache_key}
            job.error = {"code": None, "message": None}
            job.updated_at = self._now()
            self._publish(job)

    async def _fail_job(self, job_id: str, code: str, message: str) -> None:
        async with self.lock:
            job = self.jobs[job_id]
            job.status = "failed"
            job.phase = "error"
            job.progress = PHASE_PROGRESS["error"]
            job.error = {"code": code, "message": message}
            job.updated_at = self._now()
            self._publish(job)

    async def _worker(self) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                await self._update_phase(job_id, "preparing")

                async with self.lock:
                    job = self.jobs[job_id]
                    cache_key = job.cache_key
                    image_filename = job.image_filename
                if not cache_key or not image_filename:
                    raise ComfyError("OUTPUT_NOT_FOUND", "missing cache key or image file")

                render_dir = self.storage.ensure_render_dir(cache_key)

                start_ts = time.monotonic()
                video_path, thumb_path = await self.renderer.render(
                    image_filename=image_filename,
                    cache_key=cache_key,
                    render_dir=render_dir,
                    phase_callback=partial(self._update_phase, job_id),
                    sampling_progress_callback=partial(self._update_sampling_progress, job_id),
                    **({"guide": job.guide} if job.guide is not None else {}),
                )

                self.storage.write_meta(
                    cache_key,
                    {
                        "track": job.track,
                        "cache_key": cache_key,
                        "video_path": str(video_path),
                        "thumb_path": str(thumb_path),
                        "elapsed_sec": round(time.monotonic() - start_ts, 2),
                        "workflow_version": self.version,
                        "render_preset": self.settings.render_preset,
                        **({"guide": job.guide} if job.guide is not None else {}),
                        "created_at": self._now(),
                    },
                )

                await self._complete_job(job_id, cache_key=cache_key)
            except (ComfyError, MotionError) as exc:
                await self._fail_job(job_id, exc.code, exc.message)
            except Exception as exc:
                if self.settings.motion_model:
                    log.exception("Motion worker failed for %s", job_id)
                    await self._fail_job(
                        job_id, "MOTION_RENDER_FAILED", "영상을 만들지 못했어요. 다시 시도해 주세요."
                    )
                else:
                    await self._fail_job(job_id, "COMFY_HTTP_ERROR", str(exc))
            finally:
                self.queue.task_done()
