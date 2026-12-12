from __future__ import annotations

import asyncio
import re
import uuid

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from .schemas import (
    RenderCreateRequest,
    RenderCreateResponse,
    RenderHistoryClearResponse,
    RenderHistoryItem,
    RenderHistoryResponse,
    RenderStatusResponse,
)
from .services_motion import MAX_UPLOAD, MotionService
from .services_queue import RenderQueueService

router = APIRouter(prefix="/renders", tags=["renders"])


def get_queue_service() -> RenderQueueService:
    from .main import app_state

    return app_state.queue_service


queue_dependency = Depends(get_queue_service)


@router.post("", response_model=RenderCreateResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_render_job(
    req: RenderCreateRequest,
    queue_service: RenderQueueService = queue_dependency,
) -> RenderCreateResponse:
    try:
        return await queue_service.create_job(req)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "표지를 불러올 수 없어요. 다른 표지로 다시 시도해 주세요.") from exc


@router.post("/upload", response_model=RenderCreateResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_render_job(
    request: Request,
    title: str = Query(min_length=1, max_length=160),
    queue_service: RenderQueueService = queue_dependency,
) -> RenderCreateResponse:
    if queue_service.settings.motion_model is None:
        raise HTTPException(404, "CPU 모드가 필요해요.")
    if request.headers.get("content-type", "").split(";")[0].lower() not in (
        "image/jpeg",
        "image/png",
        "image/webp",
    ):
        raise HTTPException(415, "JPEG, PNG, WebP 표지를 선택해 주세요.")
    hints = request.headers.getlist("x-cover-guide")
    if len(hints) > 1:
        raise HTTPException(422, "영역 설정은 한 번만 보내 주세요.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD:
            raise HTTPException(413, "표지는 12MB 이하여야 해요.")
        data.extend(chunk)
    req = RenderCreateRequest(
        track_id=f"local-{uuid.uuid4()}", title=title, artist="내 파일", album_art_url=""
    )
    try:
        return await queue_service.create_job(req, upload=bytes(data), guide=hints[0] if hints else None)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/history", response_model=RenderHistoryResponse)
async def get_render_history(
    limit: int = Query(default=6, ge=1, le=50),
    include_failed: bool = Query(default=False),
    queue_service: RenderQueueService = queue_dependency,
) -> RenderHistoryResponse:
    records = await queue_service.list_history(limit=limit, include_failed=include_failed)
    return RenderHistoryResponse(
        items=[
            RenderHistoryItem(
                job_id=record.job_id,
                status=record.status,  # type: ignore[arg-type]
                track={
                    **record.track,
                    "album_art_url": record.track.get("album_art_url")
                    or (f"/static/inputs/{record.image_filename}" if record.image_filename else None),
                },
                result=record.result,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            for record in records
        ]
    )


@router.delete("/history", response_model=RenderHistoryClearResponse)
async def clear_render_history(
    include_failed: bool = Query(default=False),
    queue_service: RenderQueueService = queue_dependency,
) -> RenderHistoryClearResponse:
    deleted_count = await queue_service.clear_history(include_failed=include_failed)
    return RenderHistoryClearResponse(deleted_count=deleted_count)


async def _selection(job_id: str, queue_service: RenderQueueService, request: Request | None = None):
    renderer = queue_service.renderer
    if not isinstance(renderer, MotionService) or not renderer.can_pick:
        raise HTTPException(404, "선택 모델이 설치되지 않았어요.")
    guide = None
    if request is not None:
        from inference.cover_motion.controls import Guide

        hints = request.headers.getlist("x-cover-guide")
        try:
            guide = Guide.parse(hints[0] if len(hints) == 1 else None)
            if not guide.picks:
                raise ValueError("Missing seed")
        except ValueError as exc:
            raise HTTPException(422, "선택한 위치를 확인해 주세요.") from exc
    item = await queue_service.get_job(job_id)
    if item is None or item.status != "completed" or not item.track.track_id.startswith("local-"):
        raise HTTPException(404, "완성한 표지가 필요해요.")
    key = item.result.cache_key or ""
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise HTTPException(404, "표지를 찾을 수 없어요.")
    try:
        async with queue_service.decode_slots:
            return await asyncio.to_thread(renderer.selection, key, guide)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(409, "선택 정보가 바뀌었어요. 표지를 다시 열어 주세요.") from exc


@router.get("/{job_id}/selection")
async def suggest_positions(
    job_id: str, response: Response, queue_service: RenderQueueService = queue_dependency
) -> dict[str, list[int]]:
    response.headers["Cache-Control"] = "no-store"
    return await _selection(job_id, queue_service)


@router.post("/{job_id}/selection", response_class=Response)
async def preview_selection(
    job_id: str, request: Request, queue_service: RenderQueueService = queue_dependency
) -> Response:
    mask = await _selection(job_id, queue_service, request)
    return Response(mask, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/{job_id}", response_model=RenderStatusResponse)
async def get_render_job(
    job_id: str, queue_service: RenderQueueService = queue_dependency
) -> RenderStatusResponse:
    status_result = await queue_service.get_job(job_id)
    if not status_result:
        raise HTTPException(status_code=404, detail="job not found")
    return status_result
