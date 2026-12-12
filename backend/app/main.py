from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api_music import router as music_router
from .api_renders import router as renders_router
from .config import get_settings
from .services_comfy import ComfyService
from .services_motion import MotionService
from .services_music import MusicService
from .services_queue import RenderQueueService
from .services_youtube import YouTubeService
from .storage import Storage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AppState:
    storage: Storage
    youtube_service: YouTubeService
    music_service: MusicService
    renderer: ComfyService | MotionService
    queue_service: RenderQueueService


settings = get_settings()

storage = Storage(settings)
youtube_service = YouTubeService(
    api_key=settings.youtube_api_key,
    cache_ttl_sec=settings.youtube_cache_ttl_sec,
    cache_max_size=settings.youtube_cache_max_size,
)
music_service = MusicService(
    youtube_service=youtube_service,
    youtube_lookup_top_k=settings.youtube_lookup_top_k,
)
renderer = MotionService(settings) if settings.motion_model else ComfyService(settings=settings)
queue_service = RenderQueueService(settings=settings, storage=storage, renderer=renderer)

app_state = AppState(
    storage=storage,
    youtube_service=youtube_service,
    music_service=music_service,
    renderer=renderer,
    queue_service=queue_service,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    queue_service.start()
    try:
        yield
    finally:
        await queue_service.stop()


app = FastAPI(title="Music Search + Live2D Render API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"] if settings.motion_model else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.motion_model:
    # Only image and video resources are public. Never serve job metadata or the staging directory.
    @app.get("/static/renders/{key}/{filename}", include_in_schema=False)
    def media(key: str, filename: str):
        if not re.fullmatch("[0-9a-f]{64}", key) or filename not in ("video.mp4", "thumb.jpg"):
            raise HTTPException(404)
        path = storage.render_dir(key) / filename
        if not path.is_file() or not (path.parent / "meta.json").is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})

    app.mount("/static/inputs", StaticFiles(directory=str(settings.inputs_dir)), name="inputs")
    site = settings.project_root / "frontend" / "dist"
    if (site / "index.html").is_file():
        app.mount("/player", StaticFiles(directory=str(site), html=True), name="player")
else:
    app.mount("/static", StaticFiles(directory=str(settings.data_dir)), name="static")

app.include_router(music_router, prefix=settings.api_prefix)
app.include_router(renders_router, prefix=settings.api_prefix)


@app.get("/")
async def health() -> dict[str, str]:
    return {
        "status": "ok"
        if queue_service.worker_task is None or not queue_service.worker_task.done()
        else "degraded",
        "engine": "student" if settings.motion_model else "comfy",
        **({"selection": "point"} if isinstance(renderer, MotionService) and renderer.can_pick else {}),
    }
