"""Render admission, handoff, failure and cache integrity on the existing queue."""

from dataclasses import replace

import pytest
from app.config import get_settings
from app.schemas import RenderCreateRequest
from app.services_comfy import ComfyService
from app.services_queue import RenderQueueService
from app.storage import Storage


@pytest.fixture
def storage(tmp_path):
    settings = replace(
        get_settings(),
        data_dir=tmp_path,
        inputs_dir=tmp_path / "inputs",
        jobs_dir=tmp_path / "jobs",
        renders_dir=tmp_path / "renders",
        comfy_input_dir=tmp_path / "comfy",
        motion_model=None,
    )
    return Storage(settings)


@pytest.mark.asyncio
async def test_one_render_keeps_each_tracks_status_and_releases_failed_requests(storage, monkeypatch):
    queue = RenderQueueService(storage.settings, storage, ComfyService(storage.settings))

    async def download(_url):
        return b"same content", ".jpg"

    monkeypatch.setattr(storage, "download_album_art", download)
    first = RenderCreateRequest(
        track_id="101", artist="a", title="Track A", album_art_url="https://example.org/a"
    )
    next_track = first.model_copy(update={"track_id": "102", "title": "Track B"})
    a = await queue.create_job(first)
    await queue._update_phase(a.job_id, "sampling")
    await queue._update_sampling_progress(a.job_id, 0.4)
    b = await queue.create_job(next_track)
    assert b.joined and not b.cache_hit and b.job_id != a.job_id
    assert queue.queue.qsize() == 1
    assert (await queue.get_job(a.job_id)).progress == (await queue.get_job(b.job_id)).progress
    await queue._update_sampling_progress(a.job_id, 0.75)
    assert (await queue.get_job(a.job_id)).progress == (await queue.get_job(b.job_id)).progress
    assert (await queue.get_job(b.job_id)).track.title == "Track B"

    await queue._fail_job(a.job_id, "MOTION_TIMEOUT", "interrupted")
    assert (await queue.get_job(b.job_id)).error.code == "MOTION_TIMEOUT"
    assert storage.load_jobs()[b.job_id]["status"] == "failed"
    c = await queue.create_job(first)
    assert not c.joined and c.status == "queued"
    d = await queue.create_job(next_track)
    await queue._complete_job(c.job_id, queue.jobs[c.job_id].cache_key)
    assert (await queue.get_job(d.job_id)).status == "completed"
    assert (await queue.get_job(d.job_id)).track.track_id == "102"
    assert storage.load_jobs()[d.job_id]["result"] == storage.load_jobs()[c.job_id]["result"]


def test_corrupt_motion_output_or_missing_thumbnail_is_not_a_cache_hit(storage):
    motion = Storage(replace(storage.settings, motion_model=storage.settings.data_dir / "model"))
    key = "c" * 64
    folder = motion.ensure_render_dir(key)
    movie = folder / "video.mp4"
    thumb = folder / "thumb.jpg"
    movie.write_bytes(b"abc")
    thumb.write_bytes(b"xyz")
    motion.write_meta(key, {"cache_key": key})
    assert motion.cache_exists(key)
    (folder / "edit.npz").write_bytes(b"valid")
    motion.write_meta(key, {"cache_key": key})
    assert motion.cache_exists(key)
    (folder / "edit.npz").write_bytes(b"corrupt")
    assert not motion.cache_exists(key)
    (folder / "edit.npz").write_bytes(b"valid")
    assert motion.cache_exists(key)
    movie.write_bytes(b"abd")
    assert not motion.cache_exists(key)
    movie.write_bytes(b"abc")
    thumb.unlink()
    assert not motion.cache_exists(key)
    (folder / "meta.json").write_bytes(b"{")
    assert not motion.cache_exists(key)


@pytest.mark.asyncio
async def test_upload_does_not_add_an_unrestricted_url_source(storage):
    motion = Storage(replace(storage.settings, motion_model=storage.settings.data_dir / "model"))
    for url in ("not-a-url", "https://example.org/album.png", "http://is1.mzstatic.com/art.png"):
        with pytest.raises(ValueError):
            await motion.download_album_art(url)


@pytest.mark.asyncio
async def test_only_identical_brush_edits_join_and_invalid_edits_never_queue(storage):
    import io
    import json

    from app.services_motion import MotionService
    from PIL import Image

    model = storage.settings.data_dir / "model"
    model.mkdir()
    (model / "motion.onnx").write_bytes(b"version-key-only")
    settings = replace(storage.settings, motion_model=model)
    queue = RenderQueueService(settings, Storage(settings), MotionService(settings))
    request = RenderCreateRequest(track_id="50", artist="artist", title="track", album_art_url="")
    buf = io.BytesIO()
    Image.new("RGB", (64, 50), "#e4b427").save(buf, format="PNG")
    raw = buf.getvalue()
    guide = {"action": "water", "amount": 100, "angle": 0, "strokes": [["move", 80, [[200, 150]]]]}
    auto = await queue.create_job(request, upload=raw)
    edited = await queue.create_job(request, upload=raw, guide=json.dumps(guide))
    same = await queue.create_job(
        request, upload=raw, guide=json.dumps({**guide, "angle": 31}, separators=(",", ":"), sort_keys=True)
    )
    assert not auto.joined and not edited.joined and same.joined
    assert len({auto.job_id, edited.job_id, same.job_id}) == 3
    assert queue.jobs[auto.job_id].guide is None
    assert queue.jobs[edited.job_id].guide == queue.jobs[same.job_id].guide
    assert queue.jobs[edited.job_id].cache_key == queue.jobs[same.job_id].cache_key
    assert queue.jobs[edited.job_id].cache_key != queue.jobs[auto.job_id].cache_key
    for change in ({"amount": 120}, {"strokes": [["move", 80, [[205, 150]]]]}):
        distinct = await queue.create_job(request, upload=raw, guide=json.dumps({**guide, **change}))
        assert not distinct.joined and not distinct.cache_hit
    with pytest.raises(ValueError):
        await queue.create_job(request, upload=raw, guide="{}")
    with pytest.raises(ValueError):
        await queue.create_job(request, guide=json.dumps(guide))
    assert queue.queue.qsize() == 4
    assert len(storage.load_jobs()) == 5

    selected = {**guide, "strokes": [["pick", 200, [[150, 150]]]]}
    with pytest.raises(ValueError):
        await queue.create_job(request, upload=raw, guide=json.dumps(selected))
    assert queue.queue.qsize() == 4
    (model / "affinity-v1.npy").write_bytes(b"version-key-only")
    enabled = RenderQueueService(settings, Storage(settings), MotionService(settings))
    first = await enabled.create_job(request, upload=raw, guide=json.dumps(selected))
    selected["strokes"][0][1] = 15
    duplicate = await enabled.create_job(request, upload=raw, guide=json.dumps(selected))
    assert not first.joined and duplicate.joined and enabled.queue.qsize() == 1
    selected["strokes"][0][2] = [[420, 50]]
    moved = await enabled.create_job(request, upload=raw, guide=json.dumps(selected))
    assert not moved.joined and enabled.queue.qsize() == 2
