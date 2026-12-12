from __future__ import annotations

from app.storage import Storage


def test_cache_key_is_stable_for_same_inputs() -> None:
    data = b"same-image"
    k1 = Storage.compute_cache_key(data, "v1", "presetA")
    k2 = Storage.compute_cache_key(data, "v1", "presetA")
    assert k1 == k2


def test_cache_key_changes_with_workflow_version() -> None:
    data = b"same-image"
    k1 = Storage.compute_cache_key(data, "v1", "presetA")
    k2 = Storage.compute_cache_key(data, "v2", "presetA")
    assert k1 != k2


def test_cache_key_ignores_album_identity_when_provided() -> None:
    k1 = Storage.compute_cache_key(b"img-a", "v1", "presetA", album_identity="album-123")
    k2 = Storage.compute_cache_key(b"img-a", "v1", "presetA", album_identity="album-999")
    assert k1 == k2


def test_cache_key_changes_when_image_bytes_change() -> None:
    k1 = Storage.compute_cache_key(b"img-a", "v1", "presetA", album_identity="album-123")
    k2 = Storage.compute_cache_key(b"img-b", "v1", "presetA", album_identity="album-123")
    assert k1 != k2


def test_album_identity_cache_key_changes_with_album_identity() -> None:
    k1 = Storage.compute_album_identity_cache_key("album-123", "v1", "presetA")
    k2 = Storage.compute_album_identity_cache_key("album-999", "v1", "presetA")
    assert k1 != k2


def test_changing_the_optional_intent_weights_invalidates_completed_renders(tmp_path) -> None:
    from dataclasses import replace

    from app.config import get_settings
    from app.services_motion import MotionService

    model = tmp_path / "weights"
    model.mkdir()
    (model / "motion.onnx").write_bytes(b"model")
    settings = replace(get_settings(), motion_model=model)
    original = MotionService(settings).version
    intent = model / "intent-v1.npy"
    intent.write_bytes(b"first")
    first = MotionService(settings).version
    intent.write_bytes(b"other")
    second = MotionService(settings).version
    assert len({original, first, second}) == 3
    assert MotionService(settings).version == second

    selection = model / "affinity-v1.npy"
    selection.write_bytes(b"point-selector")
    third = MotionService(settings).version
    assert third != second
    selection.write_bytes(b"retrained-point-selector")
    fourth = MotionService(settings).version
    assert fourth != third
    (model / "anchor-v1.npy").write_bytes(b"position")
    fifth = MotionService(settings).version
    assert fourth != fifth
    (model / "proposal-v1.npy").write_bytes(b"automatic")
    assert MotionService(settings).version != fifth
