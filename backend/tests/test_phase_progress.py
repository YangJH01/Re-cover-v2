from __future__ import annotations

from app.services_queue import PHASE_PROGRESS


def test_phase_progress_mapping() -> None:
    assert PHASE_PROGRESS == {
        "queued": 0,
        "preparing": 8,
        "prompting": 15,
        "sampling": 20,
        "assembling": 93,
        "postprocessing": 97,
        "done": 100,
        "error": 100,
    }
