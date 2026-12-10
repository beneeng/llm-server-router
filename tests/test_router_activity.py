"""`GET /v1/activity`: can a low-priority task start without disturbing anyone?

No real backend, model or video job. Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_router_activity.py -v
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from mlx_server import activity, keepawake, router
from mlx_server.config import ModelConfig, ServerConfig


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(activity.time, "monotonic", clock)
    monkeypatch.setattr(router.time, "time", clock)
    monkeypatch.setattr(router, "_tracker", activity.Tracker())
    return clock


@pytest.fixture
def jobs(monkeypatch) -> list:
    jobs: list = []
    scheduler = SimpleNamespace(store=SimpleNamespace(list=lambda: jobs))
    monkeypatch.setattr(router, "_video_scheduler_instance", scheduler)
    return jobs


def _job(completed_at: float | None = None):
    return SimpleNamespace(finished=completed_at is not None,
                           state=SimpleNamespace(completed_at=completed_at))


def _activity(query: str = "") -> dict:
    response = TestClient(router.app).get("/v1/activity" + query)
    assert response.status_code == 200
    return response.json()


def test_idle_time_grows_while_nothing_happens(clock, jobs):
    clock.now += 700
    assert _activity() == {"busy": False, "requests_in_flight": 0, "video_jobs": 0, "idle_seconds": 700}


def test_asking_does_not_count_as_activity(clock, jobs):
    clock.now += 700
    _activity()
    assert _activity()["idle_seconds"] == 700


def test_a_long_running_request_is_busy(clock, jobs):
    router._tracker.begin("text")
    clock.now += 3600
    assert _activity() == {"busy": True, "requests_in_flight": 1, "video_jobs": 0, "idle_seconds": 0}


def test_idle_time_starts_when_the_request_ends(clock, jobs):
    router._tracker.begin("text")
    clock.now += 3600
    router._tracker.end("text")
    clock.now += 30
    assert _activity()["idle_seconds"] == 30


def test_an_unfinished_video_job_is_busy(clock, jobs):
    jobs.append(_job())
    clock.now += 700
    assert _activity() == {"busy": True, "requests_in_flight": 0, "video_jobs": 1, "idle_seconds": 0}


def test_idle_time_starts_when_the_last_video_job_ends(clock, jobs):
    clock.now += 3600
    jobs.extend([_job(completed_at=clock.now - 500), _job(completed_at=clock.now - 20)])
    assert _activity()["idle_seconds"] == 20


def test_llm_requests_do_not_disturb_the_image_and_video_view(clock, jobs):
    """An agent that runs on this router can wait for the media models to be quiet."""
    clock.now += 700
    router._tracker.begin("text")
    assert _activity("?modality=image,video") == {
        "busy": False, "requests_in_flight": 0, "video_jobs": 0, "idle_seconds": 700}
    assert _activity()["busy"]


def test_an_image_request_is_seen_by_the_filter(clock, jobs):
    router._tracker.begin("image")
    assert _activity("?modality=image,video")["busy"]
    router._tracker.end("image")
    clock.now += 40
    assert _activity("?modality=image,video")["idle_seconds"] == 40


def test_video_jobs_only_count_when_video_is_asked_for(clock, jobs):
    clock.now += 700
    jobs.append(_job())
    assert _activity("?modality=video")["busy"]
    assert not _activity("?modality=image")["busy"]


@pytest.mark.parametrize("query", ["?modality=images", "?modality=", "?modality=image,llm"])
def test_a_typo_is_an_error_instead_of_looking_idle(clock, jobs, query):
    assert TestClient(router.app).get("/v1/activity" + query).status_code == 400


# ── proxied requests are counted under their model's modality ────────────────

class _Memory:
    before_stop = None

    def __init__(self, seen: list):
        self.seen = seen

    async def ensure_model_ready(self, name: str) -> None:
        self.seen.append((_activity("?modality=image")["busy"], _activity("?modality=text")["busy"]))

    def mark_busy(self, name: str) -> None: ...
    def mark_idle(self, name: str) -> None: ...


@pytest.mark.parametrize("backend, busy", [("krea2", (True, False)), ("mlx-lm", (False, True))])
def test_a_proxied_request_counts_from_model_loading_until_it_is_answered(
    clock, jobs, monkeypatch, backend, busy
):
    seen: list = []
    cfg = ServerConfig(models=[ModelConfig(name="m", source="org/m", backend=backend)])
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", _Memory(seen))
    monkeypatch.setattr(keepawake, "begin", lambda: None)
    monkeypatch.setattr(keepawake, "end", lambda: None)
    real = httpx.AsyncClient
    monkeypatch.setattr(router.httpx, "AsyncClient", lambda *a, **k: real(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})), **k))

    assert TestClient(router.app).post("/v1/any", json={"model": "m"}).status_code == 200

    assert seen == [busy]
    assert not _activity()["busy"]
