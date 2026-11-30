from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from fake_engine import FakeVideoBackend
from mlx_server import manager
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig
from mlx_server.video.media import VideoInfo
from mlx_server.video.store import JobStore

_FAKE_RUNNER = Path(__file__).with_name("fake_runner.py")


@pytest.fixture
def fake_backend(monkeypatch) -> FakeVideoBackend:
    backend = FakeVideoBackend()
    monkeypatch.setitem(BACKENDS, backend.name, backend)
    return backend


@pytest.fixture
def venvs(monkeypatch, tmp_path) -> Path:
    root = tmp_path / "venvs"
    root.mkdir()
    monkeypatch.setattr(manager, "VENV_DIR", root)
    return root


@pytest.fixture
def store(tmp_path) -> JobStore:
    return JobStore(tmp_path / "videos")


@pytest.fixture
def runner_argv(venvs):
    """How tests launch a runner: same module, fake backend registered."""
    def argv(job_dir: Path, lock_fd: int) -> list[str]:
        return [sys.executable, str(_FAKE_RUNNER), str(venvs), str(job_dir), "--lock-fd", str(lock_fd)]

    return argv


@pytest.fixture
def new_job(fake_backend, store):
    def create(behavior: str = "ok", video: dict | None = None, memory_gb: float = 5, **fields):
        model = ModelConfig(
            name="vid", source="org/vid", backend="fake-video", memory_gb=memory_gb,
            video={"family": "basic", **(video or {})},
        )
        return store.create(
            model=model, mode="t2v", prompt="a red fox",
            extra_params={"behavior": behavior}, **fields,
        )

    return create


def clip(duration: float | None = 10.0, width: int = 768, height: int = 448,
         fps: float | None = 24.0, audio: bool = False) -> VideoInfo:
    """Facts about an uploaded video, as ffprobe would report them."""
    frames = int(duration * fps) if duration is not None and fps else None
    return VideoInfo(width, height, fps, frames, duration, has_audio=audio)


def wait_for(predicate, timeout: float = 15.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")
