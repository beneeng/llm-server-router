"""Finished jobs expire; everything else stays."""
from __future__ import annotations

import asyncio
import os
import time

from typer.testing import CliRunner

from mlx_server import cli
from mlx_server.config import ServerConfig
from mlx_server.video import service
from mlx_server.video.retention import sweep


def _finished(store, new_job, age: float):
    job = new_job()
    store.update(job.id, status="failed", completed_at=time.time() - age)
    (store.job_dir(job.id) / "output.mp4").write_bytes(b"x" * 100)
    return job


def test_nothing_to_sweep(store):
    assert sweep(store, ttl_seconds=10) == (0, 0)


def test_only_expired_finished_jobs_are_removed(store, new_job):
    old = _finished(store, new_job, age=100)
    recent = _finished(store, new_job, age=1)
    queued = new_job()

    removed, freed = sweep(store, ttl_seconds=10)

    assert removed == 1 and freed >= 100
    assert [j.id for j in store.list()] == [recent.id, queued.id]
    assert not store.job_dir(old.id).exists()


def test_dry_run_deletes_nothing(store, new_job):
    job = _finished(store, new_job, age=100)
    assert sweep(store, ttl_seconds=10, dry_run=True)[0] == 1
    assert store.get(job.id) is not None


def test_abandoned_staging_directories_are_removed_after_a_day(store):
    stale, fresh = store.root / ".tmp-upload-old", store.root / ".tmp-upload-new"
    for d in (stale, fresh):
        d.mkdir(parents=True)
    two_days_ago = time.time() - 2 * 86400
    os.utime(stale, (two_days_ago, two_days_ago))

    sweep(store, ttl_seconds=10)

    assert not stale.exists() and fresh.exists()


def test_router_loop_sweeps(store, new_job, monkeypatch):
    monkeypatch.setattr(service, "LOOP_SECONDS", 0.01)
    job = _finished(store, new_job, age=7200)

    class Idle:
        def __init__(self):
            self.store = store

        def tick(self):
            pass

        def waiting_for_memory(self):
            return None

    async def drive():
        task = asyncio.create_task(service.run_scheduler(Idle(), None, ttl_seconds=3600))
        await asyncio.sleep(0.1)
        task.cancel()

    asyncio.run(drive())
    assert store.get(job.id) is None


def test_mlx_gc_includes_expired_videos(store, new_job, monkeypatch):
    job = _finished(store, new_job, age=7200)
    monkeypatch.setattr(service, "default_store", lambda: store)
    monkeypatch.setattr(cli, "load_config", lambda: ServerConfig(video_ttl_hours=1))
    monkeypatch.setattr("mlx_server.apc_gc.sweep_once", lambda **kw: (0, 0))

    dry = CliRunner().invoke(cli.app, ["gc", "--dry-run"])
    assert "Would remove 1 video job" in dry.output and store.get(job.id)

    result = CliRunner().invoke(cli.app, ["gc"])
    assert result.exit_code == 0, result.output
    assert store.get(job.id) is None
