"""Router loop and CLI around running video jobs."""
from __future__ import annotations

import asyncio

import pytest
from typer.testing import CliRunner

from conftest import wait_for
from mlx_server import cli
from mlx_server.config import ModelConfig, ServerConfig
from mlx_server.memory import MemoryManager
from mlx_server.video import service
from mlx_server.video.scheduler import Scheduler


@pytest.fixture
def scheduler(store, runner_argv, monkeypatch):
    s = Scheduler(store, runner_argv=runner_argv)
    monkeypatch.setattr(service, "default_store", lambda: store)
    yield s
    s.stop_all(timeout=5)


def _start(scheduler, job):
    scheduler.tick()
    wait_for(lambda: scheduler.waiting_for_memory(), what="job waiting")
    scheduler.store.grant_memory(job.id, 5.0)
    wait_for((scheduler.store.job_dir(job.id) / "engine.ready").exists, what="engine")


def test_loop_runs_a_job_to_completion_granting_memory(store, new_job, scheduler, monkeypatch):
    monkeypatch.setattr(service, "LOOP_SECONDS", 0.05)
    job = new_job()
    mem = MemoryManager(ServerConfig(max_total_memory_gb=None, min_free_memory_gb=0))
    grants: list[float] = []
    real_grant = store.grant_memory
    monkeypatch.setattr(
        store, "grant_memory", lambda i, gb: (grants.append(gb), real_grant(i, gb))
    )

    async def drive() -> None:
        task = asyncio.create_task(service.run_scheduler(scheduler, mem))
        try:
            async with asyncio.timeout(15):
                while not store.get(job.id).finished:
                    await asyncio.sleep(0.05)
        finally:
            task.cancel()

    asyncio.run(drive())

    assert store.get(job.id).state.status == "completed"
    assert grants == [5]


def test_loop_survives_an_error_in_one_round(monkeypatch):
    monkeypatch.setattr(service, "LOOP_SECONDS", 0.01)
    rounds: list[int] = []

    class Broken:
        def tick(self):
            rounds.append(1)
            raise OSError("disk went away")

    async def drive() -> None:
        task = asyncio.create_task(service.run_scheduler(Broken(), None))
        await asyncio.sleep(0.1)
        task.cancel()

    asyncio.run(drive())
    assert len(rounds) > 1


# ── CLI ────────────────────────────────────────────────────────────────────

def _cfg(fake_backend) -> ServerConfig:
    return ServerConfig(models=[
        ModelConfig(name="llm", source="s", backend="mlx-lm", lazy=False),
        ModelConfig(name="vid", source="v", backend="fake-video", memory_gb=5, video={"family": "basic"}),
    ])


@pytest.fixture
def run_cli(monkeypatch, fake_backend):
    calls: list[str] = []
    monkeypatch.setattr(cli, "load_config", lambda: _cfg(fake_backend))
    monkeypatch.setattr(cli, "start_model", lambda m: calls.append(f"start {m.name}") or 1)
    monkeypatch.setattr(cli, "start_router", lambda c: calls.append("start router") or 2)
    monkeypatch.setattr(cli, "stop_process", lambda name: calls.append(f"stop {name}") or True)

    def run(*args: str):
        return CliRunner().invoke(cli.app, list(args), env={"COLUMNS": "200"}), calls

    return run


@pytest.mark.parametrize("args", [["--model", "llm"], []])
def test_start_is_refused_while_a_job_runs(new_job, scheduler, run_cli, args):
    _start(scheduler, new_job("hang"))
    result, calls = run_cli("start", *args, "--no-wait")
    assert result.exit_code == 1
    assert "--force" in result.output
    assert calls == []


def test_start_can_be_forced(new_job, scheduler, run_cli):
    _start(scheduler, new_job("hang"))
    result, calls = run_cli("start", "--model", "llm", "--no-wait", "--force")
    assert result.exit_code == 0, result.output
    assert calls == ["start llm"]


def test_starting_only_the_router_is_allowed_during_a_job(new_job, scheduler, run_cli):
    _start(scheduler, new_job("hang"))
    result, calls = run_cli("start", "--router", "--no-wait")
    assert result.exit_code == 0, result.output
    assert calls == ["start router"]


@pytest.mark.parametrize("args", [[], ["--model", "vid"]])
def test_stop_cancels_the_running_job(store, new_job, scheduler, run_cli, args):
    job = new_job("hang")
    _start(scheduler, job)
    result, _ = run_cli("stop", *args)
    assert result.exit_code == 0, result.output
    assert store.get(job.id).state.error.code == "cancelled"


@pytest.mark.parametrize("args", [["--router"], ["--model", "llm"]])
def test_other_stops_leave_the_job_running(store, new_job, scheduler, run_cli, args):
    job = new_job("hang")
    _start(scheduler, job)
    result, _ = run_cli("stop", *args)
    assert result.exit_code == 0, result.output
    assert store.is_running(job.id)


def test_stop_leaves_queued_jobs_queued(store, new_job, scheduler, run_cli):
    job = new_job()
    run_cli("stop")
    assert store.get(job.id).state.status == "queued"


def test_memory_command_shows_the_running_job(new_job, scheduler, run_cli):
    _start(scheduler, new_job("hang"))
    result, _ = run_cli("memory")
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "vid" in line)
    assert "running" in row
