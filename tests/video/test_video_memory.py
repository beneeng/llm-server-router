"""Memory sharing between running video jobs and server models.

manager.py and the system memory probes are faked: `alive` maps model name to
(pid, GB); the machine has `RAM` GB of which `other` is used by everything else.
"""
from __future__ import annotations

import asyncio
import os

import pytest

from mlx_server import memory as memory_mod
from mlx_server.config import ModelConfig, ServerConfig
from mlx_server.memory import MemoryManager, Reservation


class Machine:
    RAM = 128.0

    def __init__(self, monkeypatch, **models: float) -> None:
        self.sizes = dict(models)
        self.alive = {name: 1000 + i for i, name in enumerate(models)}
        self.other = 10.0
        self.stopped: list[str] = []
        self.started: list[str] = []
        self.jobs: list[Reservation] = []
        monkeypatch.setattr(memory_mod, "_load_pids", lambda: dict(self.alive))
        monkeypatch.setattr(memory_mod, "_is_alive", lambda pid: pid in self.alive.values())
        monkeypatch.setattr(memory_mod, "_port_bound", lambda port: True)
        monkeypatch.setattr(memory_mod, "stop_process", self._stop)
        monkeypatch.setattr(memory_mod, "start_model", self._start)
        monkeypatch.setattr(
            memory_mod, "_total_model_rss_gb",
            lambda cfg: sum(self.sizes[n] for n in self.alive),
        )
        monkeypatch.setattr(memory_mod, "_available_memory_gb", self.available)
        monkeypatch.setattr(
            memory_mod, "_pid_rss_gb",
            lambda pid: next(self.sizes[n] for n, p in self.alive.items() if p == pid),
        )

    def available(self) -> float:
        used = sum(self.sizes[n] for n in self.alive) + sum(j.footprint_gb for j in self.jobs)
        return self.RAM - self.other - used

    def _stop(self, name: str) -> bool:
        self.stopped.append(name)
        self.alive.pop(name, None)
        return True

    def _start(self, model: ModelConfig) -> int:
        self.started.append(model.name)
        self.alive[model.name] = 2000 + len(self.started)
        return self.alive[model.name]

    def manager(self, cap: float | None = 104.0, floor: float = 12.0, **overrides) -> MemoryManager:
        models = [
            ModelConfig(
                name=n, source=n, backend="mlx-lm", memory_gb=gb, **overrides.get(n, {}),
            )
            for n, gb in self.sizes.items()
        ]
        cfg = ServerConfig(max_total_memory_gb=cap, min_free_memory_gb=floor, models=models)
        mgr = MemoryManager(cfg, reservations=lambda: list(self.jobs))
        for name in self.sizes:
            mgr._touch(name)
        return mgr


def _job(granted: float, footprint: float = 0.0, model: str = "vid") -> Reservation:
    return Reservation("video_x", model, granted, footprint)


def _reserve(mgr: MemoryManager, gb: float) -> tuple[bool, list[float]]:
    granted: list[float] = []
    ok = asyncio.run(mgr.try_reserve(gb, granted.append))
    return ok, granted


# ── reservation arithmetic ─────────────────────────────────────────────────

def test_reservation_counts_the_larger_of_grant_and_footprint():
    assert (_job(50, 10).effective_gb, _job(50, 10).unclaimed_gb) == (50, 40)
    assert (_job(50, 60).effective_gb, _job(50, 60).unclaimed_gb) == (60, 0)


# ── a job asking for memory ────────────────────────────────────────────────

def test_job_gets_memory_at_once_when_there_is_room(monkeypatch):
    m = Machine(monkeypatch, small=10)
    assert _reserve(m.manager(), 50) == (True, [50])
    assert m.stopped == []


def test_job_evicts_an_idle_model_to_fit(monkeypatch):
    m = Machine(monkeypatch, big=86)
    assert _reserve(m.manager(), 50) == (True, [50])
    assert m.stopped == ["big"]


def test_job_never_stops_a_busy_model(monkeypatch):
    m = Machine(monkeypatch, big=86)
    mgr = m.manager()
    mgr.mark_busy("big")
    assert _reserve(mgr, 50) == (False, [])
    assert m.stopped == []


def test_nothing_is_evicted_when_it_still_would_not_fit(monkeypatch):
    """Stopping the small idle model cannot make room next to the busy one, so
    it must not be thrown out on every retry."""
    m = Machine(monkeypatch, big=86, judge=7)
    mgr = m.manager()
    mgr.mark_busy("big")
    assert _reserve(mgr, 50) == (False, [])
    assert m.stopped == []


def test_only_as_many_models_as_needed_are_evicted(monkeypatch):
    m = Machine(monkeypatch, old=40, recent=30)
    assert _reserve(m.manager(), 50) == (True, [50])
    assert m.stopped == ["old"]


def test_job_never_stops_a_protected_model(monkeypatch):
    m = Machine(monkeypatch, big=86)
    mgr = m.manager(big={"protected": True})
    assert _reserve(mgr, 50) == (False, [])
    assert m.stopped == []


def test_job_waits_out_the_startup_grace_period(monkeypatch):
    m = Machine(monkeypatch, big=86)
    mgr = m.manager()
    mgr._started_at["big"] = memory_mod.time.monotonic()
    assert _reserve(mgr, 50) == (False, [])


def test_job_runs_the_before_stop_hook(monkeypatch):
    m = Machine(monkeypatch, big=86)
    mgr = m.manager()
    seen: list[str] = []
    mgr.before_stop = seen.append
    _reserve(mgr, 50)
    assert seen == ["big"]


def test_free_floor_alone_also_blocks_a_job(monkeypatch):
    m = Machine(monkeypatch)
    m.other = 80  # other apps: 48 GB left, 50 + 12 needed
    assert _reserve(m.manager(), 50) == (False, [])


def test_second_reservation_counts_the_first(monkeypatch):
    m = Machine(monkeypatch)
    m.jobs = [_job(70)]
    assert _reserve(m.manager(), 50) == (False, [])


# ── models asking while a job holds memory ─────────────────────────────────

def _ensure(mgr: MemoryManager, name: str) -> None:
    asyncio.run(mgr.ensure_model_ready(name))


def test_model_that_does_not_fit_next_to_a_job_is_refused(monkeypatch):
    m = Machine(monkeypatch, big=86)
    m.alive.clear()
    m.jobs = [_job(50, footprint=48)]
    with pytest.raises(RuntimeError, match="video job"):
        _ensure(m.manager(), "big")
    assert m.started == []


def test_unclaimed_job_memory_counts_against_the_free_floor(monkeypatch):
    """Right after the grant the engine has allocated nothing, so the system
    still reports plenty of free RAM."""
    m = Machine(monkeypatch, mid=40)
    m.alive.clear()
    m.jobs = [_job(80, footprint=0)]
    with pytest.raises(RuntimeError, match="video job"):
        _ensure(m.manager(cap=None), "mid")


def test_job_using_more_than_granted_counts_in_full(monkeypatch):
    m = Machine(monkeypatch, mid=40)
    m.alive.clear()
    m.jobs = [_job(30, footprint=70)]
    with pytest.raises(RuntimeError, match="video job"):
        _ensure(m.manager(floor=0), "mid")


def test_model_that_fits_next_to_a_job_starts(monkeypatch):
    m = Machine(monkeypatch, small=10)
    m.alive.clear()
    m.jobs = [_job(60, footprint=50)]
    _ensure(m.manager(), "small")
    assert m.started == ["small"]


def test_running_model_is_still_served_during_a_job(monkeypatch):
    m = Machine(monkeypatch, small=10)
    m.jobs = [_job(100, footprint=100)]
    _ensure(m.manager(), "small")
    assert m.stopped == []


def test_models_are_evicted_for_a_newcomer_while_a_job_runs(monkeypatch):
    m = Machine(monkeypatch, a=30, b=30)
    m.alive.pop("b")
    m.jobs = [_job(50, footprint=50)]
    _ensure(m.manager(), "b")
    assert (m.stopped, m.started) == (["a"], ["b"])


def test_non_evicting_model_is_refused_during_a_job(monkeypatch):
    m = Machine(monkeypatch, judge=7)
    m.alive.clear()
    m.jobs = [_job(100, footprint=100)]
    with pytest.raises(RuntimeError, match="video job"):
        _ensure(m.manager(judge={"may_evict": False}), "judge")


def test_report_counts_the_job(monkeypatch, fake_backend):
    m = Machine(monkeypatch)
    mgr = m.manager()
    mgr._cfg.models.append(ModelConfig(
        name="vid", source="v", backend="fake-video", memory_gb=50, video={"family": "basic"},
    ))
    m.jobs = [_job(50, footprint=20)]

    rows = {r["name"]: r for r in mgr.memory_report()}

    assert rows["vid"]["alive"] and rows["vid"]["rss_gb"] == 20
    assert rows["__total__"]["rss_gb"] == 20


# ── reservations read from the job store ───────────────────────────────────

def test_only_running_jobs_with_a_grant_reserve_memory(store, new_job):
    from mlx_server.video.reservations import job_reservations

    queued, waiting, granted, dead = (new_job() for _ in range(4))
    fds = []
    for job in (waiting, granted):
        fds.append(store.try_lock(job.id))
        store.update(job.id, status="in_progress", stage="waiting_memory")
    store.grant_memory(granted.id, 20)
    store.grant_memory(dead.id, 30)  # grant left behind by a dead runner
    (store.job_dir(granted.id) / "runner.pid").write_text(str(os.getpid()))
    try:
        found = job_reservations(store)
    finally:
        for fd in fds:
            os.close(fd)

    assert [(r.job_id, r.model, r.granted_gb) for r in found] == [(granted.id, "vid", 20)]
    assert found[0].footprint_gb > 0  # this test process stands in for the runner


# ── a start that cannot succeed must not cost anyone anything ──────────────

@pytest.mark.parametrize("busy", [False, True])
def test_nobody_is_evicted_for_a_model_that_cannot_fit_next_to_a_job(monkeypatch, busy):
    m = Machine(monkeypatch, small=20, huge=86)
    m.alive.pop("huge")
    m.jobs = [_job(60, footprint=60)]
    mgr = m.manager()
    if busy:
        mgr.mark_busy("small")
    with pytest.raises(RuntimeError, match="video job"):
        asyncio.run(asyncio.wait_for(mgr.ensure_model_ready("huge"), timeout=2))
    assert m.stopped == [] and m.started == []


def test_a_job_granted_while_eviction_runs_still_counts(monkeypatch):
    """Eviction releases the lock while it waits for a busy model; a job can be
    granted memory in that window."""
    m = Machine(monkeypatch, old=30, new=30)
    m.alive.pop("new")
    mgr = m.manager(cap=55, floor=0)
    mgr.before_stop = lambda name: m.jobs.append(_job(40))
    with pytest.raises(RuntimeError, match="video job"):
        _ensure(mgr, "new")
    assert m.started == []
