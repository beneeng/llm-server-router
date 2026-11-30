"""The scheduler: one job at a time, adopted across router restarts, orphans
cleaned up."""
from __future__ import annotations

import os
import signal
import time

import psutil
import pytest

from conftest import wait_for
from mlx_server.video.scheduler import Scheduler


@pytest.fixture
def make_scheduler(store, runner_argv):
    created: list[Scheduler] = []

    def make() -> Scheduler:
        s = Scheduler(store, runner_argv=runner_argv)
        created.append(s)
        return s

    yield make
    for s in created:
        s.stop_all(timeout=5)


def _status(store, job):
    return store.get(job.id).state.status


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def _drive(scheduler, predicate, what="condition", grant=True):
    """Tick like the router does, granting memory to a job that waits for it."""
    def step():
        scheduler.tick()
        waiting = scheduler.waiting_for_memory()
        if grant and waiting is not None:
            scheduler.store.grant_memory(waiting.id, 5.0)
        return predicate()

    return wait_for(step, what=what)


def test_tick_without_jobs_does_nothing(make_scheduler):
    make_scheduler().tick()


def test_jobs_run_one_at_a_time_oldest_first(store, new_job, make_scheduler):
    first = new_job("slow")
    time.sleep(0.01)
    second = new_job()
    scheduler = make_scheduler()

    scheduler.tick()
    scheduler.tick()
    assert (_status(store, first), _status(store, second)) == ("in_progress", "queued")

    (store.job_dir(first.id) / "continue").touch()
    _drive(scheduler, lambda: _status(store, second) == "completed", "second job")
    assert _status(store, first) == "completed"


def test_a_job_is_reported_as_waiting_for_memory_until_granted(store, new_job, make_scheduler):
    job = new_job("slow")
    scheduler = make_scheduler()
    assert scheduler.waiting_for_memory() is None

    _drive(scheduler, lambda: scheduler.waiting_for_memory(), "waiting job", grant=False)
    assert scheduler.waiting_for_memory().id == job.id

    store.grant_memory(job.id, 5.0)
    assert scheduler.waiting_for_memory() is None


def test_a_new_scheduler_adopts_the_running_job(store, new_job, make_scheduler):
    running = new_job("slow")
    time.sleep(0.01)
    queued = new_job()
    first = make_scheduler()
    _drive(first, (store.job_dir(running.id) / "engine.pgid").exists, "engine")

    restarted = make_scheduler()  # "router restart"
    restarted.tick()

    assert (_status(store, running), _status(store, queued)) == ("in_progress", "queued")
    (store.job_dir(running.id) / "continue").touch()
    _drive(restarted, lambda: _status(store, queued) == "completed")


def test_dead_runner_fails_the_job_and_kills_the_orphaned_engine(store, new_job, make_scheduler):
    job = new_job("hang")
    scheduler = make_scheduler()
    ready = store.job_dir(job.id) / "engine.ready"
    _drive(scheduler, ready.exists, "engine")
    engine = int((store.job_dir(job.id) / "engine.pgid").read_text())
    runner = int((store.job_dir(job.id) / "runner.pid").read_text())

    os.kill(runner, signal.SIGKILL)
    _drive(scheduler, lambda: _status(store, job) == "failed", "job to fail")

    assert store.get(job.id).state.error.code == "runner_died"

    def engine_gone():
        try:
            return psutil.Process(engine).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True

    wait_for(engine_gone, what="orphan to be killed")


def test_orphan_cleanup_never_kills_an_unrelated_process(store, new_job, make_scheduler):
    """A stale pgid can be reused by something else; only processes that belong
    to this job directory may be killed."""
    job = new_job()
    store.update(job.id, status="in_progress", stage="generating")
    (store.job_dir(job.id) / "engine.pgid").write_text(str(os.getpid()))

    make_scheduler().tick()  # would kill this test run if unchecked

    assert store.get(job.id).state.error.code == "runner_died"


def test_cancelling_a_queued_job_never_starts_it(store, new_job, make_scheduler):
    job = new_job()
    scheduler = make_scheduler()

    scheduler.cancel(job.id)

    assert store.get(job.id).state.error.code == "cancelled"
    scheduler.tick()
    assert not (store.job_dir(job.id) / "runner.pid").exists()


def test_runner_that_cannot_be_launched_fails_the_job(store, new_job):
    job = new_job()
    scheduler = Scheduler(store, runner_argv=lambda job_dir, fd: ["/nonexistent/python"])
    scheduler.tick()
    assert store.get(job.id).state.error.code == "runner_died"
    assert not store.is_running(job.id)


def test_stop_all_cancels_the_running_job_and_leaves_queued_ones(store, new_job, make_scheduler):
    running = new_job("stubborn")
    time.sleep(0.01)
    queued = new_job()
    scheduler = make_scheduler()
    _drive(scheduler, (store.job_dir(running.id) / "engine.ready").exists, "engine")

    stopped = scheduler.stop_all(timeout=10)

    assert stopped == [running.id]
    assert store.get(running.id).state.error.code == "cancelled"
    assert _status(store, queued) == "queued"
    assert not store.is_running(running.id)


def test_stop_all_also_kills_what_a_dead_runner_left_behind(store, new_job, make_scheduler):
    """The runner died while no router was ticking; `mlx stop` is the next
    thing to look."""
    job = new_job("hang")
    scheduler = make_scheduler()
    _drive(scheduler, (store.job_dir(job.id) / "engine.ready").exists, "engine")
    engine = int((store.job_dir(job.id) / "engine.pgid").read_text())
    runner = int((store.job_dir(job.id) / "runner.pid").read_text())
    os.kill(runner, signal.SIGKILL)
    wait_for(lambda: not store.is_running(job.id), what="runner to die")

    stopped = make_scheduler().stop_all(timeout=5)

    assert stopped == [job.id]
    assert store.get(job.id).state.status == "failed"
    wait_for(lambda: _gone(engine), what="orphan to be killed")


def test_a_dead_runners_download_is_killed_too(store, new_job, make_scheduler, venvs):
    (venvs / "repos").write_text("org/weights")
    (venvs / "fetch-behavior").write_text("hang")
    job = new_job()
    scheduler = make_scheduler()
    _drive(scheduler, (venvs / "download.ready").exists, "download")
    runner = psutil.Process(int((store.job_dir(job.id) / "runner.pid").read_text()))
    [download] = [p for p in runner.children() if "caffeinate" not in p.name()]
    runner.kill()

    _drive(scheduler, lambda: _status(store, job) == "failed", "job to fail")

    wait_for(lambda: _gone(download.pid), what="download to be killed")


@pytest.mark.parametrize("behavior", ["ok", "fail"])
def test_finished_jobs_keep_no_memory_grant(store, new_job, make_scheduler, behavior):
    job = new_job(behavior)
    scheduler = make_scheduler()
    _drive(scheduler, lambda: store.get(job.id).finished, "job to finish")
    wait_for(lambda: not store.is_running(job.id), what="runner to exit")
    assert store.granted_gb(job.id) is None
