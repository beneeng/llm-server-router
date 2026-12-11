"""The detached job runner, run for real against the fake engine."""
from __future__ import annotations

import os
import signal
import subprocess

import psutil
import pytest

from conftest import wait_for


@pytest.fixture
def launch(store, runner_argv):
    procs: list[subprocess.Popen] = []

    def start(job, grant: float | None = 5.0) -> subprocess.Popen:
        fd = store.try_lock(job.id)
        store.update(job.id, status="in_progress", stage="provisioning")
        if grant is not None:
            store.grant_memory(job.id, grant)
        proc = subprocess.Popen(
            runner_argv(store.job_dir(job.id), fd), pass_fds=(fd,), start_new_session=True,
        )
        os.close(fd)
        procs.append(proc)
        return proc

    yield start
    for proc in procs:
        if proc.poll() is None:
            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
            proc.kill()
        proc.wait()


def _finished(store, job):
    state = store.get(job.id).state
    return state if state.status in ("completed", "failed") else None


def _run(store, launch, job, **kw):
    proc = launch(job, **kw)
    state = wait_for(lambda: _finished(store, job), what="job to finish")
    proc.wait(timeout=10)
    return state


def _engine_pid(store, job) -> int:
    ready = store.job_dir(job.id) / "engine.ready"
    wait_for(ready.exists, what="engine to run")
    return int((store.job_dir(job.id) / "engine.pgid").read_text())


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_successful_job_completes_with_a_video(store, new_job, launch):
    job = new_job()

    state = _run(store, launch, job)

    assert (state.status, state.stage, state.progress, state.error) == ("completed", None, 100, None)
    assert state.completed_at >= state.started_at
    assert state.peak_memory_gb > 0
    job_dir = store.job_dir(job.id)
    assert (job_dir / "output.mp4").stat().st_size > 0
    assert (job_dir / "thumbnail.jpg").stat().st_size > 0
    assert "done" in (job_dir / "job.log").read_text()
    assert not store.is_running(job.id)


def test_runner_holds_the_mac_awake_for_its_own_lifetime(store, new_job, launch, venvs):
    job = new_job()
    proc = launch(job)
    wait_for(lambda: _finished(store, job))
    assert (venvs / "awake").read_text() == str(proc.pid)


def test_progress_is_published_while_the_engine_runs(store, new_job, launch):
    job = new_job("slow")
    launch(job)

    wait_for(lambda: store.get(job.id).state.progress == 25, what="progress 25")

    assert store.get(job.id).state.stage == "generating"
    (store.job_dir(job.id) / "continue").touch()
    wait_for(lambda: _finished(store, job))


@pytest.mark.parametrize("behavior, code", [
    ("fail", "engine_failed"),
    ("no-output", "invalid_output"),
    ("garbage", "invalid_output"),
])
def test_engine_problems_fail_the_job(store, new_job, launch, behavior, code):
    job = new_job(behavior)
    state = _run(store, launch, job)
    assert (state.status, state.error.code) == ("failed", code)


def test_engine_failure_message_carries_the_last_output(store, new_job, launch):
    state = _run(store, launch, new_job("fail"))
    assert "the engine exploded" in state.error.message
    assert "exit code 3" in state.error.message


@pytest.mark.parametrize("behavior", ["hang", "stubborn"])
def test_cancel_stops_the_engine(store, new_job, launch, behavior):
    job = new_job(behavior)
    launch(job)
    engine = _engine_pid(store, job)

    store.request_cancel(job.id)
    state = wait_for(lambda: _finished(store, job))

    assert state.error.code == "cancelled"
    wait_for(lambda: _gone(engine), what="engine to die")


def test_sigterm_to_the_runner_cancels_the_job(store, new_job, launch):
    job = new_job("hang")
    proc = launch(job)
    engine = _engine_pid(store, job)

    proc.send_signal(signal.SIGTERM)
    state = wait_for(lambda: _finished(store, job))

    assert state.error.code == "cancelled"
    wait_for(lambda: _gone(engine), what="engine to die")


def test_silent_engine_is_stopped_as_stalled(store, new_job, launch):
    job = new_job("silent", video={"stall_timeout_minutes": 0.01})
    state = _run(store, launch, job)
    assert state.error.code == "stalled"


def test_job_exceeding_its_max_runtime_is_stopped(store, new_job, launch):
    job = new_job("hang", video={"max_runtime_minutes": 0.01})
    state = _run(store, launch, job)
    assert state.error.code == "timeout"


def test_engine_does_not_start_before_memory_is_granted(store, new_job, launch):
    job = new_job()
    launch(job, grant=None)

    wait_for(lambda: store.get(job.id).state.stage == "waiting_memory", what="waiting_memory")
    assert not (store.job_dir(job.id) / "engine.pgid").exists()

    store.grant_memory(job.id, 5.0)
    assert wait_for(lambda: _finished(store, job)).status == "completed"


def test_memory_wait_has_a_deadline(store, new_job, launch):
    job = new_job(memory_wait_timeout_s=0.3)
    state = _run(store, launch, job, grant=None)
    assert state.error.code == "memory_timeout"


def test_cancel_while_waiting_for_memory(store, new_job, launch):
    job = new_job()
    launch(job, grant=None)
    wait_for(lambda: store.get(job.id).state.stage == "waiting_memory")
    store.request_cancel(job.id)
    assert wait_for(lambda: _finished(store, job)).error.code == "cancelled"


def test_provisioning_failure_fails_the_job(store, new_job, launch, venvs):
    (venvs / "break-install").touch()
    state = _run(store, launch, new_job())
    assert state.error.code == "provisioning_failed"
    assert "pip exploded" in state.error.message


@pytest.mark.parametrize("needed", [False, True])
def test_companion_envs_are_installed_when_the_job_needs_them(
    store, new_job, launch, venvs, needed
):
    if needed:
        (venvs / "companion").touch()

    state = _run(store, launch, new_job())

    assert state.status == "completed", state.error
    assert (venvs / "fake-helper" / "bin" / "python3").exists() == needed


# ── downloads ──────────────────────────────────────────────────────────────

def test_missing_weights_are_downloaded_before_memory_is_requested(store, new_job, launch, venvs):
    (venvs / "repos").write_text("org/weights")
    job = new_job()
    launch(job, grant=None)

    wait_for(lambda: store.get(job.id).state.stage == "waiting_memory")
    assert (venvs / "cached" / "org--weights").exists()

    store.grant_memory(job.id, 5.0)
    assert wait_for(lambda: _finished(store, job)).status == "completed"
    log = (store.job_dir(job.id) / "job.log").read_text()
    assert f"using org/weights={venvs / 'cached' / 'org--weights'}" in log


def test_failed_download_fails_the_job(store, new_job, launch, venvs):
    (venvs / "repos").write_text("org/weights")
    (venvs / "fetch-behavior").write_text("fail")
    state = _run(store, launch, new_job())
    assert state.error.code == "download_failed"
    assert "you shall not pass" in state.error.message


def test_a_hanging_download_can_be_cancelled(store, new_job, launch, venvs):
    (venvs / "repos").write_text("org/weights")
    (venvs / "fetch-behavior").write_text("hang")
    job = new_job()
    launch(job)
    wait_for((venvs / "download.ready").exists, what="download")
    assert store.get(job.id).state.stage == "downloading"

    store.request_cancel(job.id)

    assert wait_for(lambda: _finished(store, job)).error.code == "cancelled"


def test_completed_job_records_what_was_produced(store, new_job, launch):
    state = _run(store, launch, new_job())
    assert (state.output.width, state.output.height, state.output.frames) == (64, 48, 8)


def test_engines_find_ffmpeg_even_with_a_minimal_path():
    """A launchd-started router has no Homebrew in PATH, and engines call ffmpeg."""
    from mlx_server.video.media import engine_path

    assert engine_path("/usr/bin:/bin").split(":")[:2] == ["/usr/bin", "/bin"]
    assert "/opt/homebrew/bin" in engine_path("/usr/bin:/bin").split(":")
    assert engine_path("/opt/homebrew/bin:/bin") == "/opt/homebrew/bin:/bin"


@pytest.mark.parametrize("override", [False, True])
def test_engine_working_directory_comes_from_the_backend(
    store, new_job, launch, venvs, override
):
    if override:
        (venvs / "workdir").touch()
    job = new_job()

    assert _run(store, launch, job).status == "completed"

    expected = venvs if override else store.job_dir(job.id)
    log = (store.job_dir(job.id) / "job.log").read_text()
    assert f"cwd={expected.resolve()}" in log
