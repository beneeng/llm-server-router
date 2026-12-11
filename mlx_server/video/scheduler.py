"""Decides which video job runs. One at a time, oldest first.

Holds no state of its own beyond child handles: everything is read from the job
store, so a restarted router simply carries on and adopts a running job.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from .. import manager
from ..backends import BACKENDS
from .store import Job, JobStore

logger = logging.getLogger("mlx_server.video")

_LOG_TAIL_BYTES = 2000


def _runner_argv(job_dir: Path, lock_fd: int) -> list[str]:
    return [sys.executable, "-m", "mlx_server.video.runner", str(job_dir), "--lock-fd", str(lock_fd)]


def _kill_group_of_job(pid_file: Path, markers: tuple[str, ...]) -> None:
    """SIGKILL the process group recorded in `pid_file`, if it still belongs to
    the job. Pids get reused, so a member's command line must carry one of the
    `markers`."""
    try:
        pgid = int(pid_file.read_text())
    except (OSError, ValueError):
        return
    for proc in psutil.process_iter():
        try:
            if os.getpgid(proc.pid) != pgid:
                continue
            if any(marker in arg for arg in proc.cmdline() for marker in markers):
                os.killpg(pgid, signal.SIGKILL)
                return
        except (psutil.Error, ProcessLookupError, PermissionError):
            continue


class Scheduler:
    def __init__(
        self,
        store: JobStore,
        runner_argv: Callable[[Path, int], list[str]] = _runner_argv,
    ) -> None:
        self.store = store
        self._argv = runner_argv
        self._children: list[subprocess.Popen] = []

    def _unfinished(self) -> list[Job]:
        return [j for j in self.store.list() if not j.finished]

    def tick(self) -> None:
        """Settle dead jobs and start the next one if none is running."""
        self._children = [p for p in self._children if p.poll() is None]  # reap
        busy = False
        queued: list[Job] = []
        for job in self._unfinished():
            if self.store.is_running(job.id):
                busy = True
            elif job.state.status == "in_progress" or self.store.cancel_requested(job.id):
                self._settle(job.id)
            else:
                queued.append(job)
        if queued and not busy:
            self._launch(queued[0].id)

    def waiting_for_memory(self) -> Job | None:
        """The running job that needs a memory grant, if any."""
        for job in self._unfinished():
            if (
                job.state.stage == "waiting_memory"
                and self.store.granted_gb(job.id) is None
                and self.store.is_running(job.id)
            ):
                return job
        return None

    def cancel(self, job_id: str) -> None:
        """Ask a job to stop. A job without a runner is settled immediately."""
        job = self.store.get(job_id)
        if job is None or job.finished:
            return
        self.store.request_cancel(job_id)
        if not self.store.is_running(job_id):
            self._settle(job_id)

    def stop_all(self, timeout: float = 30.0, model: str | None = None) -> list[str]:
        """Cancel every started job (of `model`, if given) and wait for it,
        including one whose runner died unnoticed and may have left an engine
        behind. Queued jobs stay queued."""
        running = [
            j.id for j in self._unfinished()
            if model in (None, j.request.model)
            and (j.state.status == "in_progress" or self.store.is_running(j.id))
        ]
        for job_id in running:
            self.store.request_cancel(job_id)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and any(self.store.is_running(j) for j in running):
            time.sleep(0.1)
        for job_id in running:
            if self.store.is_running(job_id):
                job = self.store.get(job_id)
                if job is not None:
                    self._kill_processes(job)
                time.sleep(0.2)
            self._settle(job_id)
        self._children = [p for p in self._children if p.poll() is None]
        return running

    def _kill_processes(self, job: Job) -> None:
        """Stop whatever still runs for a job: the engine's process group, and
        the runner's (installer and download children)."""
        directory = self.store.job_dir(job.id)
        _kill_group_of_job(directory / "engine.pgid", (str(directory),))
        markers = [str(directory), "mlx_server.video.downloads"]
        backend = BACKENDS.get(job.request.snapshot.get("backend", ""))
        if backend is not None and backend.kind == "job":
            # Only video engine envs: no model server runs from those.
            markers += [
                f"{manager.VENV_DIR / b.env}{os.sep}" for b in (backend, *backend.companions)
            ]
        _kill_group_of_job(directory / "runner.pid", tuple(markers))

    def _settle(self, job_id: str) -> None:
        """Close a job that has no runner but is not finished."""
        fd = self.store.try_lock(job_id)
        if fd is None:
            return
        try:
            job = self.store.get(job_id)  # re-read: the runner may just have finished
            if job is None or job.finished:
                return
            directory = self.store.job_dir(job_id)
            self._kill_processes(job)
            self.store.clear_grant(job_id)
            if self.store.cancel_requested(job_id):
                error = {"code": "cancelled", "message": "The job was cancelled."}
            else:
                error = {
                    "code": "runner_died",
                    "message": "The job runner ended unexpectedly:\n" + self._log_tail(directory),
                }
            logger.warning("video job %s: %s", job_id, error["code"])
            self.store.update(job_id, status="failed", error=error)
        finally:
            os.close(fd)

    @staticmethod
    def _log_tail(directory: Path) -> str:
        try:
            data = (directory / "job.log").read_bytes()
        except OSError:
            return "(no log)"
        return data[-_LOG_TAIL_BYTES:].decode(errors="replace")

    def _launch(self, job_id: str) -> None:
        fd = self.store.try_lock(job_id)
        if fd is None:
            return
        try:
            job = self.store.get(job_id)
            if job is None or job.state.status != "queued":
                return
            directory = self.store.job_dir(job_id)
            self.store.update(job_id, status="in_progress", stage="provisioning")
            with (directory / "job.log").open("a") as log:
                try:
                    # The child inherits the locked descriptor, so the job never
                    # looks dead between launch and runner start-up.
                    self._children.append(subprocess.Popen(
                        self._argv(directory, fd),
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, pass_fds=(fd,), cwd=self.store.root,
                    ))
                    logger.info("video job %s started (%s)", job_id, job.request.model)
                except OSError as exc:
                    self.store.update(job_id, status="failed", error={
                        "code": "runner_died", "message": f"Could not start the job runner: {exc}",
                    })
        finally:
            os.close(fd)
