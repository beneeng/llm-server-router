"""One detached process per video job: `python -m mlx_server.video.runner <jobdir>`.

It prepares the engine env, downloads missing weights, waits for the router to
reserve memory, runs the engine CLI and records the outcome in the job
directory. It does not depend on
the router staying up, and it keeps the Mac awake itself: a locked screen has
overheated this machine during long generations.

A watcher thread enforces cancellation and the time limits in every stage by
terminating the child processes, so even a blocking pip install or download can
be stopped.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import psutil

from ..keepawake import hold as hold_awake
from ..manager import ensure_backend_env
from ..memory import _proc_rss_bytes
from .downloads import Hub, PreflightError, preflight
from .media import MediaError, engine_path, probe, thumbnail
from .schema import JobOutput
from .store import Job, JobStore, write_atomic

POLL_SECONDS = 0.5
KILL_GRACE_SECONDS = 10.0
_TAIL_LINES = 20
_LINE_BREAK = re.compile(rb"[\r\n]+")
make_hub = Hub  # replaced in tests


class JobFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _tree(pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


class Runner:
    def __init__(self, store: JobStore, job: Job) -> None:
        self.store = store
        self.job = job
        self.dir = store.job_dir(job.id)
        self.model = job.request.model_entry()
        self.backend = self.model.resolve_backend()
        self.abort: JobFailed | None = None
        self._engine: subprocess.Popen | None = None
        self._keep_alive: set[int] = set()  # children the watcher must not stop
        self._deadline: float | None = None
        self._last_output = 0.0
        self._peak_gb = 0.0
        self._done = threading.Event()
        self.hub = make_hub(store.root.parent / "video-downloads")
        self._repos: dict[str, Path] = {}

    # ── supervision ────────────────────────────────────────────────────────

    def stop(self, code: str, message: str) -> None:
        if self.abort is None:
            self.abort = JobFailed(code, message)

    def _check_limits(self) -> None:
        if self.store.cancel_requested(self.job.id):
            self.stop("cancelled", "The job was cancelled.")
        engine = self._engine
        if engine is None or engine.poll() is not None:
            return
        now = time.monotonic()
        video = self.model.video
        if self._deadline is not None and now > self._deadline:
            self.stop("timeout", f"Exceeded max_runtime_minutes={video.max_runtime_minutes}.")
        if now - self._last_output > video.stall_timeout_minutes * 60:
            self.stop(
                "stalled",
                f"No engine output for stall_timeout_minutes={video.stall_timeout_minutes}.",
            )

    def _sample_memory(self) -> None:
        if self._engine is None:
            return
        total = 0
        for proc in _tree(self._engine.pid):
            try:
                total += _proc_rss_bytes(proc.pid)
            except psutil.Error:
                pass
        self._peak_gb = max(self._peak_gb, total / 1024**3)

    def _terminate_children(self, sig: int) -> None:
        for proc in psutil.Process().children(recursive=True):
            if proc.pid not in self._keep_alive:
                try:
                    proc.send_signal(sig)
                except psutil.Error:
                    pass
        if self._engine is not None:
            # Also reaches engine grandchildren that were re-parented.
            try:
                os.killpg(self._engine.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def _watch(self) -> None:
        stopping_since: float | None = None
        exited_since: float | None = None
        while not self._done.wait(POLL_SECONDS):
            self._check_limits()
            self._sample_memory()
            now = time.monotonic()
            if self.abort is not None:
                stopping_since = stopping_since or now
                late = now - stopping_since > KILL_GRACE_SECONDS
                self._terminate_children(signal.SIGKILL if late else signal.SIGTERM)
            elif self._engine is not None and self._engine.poll() is not None:
                # The engine is gone but something it started may still hold the
                # output pipe open.
                exited_since = exited_since or now
                if now - exited_since > KILL_GRACE_SECONDS:
                    self._terminate_children(signal.SIGKILL)

    # ── stages ─────────────────────────────────────────────────────────────

    def _stage(self, stage: str) -> None:
        if self.abort is not None:
            raise self.abort
        self.store.update(self.job.id, status="in_progress", stage=stage)

    def _provision(self, log) -> None:
        self._stage("provisioning")
        try:
            for backend in (self.backend, *self.backend.companions_for(self.job.request)):
                ensure_backend_env(backend, log_fh=log)
        except Exception as exc:
            raise self.abort or JobFailed("provisioning_failed", str(exc)) from exc

    def _download(self, log) -> None:
        """Fetch what is missing. Runs before memory is reserved: it can take
        hours and needs none."""
        try:
            needed = self.backend.downloads(self.model, self.job.request)
        except (ValueError, OSError) as exc:
            raise JobFailed("download_failed", str(exc)) from exc
        if any(self.hub.cached(download) is None for download in needed):
            self._stage("downloading")
            try:
                preflight(self.hub, needed)
            except PreflightError as exc:
                raise JobFailed(
                    exc.code if exc.code == "insufficient_disk" else "download_failed",
                    str(exc),
                ) from exc
        for download in needed:
            path = self.hub.cached(download)
            if path is None:
                log.flush()
                result = subprocess.run(
                    self.hub.fetch_argv(download), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
                if self.abort is not None:
                    raise self.abort
                path = self.hub.cached(download)
                if result.returncode != 0 or path is None:
                    raise JobFailed(
                        "download_failed",
                        f"Downloading {download.repo} failed:\n" + self._log_tail(),
                    )
            self._repos[download.repo] = path

    def _log_tail(self) -> str:
        data = (self.dir / "job.log").read_bytes()[-2000:]
        return data.decode(errors="replace")

    def _wait_for_memory(self) -> None:
        self._stage("waiting_memory")
        timeout = self.job.request.memory_wait_timeout_s
        deadline = time.monotonic() + timeout
        while self.store.granted_gb(self.job.id) is None:
            if self.abort is not None:
                raise self.abort
            if time.monotonic() > deadline:
                raise JobFailed(
                    "memory_timeout",
                    f"No memory could be reserved within {timeout:.0f}s "
                    f"(needs {self.model.memory_gb:.0f} GB).",
                )
            time.sleep(POLL_SECONDS)

    def _generate(self, log) -> None:
        self._stage("generating")
        output = self.dir / "output.mp4"
        argv = self.backend.command(
            self.model, self.job.request, self.dir, output, self._repos
        )
        log.write(f"[mlx] engine: {' '.join(argv)}\n")
        log.flush()
        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "PATH": engine_path(os.environ.get("PATH", os.defpath)),
            # Weights were fetched in their own stage; an engine must not start
            # a surprise download while holding the memory reservation.
            "HF_HUB_OFFLINE": "1",
            **self.model.process_env(),
        }
        now = time.monotonic()
        self._last_output = now
        self._deadline = now + self.model.video.max_runtime_minutes * 60
        engine = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True,
            cwd=self.backend.working_dir(self.dir), env=env,
        )
        write_atomic(self.dir / "engine.pgid", str(engine.pid))
        self._engine = engine
        self._sample_memory()
        tail = self._follow(engine, log, self.backend.progress_parser(self.job.request))
        code = engine.wait()
        if self.abort is not None:
            raise self.abort
        if code != 0:
            raise JobFailed(
                "engine_failed",
                f"The engine ended with exit code {code}:\n" + "\n".join(tail),
            )

    def _follow(
        self, engine: subprocess.Popen, log, parse: Callable[[str], float | None]
    ) -> deque[str]:
        """Copy engine output to the log, publishing progress. Returns the tail."""
        tail: deque[str] = deque(maxlen=_TAIL_LINES)
        pending = b""
        published = 0
        while chunk := os.read(engine.stdout.fileno(), 65536):
            self._last_output = time.monotonic()
            log.buffer.write(chunk)
            log.flush()
            *lines, pending = _LINE_BREAK.split(pending + chunk)
            tail.extend(t for line in lines if (t := line.decode(errors="replace").strip()))
            # `pending` is parsed too: progress bars end their update with the
            # next one, not with a newline.
            for line in (*lines, pending):
                percent = parse(line.decode(errors="replace"))
                if percent is None:
                    continue
                value = min(int(percent), 99)  # 100 means the output was verified
                if value > published:
                    published = value
                    self.store.update(self.job.id, progress=value)
        if rest := pending.decode(errors="replace").strip():
            tail.append(rest)
        return tail

    def _finish(self) -> dict:
        """Verify the output; returns its properties."""
        self._stage("postprocessing")
        output = self.dir / "output.mp4"
        try:
            info = probe(output)
        except MediaError as exc:
            raise JobFailed("invalid_output", f"The engine produced no usable video: {exc}") from exc
        thumbnail(output, self.dir / "thumbnail.jpg")
        return {k: v for k, v in asdict(info).items() if k in JobOutput.model_fields}

    # ── entry ──────────────────────────────────────────────────────────────

    def run(self, log) -> None:
        write_atomic(self.dir / "runner.pid", str(os.getpid()))
        awake = hold_awake(os.getpid())
        if awake is not None:
            self._keep_alive.add(awake.pid)
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda *_: self.stop("cancelled", "The job was stopped."))
        watcher = threading.Thread(target=self._watch, daemon=True)
        watcher.start()
        try:
            self._provision(log)
            self._download(log)
            self._wait_for_memory()
            self._generate(log)
            produced = self._finish()
            self.store.update(
                self.job.id, status="completed", progress=100,
                peak_memory_gb=self._peak_gb, output=produced,
            )
        except Exception as exc:
            if isinstance(exc, JobFailed):
                failure = exc
            else:
                traceback.print_exc(file=log)
                failure = self.abort or JobFailed("internal_error", f"{type(exc).__name__}: {exc}")
            log.write(f"[mlx] job failed: {failure.code}: {failure.message}\n")
            self.store.update(
                self.job.id,
                status="failed",
                error={"code": failure.code, "message": failure.message},
                peak_memory_gb=self._peak_gb or None,
            )
        finally:
            self._done.set()
            watcher.join(timeout=5)
            if self._engine is not None and self._engine.poll() is None:
                self._terminate_children(signal.SIGKILL)
            self.store.clear_grant(self.job.id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one video job")
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--lock-fd", type=int, required=True,
                        help="descriptor holding the job lock, inherited from the launcher")
    args = parser.parse_args(argv)
    os.set_inheritable(args.lock_fd, False)  # engines must not keep the job "alive"
    store = JobStore(args.job_dir.parent)
    job = store.get(args.job_dir.name)
    if job is None or job.finished:
        print(f"[mlx] nothing to run in {args.job_dir}", file=sys.stderr)
        return 1
    with (args.job_dir / "job.log").open("a") as log:
        Runner(store, job).run(log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
