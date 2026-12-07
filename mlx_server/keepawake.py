"""
Keep the Mac awake (display + idle sleep, and thus screen lock) while the
router has a proxied request in flight, plus a short grace period afterward.

macOS's screen lock is driven by the same idle timer as display sleep and
the screensaver (HIDIdleTime). `caffeinate -d -i` holds that timer off for
as long as the assertion process is alive; it does not override an explicit
lock (Cmd+Ctrl+Q) or lid-close sleep, only the idle-timeout-driven lock that
was killing long-running remote/agent sessions (fans don't spin up while
locked, and the M-series core overheats — see CLAUDE.md known bugs).

A request counts from `begin()` to `end()`, however long it is silent: a
non-streaming generation or upscale can run for many minutes without sending a
byte. There is deliberately no time limit, so a hung backend keeps the Mac awake
until its model is stopped. A background thread starts/stops the caffeinate
subprocess, so the Mac reverts to normal lock behavior GRACE_SECONDS after the
last request ended.
"""
from __future__ import annotations

import atexit
import logging
import os
import subprocess
import threading
import time

logger = logging.getLogger("mlx_server.keepawake")

GRACE_SECONDS = 90.0
_POLL_INTERVAL = 5.0

_lock = threading.Lock()
_last_activity = 0.0
_in_flight = 0
_proc: subprocess.Popen | None = None
_thread: threading.Thread | None = None


def begin() -> None:
    """A request started. Every call needs exactly one `end()`."""
    global _in_flight, _last_activity, _thread
    with _lock:
        _in_flight += 1
        _last_activity = time.monotonic()
        if _thread is None:
            _thread = threading.Thread(target=_watch_loop, daemon=True)
            _thread.start()


def end() -> None:
    """A request is finished; the grace period runs from here."""
    global _in_flight, _last_activity
    with _lock:
        _in_flight -= 1
        _last_activity = time.monotonic()


def hold(pid: int) -> subprocess.Popen | None:
    """Keep the Mac awake for as long as process `pid` lives.

    -w <pid>: caffeinate exits on its own once that process is gone, for any
    reason (clean exit, crash, SIGKILL). Without it, a hard kill (e.g.
    manager.py's SIGTERM->SIGKILL escalation) skips atexit and orphans
    caffeinate, which then asserts forever.
    """
    try:
        return subprocess.Popen(["caffeinate", "-d", "-i", "-w", str(pid)])
    except FileNotFoundError:
        logger.warning("keepawake: `caffeinate` binary not found; skipping")
        return None


def _start_assertion() -> None:
    global _proc
    if _proc is not None and _proc.poll() is None:
        return
    _proc = hold(os.getpid())
    if _proc is not None:
        logger.info("keepawake: caffeinate started (pid %d)", _proc.pid)


def _stop_assertion() -> None:
    global _proc
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _proc.kill()
        logger.info("keepawake: caffeinate stopped")
    _proc = None


def _tick() -> None:
    with _lock:
        if _in_flight > 0 or time.monotonic() - _last_activity <= GRACE_SECONDS:
            _start_assertion()
        else:
            _stop_assertion()


def _watch_loop() -> None:
    while True:
        time.sleep(_POLL_INTERVAL)
        _tick()


atexit.register(_stop_assertion)
