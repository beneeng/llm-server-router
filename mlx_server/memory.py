from __future__ import annotations

import asyncio
import ctypes
import ctypes.util
import json
import logging
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import psutil

from .config import ServerConfig
from .manager import _is_alive, _load_pids, _port_bound, start_model, stop_process

log = logging.getLogger(__name__)

_STARTUP_GRACE_SECONDS = 60.0

# macOS kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical. The kernel's
# own verdict that the machine is short of memory, which the "available" figure is not
# (it counts inactive pages, so it read 43 GB while the swap was 95 % full).
_PRESSURE_WARN = 2
# Pressure alone stops at most this many models per request: the level lags behind a
# stop by seconds, so looping until it drops would take every idle model down.
_PRESSURE_EVICTIONS_PER_CALL = 1
# Background watch: look every INTERVAL seconds, act after SUSTAINED consecutive warnings,
# then wait COOLDOWN before the next stop so the level can settle.
_WATCH_INTERVAL_SECONDS = 15.0
_WATCH_SUSTAINED = 2
_WATCH_COOLDOWN_SECONDS = 60.0
# A model that started this recently explains the pressure itself.
_WATCH_START_GRACE_SECONDS = 90.0


@dataclass(frozen=True)
class Reservation:
    """Memory held by a running video job (see mlx_server/video/reservations.py).

    A job grows into its grant over minutes, so the grant counts from the start:
    whatever it has not allocated yet is not available to anyone else.
    """

    job_id: str
    model: str
    granted_gb: float
    footprint_gb: float

    @property
    def effective_gb(self) -> float:
        return max(self.granted_gb, self.footprint_gb)

    @property
    def unclaimed_gb(self) -> float:
        return max(self.granted_gb - self.footprint_gb, 0.0)


def _proc_rss_bytes(pid: int) -> int:
    """Return physical memory footprint for a process.

    On macOS uses proc_pid_rusage(RUSAGE_INFO_V4) to read ri_phys_footprint,
    which includes Metal/unified memory allocations — the same value Activity
    Monitor displays. Falls back to psutil rss on any error or non-macOS.
    """
    if sys.platform == "darwin":
        try:
            _lib = ctypes.CDLL(
                ctypes.util.find_library("System") or "/usr/lib/libSystem.B.dylib"
            )
            # Use a 4 KB scratch buffer so the call is safe regardless of the
            # exact rusage_info_vN size on this OS version.
            buf = ctypes.create_string_buffer(4096)
            RUSAGE_INFO_V4 = 4
            if _lib.proc_pid_rusage(pid, RUSAGE_INFO_V4, buf) == 0:
                # ri_phys_footprint is the 9th field: 16-byte uuid + 7×uint64 = offset 72
                import struct as _struct
                return _struct.unpack_from("<Q", buf, 72)[0]
        except Exception:
            pass
    return psutil.Process(pid).memory_info().rss


def _pid_rss_gb(pid: int) -> float:
    try:
        return _proc_rss_bytes(pid) / (1024 ** 3)
    except psutil.Error:
        return 0.0


def _available_memory_gb() -> float:
    return psutil.virtual_memory().available / (1024 ** 3)


def _pressure_level() -> int:
    """The kernel's memory pressure level (1 normal, 2 warning, 4 critical); 1 if unknown."""
    if sys.platform != "darwin":
        return 1
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "/usr/lib/libc.dylib")
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(value),
                             ctypes.byref(size), None, ctypes.c_size_t(0)) == 0:
            return int(value.value)
    except Exception:
        pass
    return 1


def _process_started(pid: int | None) -> float:
    """When the process started (epoch seconds); 0 if it cannot be read."""
    try:
        return psutil.Process(pid).create_time() if pid else 0.0
    except psutil.Error:
        return 0.0


def _total_model_rss_gb(cfg: ServerConfig) -> float:
    pids = _load_pids()
    total = 0
    for model in cfg.models:
        pid = pids.get(model.name)
        if pid and _is_alive(pid):
            try:
                total += _proc_rss_bytes(pid)
            except psutil.NoSuchProcess:
                pass
    return total / (1024 ** 3)


class MemoryManager:
    def __init__(
        self,
        cfg: ServerConfig,
        reservations: Callable[[], list[Reservation]] = lambda: [],
        state_file: Path | None = None,
    ) -> None:
        self._cfg = cfg
        # Video jobs holding memory. They are never evicted: every decision
        # below has to fit around them.
        self._reservations = reservations
        self._lru: OrderedDict[str, float] = OrderedDict()
        self._started_at: dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._inflight: dict[str, int] = {}
        self._idle_events: dict[str, asyncio.Event] = {}
        # Called with the model name right before it is force-stopped, so
        # per-request metrics still held in the backend can be collected.
        # Best effort: a failing hook must never block an eviction.
        self.before_stop: Callable[[str], None] | None = None
        # Last use per model as epoch seconds, kept across router restarts: without it
        # a restart forgets who was used last and the config order decides who is stopped.
        self._state_file = state_file
        self._saved_at = 0.0
        self._load_last_use()

    def _load_last_use(self) -> None:
        if self._state_file is None:
            return
        try:
            saved = json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(saved, dict):
            return
        now_wall, now_mono = time.time(), time.monotonic()
        known = {m.name for m in self._cfg.models}
        times = {n: float(t) for n, t in saved.items()
                 if n in known and isinstance(t, (int, float)) and t <= now_wall}
        for name in sorted(times, key=times.get):  # oldest first = least recently used
            self._lru[name] = now_mono - (now_wall - times[name])

    def _save_last_use(self, force: bool = False) -> None:
        """Write the use times; at most once per second, never allowed to fail a request."""
        if self._state_file is None:
            return
        now = time.monotonic()
        if not force and now - self._saved_at < 1.0:
            return
        self._saved_at = now
        wall = time.time()
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({n: wall - (now - t) for n, t in self._lru.items()}))
            tmp.replace(self._state_file)
        except OSError:
            log.warning("Could not save the model use times to %s", self._state_file)

    async def ensure_model_ready(self, model_name: str) -> None:
        async with self._lock:
            self._touch(model_name)

            model_cfg = self._cfg.model_by_name(model_name)
            pids = _load_pids()
            pid = pids.get(model_name)
            already_running = bool(pid and _is_alive(pid))

            # How much additional RAM will loading this model consume?
            # Use the annotated memory_gb hint; fall back to 0 (conservative —
            # means we only evict based on current usage, not projected).
            projected_gb = 0.0 if already_running else (model_cfg.memory_gb or 0.0)

            # A running video job cannot be stopped. If the model would not fit
            # next to it even with every model gone that may be stopped, refuse
            # before stopping any of them for nothing.
            if not already_running and self._reservations():
                loop = asyncio.get_running_loop()
                reclaimable = 0.0
                if model_cfg.may_evict:
                    reclaimable = await loop.run_in_executor(
                        None, self._reclaimable_gb, model_name, True
                    )
                await self._require_room_next_to_jobs(model_name, projected_gb, reclaimable)

            # Evict BEFORE starting the model.  Previously this ran after
            # _ensure_running, which meant the new model was already mid-load
            # (and had claimed its RAM) before eviction fired.
            if model_cfg.may_evict:
                await self._enforce_memory_cap(model_name, projected_additional_gb=projected_gb)

            # Eviction gives up quietly when nothing is left to stop. A running
            # video job cannot be stopped, so check explicitly that the model
            # fits next to it.
            # Asked again: eviction releases the lock while it waits, and a job
            # may have been granted memory meanwhile.
            if not already_running and self._reservations():
                await self._require_room_next_to_jobs(model_name, projected_gb)

            if not model_cfg.may_evict and not already_running:
                await self._require_room_under_cap(model_name, projected_gb)

            # Check free-memory floor BEFORE starting.  This is the last line of
            # defence against swap/OOM when eviction couldn't free enough room
            # (e.g. all other models are protected or within the grace window).
            if not already_running:
                loop = asyncio.get_running_loop()
                available = await loop.run_in_executor(None, _available_memory_gb)
                available -= sum(j.unclaimed_gb for j in self._reservations())
                needed = projected_gb or 0.0
                if available - needed < self._cfg.min_free_memory_gb:
                    raise RuntimeError(
                        f"Not enough free memory to start '{model_name}': "
                        f"{available:.1f} GB available, need {needed:.1f} GB + "
                        f"{self._cfg.min_free_memory_gb:.1f} GB headroom. "
                        "To free memory: stop other models (`mlx stop`), quit "
                        "memory-heavy apps, or purge the file cache "
                        "(`sudo purge`) and retry."
                        + (
                            ""
                            if model_cfg.may_evict
                            else " The model has may_evict: false, so no other model is stopped for it."
                        )
                    )

            await self._ensure_running(model_name)

    async def _require_room_under_cap(self, name: str, projected_gb: float) -> None:
        """Cap check for a `may_evict: false` model, which cannot make room itself."""
        cap = self._cfg.max_total_memory_gb
        if cap is None:
            return
        loop = asyncio.get_running_loop()
        total_gb = await loop.run_in_executor(None, _total_model_rss_gb, self._cfg)
        total_gb += sum(j.effective_gb for j in self._reservations())
        if total_gb + projected_gb > cap:
            raise RuntimeError(
                f"Not enough room to start '{name}': {total_gb:.1f} GB used by models, "
                f"need {projected_gb:.1f} GB, cap is {cap:.1f} GB. The model has "
                "may_evict: false, so no other model is stopped for it."
            )

    async def _usage(self) -> tuple[float, float]:
        """(GB used by models and jobs, GB really still available)."""
        loop = asyncio.get_running_loop()
        total_gb = await loop.run_in_executor(None, _total_model_rss_gb, self._cfg)
        available_gb = await loop.run_in_executor(None, _available_memory_gb)
        jobs = self._reservations()
        return (
            total_gb + sum(j.effective_gb for j in jobs),
            available_gb - sum(j.unclaimed_gb for j in jobs),
        )

    def _fits(self, total_gb: float, available_gb: float, additional_gb: float) -> bool:
        cap = self._cfg.max_total_memory_gb
        if cap is not None and total_gb + additional_gb > cap:
            return False
        floor = self._cfg.min_free_memory_gb
        return floor <= 0 or available_gb - additional_gb >= floor

    async def _require_room_next_to_jobs(
        self, name: str, projected_gb: float, reclaimable_gb: float = 0.0
    ) -> None:
        total_gb, available_gb = await self._usage()
        if self._fits(total_gb - reclaimable_gb, available_gb + reclaimable_gb, projected_gb):
            return
        held = ", ".join(
            f"video job {j.job_id} ({j.model}) holding {j.effective_gb:.0f} GB"
            for j in self._reservations()
        )
        raise RuntimeError(
            f"Not enough memory to start '{name}' ({projected_gb:.0f} GB) next to a running "
            f"{held}. Wait for it to finish or cancel it (DELETE /v1/videos/<id>)."
        )

    async def try_reserve(self, gb: float, grant: Callable[[float], None]) -> bool:
        """Make room for a video job and call `grant(gb)` if it now fits.

        Only idle, unprotected models past their startup grace are stopped. A
        busy one is never interrupted for a job: the caller asks again later.
        If stopping all of those would still not be enough, none is stopped.
        """
        async with self._lock:
            while True:
                total_gb, available_gb = await self._usage()
                if self._fits(total_gb, available_gb, gb):
                    grant(gb)
                    return True
                victim = self._pick_lru_victim(skip="")
                if victim is None:
                    return False
                loop = asyncio.get_running_loop()
                reclaimable = await loop.run_in_executor(None, self._reclaimable_gb)
                if not self._fits(total_gb - reclaimable, available_gb + reclaimable, gb):
                    return False
                log.info("Evicting '%s' to make room for a video job (%.0f GB)", victim, gb)
                await self._stop_victim(victim)

    def _reclaimable_gb(self, skip: str = "", busy_ok: bool = False) -> float:
        """Memory held by all models that may currently be stopped."""
        pids = _load_pids()
        return sum(_pid_rss_gb(pids[name]) for name in self._evictable(skip, busy_ok))

    async def _stop_victim(self, victim: str) -> None:
        loop = asyncio.get_running_loop()
        if self.before_stop is not None:
            try:
                await loop.run_in_executor(None, self.before_stop, victim)
            except Exception:
                log.exception("before_stop hook failed for '%s'", victim)
        await loop.run_in_executor(None, stop_process, victim)
        self._lru.pop(victim, None)
        self._started_at.pop(victim, None)
        self._inflight.pop(victim, None)
        self._idle_events.pop(victim, None)

    def _touch(self, name: str) -> None:
        self._lru[name] = time.monotonic()
        self._lru.move_to_end(name)
        self._save_last_use()

    def _idle_event(self, name: str) -> asyncio.Event:
        ev = self._idle_events.get(name)
        if ev is None:
            ev = asyncio.Event()
            ev.set()  # idle by default
            self._idle_events[name] = ev
        return ev

    def mark_busy(self, name: str) -> None:
        """Record that a request is now being handled by `name`'s backend."""
        self._inflight[name] = self._inflight.get(name, 0) + 1
        self._idle_event(name).clear()

    def mark_idle(self, name: str) -> None:
        """Record that a request handled by `name`'s backend has finished."""
        n = max(self._inflight.get(name, 0) - 1, 0)
        self._inflight[name] = n
        if n == 0:
            self._idle_event(name).set()

    async def _ensure_running(self, name: str) -> None:
        pids = _load_pids()
        pid = pids.get(name)
        if pid and _is_alive(pid):
            return

        model_cfg = self._cfg.model_by_name(name)
        if model_cfg is None:
            return

        log.info("Starting model '%s' on demand", name)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, start_model, model_cfg)
        self._started_at[name] = time.monotonic()

        if not await self._async_wait_for_port(model_cfg.port, timeout=120.0):
            raise RuntimeError(f"Model '{name}' did not become ready within 120s")

    async def _enforce_memory_cap(
        self,
        requesting_model: str,
        projected_additional_gb: float = 0.0,
    ) -> None:
        loop = asyncio.get_running_loop()
        pressure_evictions = 0

        while True:
            total_gb, available_gb = await self._usage()

            over_cap = (
                self._cfg.max_total_memory_gb is not None
                and total_gb + projected_additional_gb > self._cfg.max_total_memory_gb
            )
            under_floor = (
                available_gb - projected_additional_gb < self._cfg.min_free_memory_gb
            )

            # The kernel says the machine is short of memory although the sums above
            # still fit (page cache, other apps, KV caches that grew after the start).
            under_pressure = (
                pressure_evictions < _PRESSURE_EVICTIONS_PER_CALL
                and await loop.run_in_executor(None, _pressure_level) >= _PRESSURE_WARN
            )
            budget_hit = over_cap or under_floor

            if not budget_hit and not under_pressure:
                break

            victim = self._pick_lru_victim(requesting_model)
            if victim is None and not budget_hit:
                # Pressure alone is no reason to hold a request back for a busy model.
                break
            if victim is None:
                # No idle candidate — fall back to the LRU busy one and wait for
                # it to finish its in-flight request(s) before killing it.
                victim = self._pick_lru_victim(requesting_model, busy_ok=True)
                if victim is None:
                    log.warning(
                        "Memory pressure (%.1f GB used + %.1f GB projected, %.1f GB free) "
                        "but no evictable model found",
                        total_gb,
                        projected_additional_gb,
                        available_gb,
                    )
                    break

                log.info(
                    "Waiting for '%s' to finish in-flight request(s) before evicting "
                    "(up to %.0fs)",
                    victim,
                    self._cfg.evict_wait_timeout_seconds,
                )
                idle_event = self._idle_event(victim)
                # Release the lock while waiting so unrelated requests (including
                # ones for already-running models) aren't blocked for the duration.
                self._lock.release()
                timed_out = False
                try:
                    await asyncio.wait_for(
                        idle_event.wait(), timeout=self._cfg.evict_wait_timeout_seconds
                    )
                except asyncio.TimeoutError:
                    timed_out = True
                    log.warning(
                        "Timed out waiting for '%s' to go idle; force-stopping anyway",
                        victim,
                    )
                finally:
                    await self._lock.acquire()

                if not timed_out:
                    # It went idle — but state may have changed (a new request
                    # could have grabbed it again, another model may now be a
                    # better candidate, or pressure may already be resolved).
                    # Re-evaluate from scratch rather than assuming `victim`
                    # is still the right (or even still evictable) choice.
                    continue
                # Timed out: fall through and force-stop `victim` below, exactly
                # like the immediate-idle-victim path.

            log.info(
                "Evicting '%s' (LRU, %s) — used=%.1f GB projected=%.1f GB free=%.1f GB cap=%s",
                victim,
                "budget" if budget_hit else "memory pressure",
                total_gb,
                projected_additional_gb,
                available_gb,
                f"{self._cfg.max_total_memory_gb:.1f} GB" if self._cfg.max_total_memory_gb else "none",
            )
            await self._stop_victim(victim)
            if not budget_hit:
                pressure_evictions += 1

    async def relieve_pressure_once(self) -> str | None:
        """Stop the least recently used idle model if the kernel reports memory pressure.

        For the background watch: the checks in ensure_model_ready only run when a
        request arrives, but the machine can become unusable between requests (an
        idle model gets compressed and swapped, other apps grow). Only an idle model
        is stopped, never a busy one or one that is still starting. Returns its name.
        """
        loop = asyncio.get_running_loop()
        if await loop.run_in_executor(None, _pressure_level) < _PRESSURE_WARN:
            return None
        async with self._lock:
            now = time.monotonic()
            if any(now - t < _WATCH_START_GRACE_SECONDS for t in self._started_at.values()):
                return None  # a model that just started explains the pressure
            if await loop.run_in_executor(None, _pressure_level) < _PRESSURE_WARN:
                return None  # gone while we waited for the lock
            victim = self._pick_lru_victim(skip="")
            if victim is None:
                log.warning("Memory pressure but no idle model to stop")
                return None
            swap_gb = psutil.swap_memory().used / (1024 ** 3)
            log.warning("Memory pressure: stopping idle model '%s' (swap used %.1f GB)", victim, swap_gb)
            await self._stop_victim(victim)
            return victim

    async def watch_pressure(self) -> None:
        """Run relieve_pressure_once while the pressure lasts (a background task)."""
        warnings = 0
        while True:
            await asyncio.sleep(_WATCH_INTERVAL_SECONDS)
            try:
                loop = asyncio.get_running_loop()
                level = await loop.run_in_executor(None, _pressure_level)
                warnings = warnings + 1 if level >= _PRESSURE_WARN else 0
                if warnings >= _WATCH_SUSTAINED and await self.relieve_pressure_once():
                    warnings = 0
                    await asyncio.sleep(_WATCH_COOLDOWN_SECONDS)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Memory pressure watch failed")

    def _evictable(self, skip: str = "", busy_ok: bool = False) -> Iterator[str]:
        """Running models that may be stopped, least recently used first."""
        pids = _load_pids()
        now = time.monotonic()
        # `_lru` only knows models that were requested through this router
        # process. A model started with `mlx start --model X`, or left running
        # across a router restart, has no entry. It must still be evictable, and
        # having no recorded use it counts as older than every tracked model.
        # Among those the oldest process goes first (not the config order, which would
        # stop whichever model is listed first, however recently it was used).
        untracked = sorted(
            (m.name for m in self._cfg.models if m.name not in self._lru),
            key=lambda n: _process_started(pids.get(n)),
        )
        for name in [*untracked, *self._lru]:  # leftmost = least recently used
            if name == skip:
                continue
            model_cfg = self._cfg.model_by_name(name)
            if model_cfg is None or model_cfg.protected:
                continue
            if now - self._started_at.get(name, 0) < _STARTUP_GRACE_SECONDS:
                continue
            if not busy_ok and self._inflight.get(name, 0) > 0:
                continue
            pid = pids.get(name)
            if pid and _is_alive(pid):
                yield name

    def _pick_lru_victim(self, skip: str, busy_ok: bool = False) -> str | None:
        return next(self._evictable(skip, busy_ok), None)

    def memory_report(self) -> list[dict]:
        pids = _load_pids()
        rows = []
        total_bytes = 0
        job_gb: dict[str, float] = {}
        for job in self._reservations():
            job_gb[job.model] = job_gb.get(job.model, 0.0) + job.footprint_gb
        for model in self._cfg.models:
            pid = pids.get(model.name)
            alive = bool(pid and _is_alive(pid))
            rss_gb = 0.0
            if alive and pid:
                try:
                    rss_bytes = _proc_rss_bytes(pid)
                    rss_gb = rss_bytes / (1024 ** 3)
                    total_bytes += rss_bytes
                except psutil.NoSuchProcess:
                    alive = False
            if model.name in job_gb:  # a video model "runs" while a job does
                alive, rss_gb = True, job_gb[model.name]
                total_bytes += int(rss_gb * 1024 ** 3)
            rows.append({
                "name": model.name,
                "pid": pid,
                "alive": alive,
                "rss_gb": rss_gb,
                "protected": model.protected,
                "last_used": self._lru.get(model.name),
            })
        rows.append({
            "name": "__total__",
            "rss_gb": total_bytes / (1024 ** 3),
            "cap_gb": self._cfg.max_total_memory_gb,
            "free_gb": _available_memory_gb(),
            "pressure_level": _pressure_level(),
            "swap_used_gb": psutil.swap_memory().used / (1024 ** 3),
        })
        return rows

    @staticmethod
    async def _async_wait_for_port(port: int, timeout: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _port_bound(port):
                return True
            await asyncio.sleep(0.5)
        return False