"""Wires the job store and scheduler into the router and the CLI."""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from .. import manager
from .downloads import Hub
from .retention import sweep
from .scheduler import Scheduler
from .store import JobStore

if TYPE_CHECKING:
    from ..memory import MemoryManager

logger = logging.getLogger("mlx_server.video")

LOOP_SECONDS = 2.0
_SWEEP_SECONDS = 3600.0


def default_store() -> JobStore:
    return JobStore(manager.STATE_DIR / "videos")


def default_scheduler() -> Scheduler:
    return Scheduler(default_store())


def default_hub() -> Hub:
    return Hub(manager.STATE_DIR / "video-downloads")


async def run_scheduler(
    scheduler: Scheduler, memory: "MemoryManager", ttl_seconds: float | None = None
) -> None:
    """The router's job loop: advance the queue, grant memory, expire old jobs."""
    loop = asyncio.get_running_loop()
    next_sweep = 0.0
    while True:
        try:
            if ttl_seconds is not None and loop.time() >= next_sweep:
                next_sweep = loop.time() + _SWEEP_SECONDS
                await loop.run_in_executor(None, sweep, scheduler.store, ttl_seconds)
            await loop.run_in_executor(None, scheduler.tick)
            job = scheduler.waiting_for_memory()
            if job is not None:
                await memory.try_reserve(
                    job.request.model_entry().memory_gb,
                    lambda gb, job_id=job.id: scheduler.store.grant_memory(job_id, gb),
                )
        except Exception:
            logger.exception("video scheduler round failed")
        await asyncio.sleep(LOOP_SECONDS)
