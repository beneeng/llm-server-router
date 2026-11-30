"""Finished video jobs are deleted `video_ttl_hours` after they ended."""
from __future__ import annotations

import logging
import shutil
import time

from .store import JobStore

logger = logging.getLogger("mlx_server.video")

# A staging or upload directory this old belongs to a process that is gone.
_STALE_TMP_SECONDS = 86400


def _size(job_dir) -> int:
    return sum(p.stat().st_size for p in job_dir.rglob("*") if p.is_file())


def sweep(store: JobStore, ttl_seconds: float, dry_run: bool = False) -> tuple[int, int]:
    """Returns (jobs removed, bytes freed)."""
    now = time.time()
    removed = freed = 0
    for job in store.list():
        if not job.finished or (job.state.completed_at or now) > now - ttl_seconds:
            continue
        try:
            size = _size(store.job_dir(job.id))
            if not dry_run:
                store.delete(job.id)
        except (OSError, RuntimeError):  # deleted concurrently, or still locked
            continue
        removed += 1
        freed += size
    if not dry_run and store.root.exists():
        for stale in store.root.glob(".tmp-*"):
            try:
                if stale.stat().st_mtime < now - _STALE_TMP_SECONDS:
                    shutil.rmtree(stale, ignore_errors=True)
            except OSError:
                continue
    if removed and not dry_run:
        logger.info("removed %d expired video job(s), %.2f GB", removed, freed / 1e9)
    return removed, freed
