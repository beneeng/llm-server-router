"""What running video jobs hold in memory, read from the job store.

Derived from disk, so the router (also after a restart) and the CLI agree.
"""
from __future__ import annotations

import psutil

from ..memory import Reservation, _proc_rss_bytes
from .store import Job, JobStore


def _footprint_gb(store: JobStore, job: Job) -> float:
    """Physical footprint of the runner and everything it started."""
    try:
        root = psutil.Process(int((store.job_dir(job.id) / "runner.pid").read_text()))
        processes = [root, *root.children(recursive=True)]
    except (OSError, ValueError, psutil.Error):
        return 0.0
    total = 0
    for proc in processes:
        try:
            total += _proc_rss_bytes(proc.pid)
        except psutil.Error:
            continue
    return total / 1024**3


def job_reservations(store: JobStore) -> list[Reservation]:
    """Called on every proxied request, so job records are read only for the
    (at most one) job that has a grant and a live runner."""
    found = []
    for job_id in store.ids():
        granted = store.granted_gb(job_id)
        if granted is None or not store.is_running(job_id):
            continue
        job = store.get(job_id)
        if job is None or job.finished:
            continue
        found.append(Reservation(job.id, job.request.model, granted, _footprint_gb(store, job)))
    return found
