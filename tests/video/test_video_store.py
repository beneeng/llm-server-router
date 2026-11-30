"""The job store: one directory per job, atomic state, lock-based liveness."""
from __future__ import annotations

import os
import time

import pytest

from mlx_server.video.store import IllegalTransition


def test_empty_store_lists_nothing(store):
    assert store.list() == []
    assert store.get("video_" + "0" * 32) is None


def test_created_job_is_queued_and_round_trips(store, new_job):
    job = new_job(seed=7)

    loaded = store.get(job.id)

    assert loaded.request.prompt == "a red fox"
    assert loaded.request.seed == 7
    assert loaded.request.snapshot["name"] == "vid"
    assert (loaded.state.status, loaded.state.stage, loaded.state.progress) == ("queued", None, 0)
    assert loaded.state.completed_at is None
    assert job.id.startswith("video_")


def test_jobs_are_listed_oldest_first(store, new_job):
    ids = []
    for _ in range(3):
        ids.append(new_job().id)
        time.sleep(0.01)
    assert [j.id for j in store.list()] == ids


def test_half_written_job_directories_are_ignored(store, new_job):
    job = new_job()
    (store.root / ".tmp-whatever").mkdir()
    (store.root / ("video_" + "f" * 32)).mkdir()  # no request.json
    assert [j.id for j in store.list()] == [job.id]


@pytest.mark.parametrize("bad", ["../etc", "video_..", "video_" + "g" * 32, "", "video_1"])
def test_ids_that_are_not_job_ids_never_touch_the_filesystem(store, bad):
    assert store.get(bad) is None


def test_state_moves_forward(store, new_job):
    job = new_job()
    store.update(job.id, status="in_progress", stage="generating")
    store.update(job.id, progress=50)
    store.update(job.id, status="completed", stage=None, progress=100)
    assert store.get(job.id).state.status == "completed"


@pytest.mark.parametrize("path", [
    ["completed"],
    ["failed", "in_progress"],
    ["in_progress", "queued"],
    ["in_progress", "completed", "failed"],
])
def test_illegal_transitions_are_refused(store, new_job, path):
    job = new_job()
    for status in path[:-1]:
        store.update(job.id, status=status)
    with pytest.raises(IllegalTransition):
        store.update(job.id, status=path[-1])


def test_finished_jobs_are_immutable(store, new_job):
    job = new_job()
    store.update(job.id, status="failed")
    with pytest.raises(IllegalTransition):
        store.update(job.id, progress=10)


def test_lock_marks_a_job_as_running_until_released(store, new_job):
    job = new_job()
    assert not store.is_running(job.id)

    fd = store.try_lock(job.id)
    assert fd is not None
    assert store.is_running(job.id)
    assert store.try_lock(job.id) is None

    os.close(fd)
    assert not store.is_running(job.id)


def test_cancel_and_grant_markers(store, new_job):
    job = new_job()
    assert not store.cancel_requested(job.id)
    assert store.granted_gb(job.id) is None

    store.request_cancel(job.id)
    store.grant_memory(job.id, 42.5)

    assert store.cancel_requested(job.id)
    assert store.granted_gb(job.id) == 42.5


def test_delete_removes_the_job(store, new_job):
    job = new_job()
    store.delete(job.id)
    assert store.get(job.id) is None
    assert not store.job_dir(job.id).exists()


def test_running_job_cannot_be_deleted(store, new_job):
    job = new_job()
    fd = store.try_lock(job.id)
    try:
        with pytest.raises(RuntimeError, match="running"):
            store.delete(job.id)
    finally:
        os.close(fd)


def test_uploaded_inputs_move_into_the_job(store, new_job, tmp_path):
    upload = tmp_path / "start.png"
    upload.write_bytes(b"png")

    job = new_job(inputs={"first_frame": upload})

    stored = store.job_dir(job.id) / job.request.inputs.first_frame
    assert stored.read_bytes() == b"png"
    assert not upload.exists()
