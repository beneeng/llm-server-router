"""Stopping a model also stops the processes it started."""
import subprocess
import sys
import time

from mlx_server import manager

_PARENT = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
"""


def test_a_models_child_dies_with_it(tmp_path, monkeypatch):
    parent = subprocess.Popen(
        [sys.executable, "-c", _PARENT], stdout=subprocess.PIPE, text=True, start_new_session=True)
    child = int(parent.stdout.readline())
    pids = {"m": parent.pid}
    monkeypatch.setattr(manager, "_load_pids", lambda: dict(pids))
    monkeypatch.setattr(manager, "_save_pids", lambda _: None)
    # The test is the parent here, so reap it for `_is_alive` to see it gone.
    alive = manager._is_alive
    monkeypatch.setattr(manager, "_is_alive", lambda pid: parent.poll() is None if pid == parent.pid else alive(pid))

    assert manager.stop_process("m")

    deadline = time.time() + 5
    while alive(child) and time.time() < deadline:
        time.sleep(0.05)
    assert not alive(child)
