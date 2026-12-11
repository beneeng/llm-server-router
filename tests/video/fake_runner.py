"""Runs the real job runner with the fake backend registered (tests only).

argv: <venv dir> <runner args...>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from fake_engine import FakeVideoBackend  # noqa: E402
from fake_hub import FakeHub  # noqa: E402
from mlx_server import manager  # noqa: E402
from mlx_server.backends import BACKENDS  # noqa: E402
from mlx_server.video import runner  # noqa: E402

venvs = Path(sys.argv[1])
manager.VENV_DIR = venvs
backend = FakeVideoBackend()


def _install_into(env: str) -> None:
    """No pip: an env is just an interpreter path."""
    if (venvs / "break-install").exists():
        raise RuntimeError("pip exploded")
    python = venvs / env / "bin" / "python3"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.touch()


def _install(log_fh=None) -> None:
    _install_into(backend.env)


backend.install = _install
BACKENDS[backend.name] = backend

if (venvs / "companion").exists():
    helper = FakeVideoBackend()
    helper.env = "fake-helper"
    helper.install = lambda log_fh=None: _install_into(helper.env)
    backend.companions_for = lambda request: (helper,)

runner.POLL_SECONDS = 0.05
runner.KILL_GRACE_SECONDS = 0.5

def _record_awake(pid: int) -> None:
    """Record the keep-awake request instead of really holding the Mac awake."""
    (venvs / "awake").write_text(str(pid))


runner.hold_awake = _record_awake
runner.make_hub = lambda state_dir: FakeHub(venvs)
if (venvs / "workdir").exists():
    backend.working_dir = lambda job_dir: venvs
repos_file = venvs / "repos"
if repos_file.exists():
    backend.repos = tuple(repos_file.read_text().split())

sys.exit(runner.main(sys.argv[2:]))
