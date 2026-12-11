"""Isolated envs of job backends count as ready only after a complete install of
the current pins."""
from __future__ import annotations

import pytest

from mlx_server import manager


@pytest.fixture
def venvs(monkeypatch, tmp_path):
    root = tmp_path / "venvs"
    monkeypatch.setattr(manager, "VENV_DIR", root)
    return root


@pytest.fixture
def installs(monkeypatch, venvs):
    """Replace pip with a recorder that creates the interpreter like a venv would."""
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_provision_env(env, packages, log_fh=None):
        python = venvs / env / "bin" / "python3"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.touch()
        calls.append((env, tuple(packages)))

    monkeypatch.setattr(manager, "provision_env", fake_provision_env)
    return calls


def test_missing_env_is_not_provisioned(fake_backend, venvs):
    assert not fake_backend.is_provisioned()


def test_ensure_installs_once(fake_backend, installs):
    manager.ensure_backend_env(fake_backend)
    manager.ensure_backend_env(fake_backend)
    assert installs == [("fake-video", ("fake-engine==1.0",))]
    assert fake_backend.is_provisioned()


def test_pin_change_reinstalls(fake_backend, installs):
    manager.ensure_backend_env(fake_backend)
    fake_backend.packages = ("fake-engine==2.0",)
    assert not fake_backend.is_provisioned()
    manager.ensure_backend_env(fake_backend)
    assert installs[-1] == ("fake-video", ("fake-engine==2.0",))


def test_failed_install_leaves_env_unprovisioned(fake_backend, venvs, monkeypatch):
    def half_done(env, packages, log_fh=None):
        python = venvs / env / "bin" / "python3"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.touch()
        raise RuntimeError("pip failed")

    monkeypatch.setattr(manager, "provision_env", half_done)
    with pytest.raises(RuntimeError, match="pip failed"):
        manager.ensure_backend_env(fake_backend)
    assert not fake_backend.is_provisioned()


def test_failed_reinstall_drops_the_old_stamp(fake_backend, installs, monkeypatch):
    manager.ensure_backend_env(fake_backend)

    def broken(env, packages, log_fh=None):
        raise RuntimeError("pip failed")

    monkeypatch.setattr(manager, "provision_env", broken)
    with pytest.raises(RuntimeError):
        fake_backend.provision()
    assert not fake_backend.is_provisioned()


def test_server_backends_keep_the_python_exists_rule(venvs):
    """Changing the readiness rule for server backends would silently upgrade
    envs that work today."""
    from mlx_server.backends import BACKENDS

    backend = BACKENDS["mlx-audio"]
    assert not backend.is_provisioned()
    python = venvs / "audio" / "bin" / "python3"
    python.parent.mkdir(parents=True)
    python.touch()
    assert backend.is_provisioned()


def test_mlx_install_goes_through_the_job_backend(fake_backend, installs):
    from typer.testing import CliRunner

    from mlx_server import cli

    result = CliRunner().invoke(cli.app, ["install", "fake-video"])

    assert result.exit_code == 0, result.output
    assert installs == [("fake-video", ("fake-engine==1.0",))]
    assert fake_backend.is_provisioned()


def test_a_companion_env_is_installable(installs, venvs):
    from typer.testing import CliRunner

    from mlx_server.cli import app
    from mlx_server.video.engines.ltx import VOCALS

    result = CliRunner().invoke(app, ["install", "vocals"])

    assert result.exit_code == 0, result.output
    assert installs == [("vocals", VOCALS.packages)]
    assert VOCALS.is_provisioned()  # the stamp was written
