"""Real engines, no weights: every command line we build must get past the
engine's own argument checks and stop only because nothing is downloaded.

Opt-in, because it needs the installed engine envs:

    MLX_VIDEO_ENVS=~/.local/share/mlx/venvs pytest tests/video/test_video_engine_envs.py
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from mlx_server import manager
from mlx_server.backends import BACKENDS
from test_video_mlxgen import LIGHTNING, model, request

_ROOT = os.environ.get("MLX_VIDEO_ENVS")
pytestmark = pytest.mark.skipif(not _ROOT, reason="set MLX_VIDEO_ENVS to run")


@pytest.fixture(autouse=True)
def envs(monkeypatch):
    monkeypatch.setattr(manager, "VENV_DIR", Path(_ROOT).expanduser())


@pytest.fixture
def job_dir(tmp_path) -> Path:
    """A job directory with real, tiny media for every input."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    source = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi"]
    still = [*source, "-i", "testsrc=size=832x480", "-frames:v", "1"]
    for name in ("first_frame.png", "last_frame.png", "mask.png", "ref_0.png", "ref_1.png"):
        subprocess.run([*still, str(inputs / name)], check=True)
    for name in ("source_video.mp4", "control_video.mp4", "mask.mp4"):
        subprocess.run(
            [*source, "-i", "testsrc=size=832x480:rate=16:duration=6", "-pix_fmt", "yuv420p",
             str(inputs / name)], check=True,
        )
    return tmp_path


def _run(argv: list[str], tmp_path: Path) -> str:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "empty-hf")}
    result = subprocess.run(
        argv, capture_output=True, text=True, cwd=tmp_path, env=env, timeout=600,
    )
    assert result.returncode != 0, "there are no weights; it cannot have succeeded"
    return result.stdout + result.stderr


MLXGEN_CASES = {
    "i2v": ("wan-i2v", ("first_frame",), {}),
    "flf2v-lora": ("wan-i2v", ("first_frame", "last_frame"), {
        "negative_prompt": "blurry", "guidance_scale": 1, "num_inference_steps": 4,
        "extra_params": {"guidance_2": 1.0, "flow_shift": 5.0, "solver": "euler"},
    }),
    "t2v": ("wan-t2v", (), {"extra_params": {"low_ram": False}}),
    "v2v-mask": ("wan-t2v", ("source_video", "mask"), {"strength": 0.7}),
    "vace-t2v": ("wan-vace", (), {}),
    "vace-control": ("wan-vace", ("control_video",), {"control_type": "depth"}),
    "vace-v2v": ("wan-vace", ("source_video", "mask"), {
        "refs": 2, "extra_params": {"conditioning_scale": 0.8},
    }),
    "vace-video-mask": ("wan-vace", ("source_video", "mask"), {"mask_file": "mask.mp4"}),
    "bernini-ref": ("bernini-1.3b", (), {"refs": 2}),
    "bernini-v2v": ("bernini-1.3b", ("source_video",), {
        "refs": 1, "extra_params": {"source_guidance": 2.0, "reference_guidance": 4.0},
    }),
}


@pytest.mark.parametrize("case", MLXGEN_CASES)
def test_mlxgen_accepts_our_command_line(case, job_dir):
    family, inputs, fields = MLXGEN_CASES[case]
    video = {}
    if case == "flf2v-lora":
        video = {"loras": {"l": LIGHTNING}, "default_loras": ["l"]}
    m = model(family, **video)
    fields = dict(fields)
    mask_file = fields.pop("mask_file", None)
    job = request(m, inputs, **fields)
    if mask_file:
        job.inputs.mask = f"inputs/{mask_file}"
    # mlx-gen resolves LoRA files before the weights; give it files to find.
    repos = {}
    if video:
        snapshot = job_dir / "snapshot"
        (snapshot / "I2V").mkdir(parents=True)
        for ref in LIGHTNING.values():
            (snapshot / ref.split(":")[1]).write_bytes(b"x")
        repos = {"lightx2v/Wan2.2-Lightning": snapshot}

    output = _run(
        BACKENDS["mlxgen"].command(m, job, job_dir, job_dir / "output.mp4", repos), job_dir
    )

    assert "usage:" not in output, output[-3000:]
    assert "unrecognized arguments" not in output
    assert any(
        hint in output for hint in ("DownloadRequiredError", "download", "not found", "No such file")
    ), output[-3000:]
