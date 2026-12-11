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

from conftest import clip
from mlx_server import manager
from mlx_server.backends import BACKENDS
import test_video_bernini as bernini
import test_video_h3 as h3
import test_video_ltx as ltx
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
    still = [*source, "-i", "testsrc=size=768x448", "-frames:v", "1"]
    for name in ("first_frame.png", "last_frame.png", "mask.png", "ref_0.png", "ref_1.png"):
        subprocess.run([*still, str(inputs / name)], check=True)
    for name in ("source_video.mp4", "control_video.mp4", "mask.mp4"):
        subprocess.run(
            [*source, "-i", "testsrc=size=768x448:rate=24:duration=6", "-pix_fmt", "yuv420p",
             str(inputs / name)], check=True,
        )
    subprocess.run(
        [*source, "-i", "sine=duration=6", str(inputs / "audio.wav")], check=True,
    )
    return tmp_path


def _run(argv: list[str], tmp_path: Path) -> tuple[str, str]:
    """(whole output, last line of it) of a run that has to fail."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "empty-hf")}
    result = subprocess.run(
        argv, capture_output=True, text=True, cwd=tmp_path, env=env, timeout=600,
    )
    assert result.returncode != 0, "there are no weights; it cannot have succeeded"
    output = result.stdout + result.stderr
    lines = [l for l in output.splitlines() if l.strip() and not l.startswith("{")]
    return output, lines[-1] if lines else ""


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

    output, _ = _run(
        BACKENDS["mlxgen"].command(m, job, job_dir, job_dir / "output.mp4", repos), job_dir
    )

    assert "usage:" not in output, output[-3000:]
    # The engine got as far as looking for the weights.
    assert f"mlxgen download --model {m.source}" in output, output[-3000:]


# ── ltx ────────────────────────────────────────────────────────────────────

LTX_CASES = {
    "t2v": ((), {}),
    "t2v-high": ((), {
        "negative_prompt": "blur", "guidance_scale": 3.0, "num_inference_steps": 20,
        "extra_params": {"quality": "high", "stage2_steps": 3},
    }),
    "i2v-lora": (("first_frame",), {"lora": '{"name": "style"}', "num_inference_steps": 8}),
    "flf2v": (("first_frame", "last_frame"), {}),
    "flf2v-high": (("first_frame", "last_frame"), {"extra_params": {"quality": "high"}}),
    "control-layout": (("control_video", "first_frame"), {"control_type": "layout"}),
    "control-depth": (("control_video",), {"control_type": "depth", "strength": 0.8}),
    "control-upsample": (("control_video",), {
        "control_type": "depth", "extra_params": {"topology": "upsample-only", "low_ram": False},
    }),
    "v2v": (("source_video",), {"lora": '{"name": "style"}'}),
    "retake": (("source_video",), {
        "mode": "retake", "extra_params": {"start_seconds": 1.0, "end_seconds": 2.0},
    }),
    "retake-high": (("source_video",), {
        "mode": "retake", "guidance_scale": 3.0, "num_inference_steps": 10,
        "extra_params": {"start_seconds": 1.0, "end_seconds": 2.0, "quality": "high"},
    }),
    "extend": (("source_video",), {"mode": "extend", "extra_params": {"extend_seconds": 1.0}}),
    "extend-before": (("source_video",), {
        "mode": "extend",
        "extra_params": {"extend_seconds": 1.0, "direction": "before", "quality": "high"},
    }),
    "a2v": (("audio",), {"mode": "a2v", "extra_params": {"audio_start_seconds": 1.0}}),
    "a2v-image": (("audio", "first_frame"), {"mode": "a2v", "num_inference_steps": 8}),
    "a2v-high": (("audio", "first_frame"), {
        "mode": "a2v", "negative_prompt": "blur", "guidance_scale": 3.0,
        "num_inference_steps": 20,
        "extra_params": {"quality": "high", "stage2_steps": 3},
    }),
}


@pytest.mark.parametrize("case", LTX_CASES)
def test_ltx_accepts_our_command_line(case, job_dir):
    inputs, fields = LTX_CASES[case]
    job = ltx.request(inputs, **dict(fields))
    pack = job_dir / "pack"
    pack.mkdir()
    # What marks a pack as LTX-2.5 with its own text encoder; without these the
    # engine assumes 2.3 and looks for a separate encoder online. All of them are
    # among the files we download.
    (pack / "embedded_config.json").write_text('{"transformer": {"ff_bias": false}}')
    (pack / "text_encoder_config.json").write_text("{}")
    (pack / "text_encoder.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    repos = {ltx.REPO: pack}
    for name, spec in ltx.LORAS.items():
        repo, filename = spec["path"].split(":")
        directory = job_dir / "loras" / name
        directory.mkdir(parents=True)
        (directory / filename).write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")  # empty safetensors
        repos[repo] = directory

    output, last = _run(
        BACKENDS["ltx"].command(job.model_entry(), job, job_dir, job_dir / "output.mp4", repos),
        job_dir,
    )

    assert "usage:" not in output, output[-3000:]
    # The engine got as far as reading the (hollow) pack: either its tokenizer
    # files or its weights are what it cannot load.
    assert str(pack) in last or "slow tokenizer" in last, output[-3000:]


def test_vocals_wrapper_reaches_the_weights(job_dir):
    """The real `vocals` env imports the separator and asks for its weights."""
    job = ltx.request(("audio",), mode="a2v", extra_params={"separate_voice": True})
    separator = job_dir / "separator"
    separator.mkdir()
    repos = {ltx.REPO: job_dir / "pack", ltx.SEPARATOR: separator}

    output, last = _run(
        BACKENDS["ltx"].command(job.model_entry(), job, job_dir, job_dir / "output.mp4", repos),
        job_dir,
    )

    assert "usage:" not in output, output[-3000:]
    assert "model.safetensors" in output, output[-3000:]


# ── bernini ────────────────────────────────────────────────────────────────

BERNINI_CASES = {
    "ref2v": ((), {"refs": 2, "negative_prompt": "blur", "extra_params": {"eta": 0.4}}),
    "v2v": (("source_video",), {"num_inference_steps": 8}),
    "rv2v": (("source_video",), {"refs": 1, "extra_params": {"omega_video": 2.0}}),
}


@pytest.mark.parametrize("case", BERNINI_CASES)
def test_bernini_wrapper_reaches_the_weights(case, job_dir):
    inputs, fields = BERNINI_CASES[case]
    job = bernini.request(inputs, **dict(fields))
    pack = job_dir / "pack"
    pack.mkdir()
    repos = {bernini.REPO: pack, "google/umt5-xxl": job_dir}

    output, last = _run(
        BACKENDS["bernini"].command(job.model_entry(), job, job_dir, job_dir / "output.mp4", repos),
        job_dir,
    )

    assert "usage:" not in output, output[-3000:]
    # Media was prepared, the engine imported, and the first weight file is missing.
    assert "[bernini] loading engine" in output, output[-3000:]
    assert "high_noise_model.safetensors" in last, output[-3000:]


_LOADER_CHECK = '''
import sys
from pathlib import Path
sys.path.append(sys.argv[1])
import bernini_main
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_video.models.wan_2 import utils
from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.convert import _quantize_predicate
from mlx_video.models.wan_2.wan_2 import WanModel

config = WanModelConfig.wan22_t2v_14b()
config.dim, config.ffn_dim, config.num_heads, config.num_layers = 192, 256, 4, 2
config.text_dim = 64
quant = {"bits": 4, "group_size": 64}
model = WanModel(config)
nn.quantize(model, class_predicate=_quantize_predicate, **quant)
path = Path(sys.argv[2]) / "expert.safetensors"
mx.save_safetensors(str(path), {k: v for k, v in tree_flatten(model.parameters()) if k != "freqs"})

bernini_main.checked_loader(utils.load_wan_model, quant)(path, config, None)
print("quantized pack loads")
try:
    bernini_main.checked_loader(utils.load_wan_model, None)(path, config, None)
except Exception as exc:
    print("without quantization:", type(exc).__name__)
else:
    sys.exit("loading a quantized pack into a plain model was not refused")
'''


def test_bernini_loader_against_the_real_model_class(tmp_path):
    script = tmp_path / "check.py"
    script.write_text(_LOADER_CHECK)
    engines = Path(manager.__file__).parent / "video" / "engines"

    result = subprocess.run(
        [BACKENDS["bernini"].python(), "-P", str(script), str(engines), str(tmp_path)],
        capture_output=True, text=True, cwd=tmp_path, timeout=600,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "quantized pack loads" in result.stdout
    assert "without quantization" in result.stdout


# ── h3 ─────────────────────────────────────────────────────────────────────

H3_CASES = {
    "t2v": ((), {"num_inference_steps": 4}),
    "flf2v-fast": (("first_frame", "last_frame"), {"extra_params": {
        "reuse": 2, "layers": 45, "token_reduction": True, "int8_row_fc2": True,
    }}),
    "streaming": ((), {"extra_params": {"ssd_streaming": True, "core_reuse": 4}}),
    "refs": (("source_video",), {"refs": 2, "extra_params": {"ref_image_size": "max"}}),
    "ref-audio": (("source_video",), {"extra_params": {"use_source_audio": True}}),
}


@pytest.mark.parametrize("case", H3_CASES)
def test_h3_accepts_our_command_line(case, job_dir):
    inputs, fields = H3_CASES[case]
    job = h3.request(inputs, source=clip(5.0, audio=True), **dict(fields))
    weights = job_dir / "weights"
    weights.mkdir()
    backend = BACKENDS["h3"]

    result = subprocess.run(
        backend.command(
            job.model_entry(), job, job_dir, job_dir / "output.mp4", {h3.REPO: weights}
        ),
        capture_output=True, text=True, cwd=backend.working_dir(job_dir), timeout=120,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 1, output  # 2 would be a rejected command line
    assert "h3: missing required model file" in output, output


def test_h3_shaders_are_where_the_engine_looks_for_them(tmp_path):
    assert (BACKENDS["h3"].working_dir(tmp_path) / "h3_shaders.metal").is_file()
