"""Krea 2 edit forward against the real mlx and mflux of the image env, on a tiny random model.

The checks live in fixtures/krea2_edit/probe.py and run inside the env. Opt-in:

    MLX_IMAGE_ENV=~/.local/share/mlx/venvs/image \
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_krea2_edit_env.py -v
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

_ENV = os.environ.get("MLX_IMAGE_ENV")
pytestmark = pytest.mark.skipif(not _ENV, reason="set MLX_IMAGE_ENV to run")

_ROOT = Path(__file__).resolve().parent.parent
_PROBE = _ROOT / "tests" / "fixtures" / "krea2_edit" / "probe.py"

CHECKS = [
    "masked_source_equals_plain_forward", "source_changes_the_output",
    "boost_and_position_change_the_output", "wrong_ids_length_is_rejected",
    "odd_latent_size_is_padded_and_cropped", "two_references_with_their_own_grids",
    "nag_formula_matches_a_numpy_reference", "nag_with_the_same_text_on_both_sides_is_the_plain_forward",
    "nag_with_another_text_changes_the_output_and_alpha_zero_does_not",
    "text_mlp_avoids_the_compiled_gelu",
]


@pytest.fixture(scope="module")
def report() -> dict:
    python = Path(_ENV).expanduser() / "bin" / "python"
    out = subprocess.run([str(python), "-I", "-B", str(_PROBE), str(_ROOT / "mlx_server")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_every_probe_check_is_listed(report):
    assert sorted(report) == sorted(CHECKS)


@pytest.mark.parametrize("check", CHECKS)
def test_edit_forward(report, check):
    assert report[check] == "ok", report[check]


# ── real weights (opt-in, minutes, ~35 GB RAM) ───────────────────────────────
#   MLX_KREA2_REAL=1 [MLX_SLIDER_FILES=a.safetensors:b.safetensors] MLX_IMAGE_ENV=... pytest tests/test_krea2_edit_env.py
# Needs krea/Krea-2-Turbo in the HF cache.

_REAL = os.environ.get("MLX_KREA2_REAL")
_real = pytest.mark.skipif(not _REAL, reason="set MLX_KREA2_REAL=1 to run")


def _run_real(mode: str, *args: str) -> dict:
    python = Path(_ENV).expanduser() / "bin" / "python"
    out = subprocess.run([str(python), "-I", "-B", str(_PROBE.with_name("real_probe.py")),
                          str(_ROOT / "mlx_server"), mode, *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-4000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert "error" not in result, result["error"]
    return result["ok"]


@_real
def test_grounded_encode_is_as_close_to_float32_as_transformers_bf16():
    # bf16 noise grows with depth for the image tokens in both implementations; a wrong M-RoPE,
    # deepstack or template would show as a clearly lower mean than transformers' own bf16.
    r = _run_real("reference")
    assert r["mine_vs_fp32_mean"] > 0.99, r
    assert r["mine_vs_fp32_mean"] > r["hf_bf16_vs_fp32_mean"] - 0.01, r
    assert min(r["mine_vs_fp32_min_per_tap"]) > 0.75, r


@_real
def test_two_step_edit_with_both_real_loras_renders():
    files = [p for p in os.environ.get("MLX_SLIDER_FILES", "").split(os.pathsep) if p]
    if not files:
        pytest.skip("set MLX_SLIDER_FILES to the two edit LoRAs")
    r = _run_real("smoke", *[str(Path(p).expanduser()) for p in files])
    assert r["size"] == [256, 192] and not r["nan"] and r["std"] > 5, r
