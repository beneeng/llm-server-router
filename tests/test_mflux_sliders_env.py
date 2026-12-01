"""SliderBank against the real mlx and mflux of the image env, on tiny modules (no weights).

The checks live in fixtures/sliders/probe.py and run inside the env. Opt-in:

    MLX_IMAGE_ENV=~/.local/share/mlx/venvs/image \
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_mflux_sliders_env.py -v

MLX_SLIDER_FILES (os.pathsep-separated Krea 2 LoRA files) additionally loads
real files onto an unweighted Krea 2 transformer.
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
_PROBE = _ROOT / "tests" / "fixtures" / "sliders" / "probe.py"

CHECKS = [
    "lora_formats_plain", "lora_formats_q4", "lora_formats_q6", "lora_formats_q8",
    "peft_metadata_alpha_is_used", "lokr_plain_q4_q8", "lokr_on_q6_is_a_load_error",
    "stacked_sliders", "on_top_of_a_live_static_adapter", "ideogram_two_fp8_transformers",
    "second_transformer_failing_restores_both", "unmatched_keys_are_rejected",
    "foreign_family_file_is_rejected", "missing_target_is_rejected", "dora_is_rejected",
    "diff_patches_never_touch_base_weights", "shape_mismatch_is_rejected", "corrupt_file_is_a_load_error",
    "one_broken_slider_leaves_the_model_untouched", "an_error_inside_the_scope_restores_the_model",
    "files_are_read_once", "fresh_compiled_functions_see_the_swap", "real_krea2_files",
]


@pytest.fixture(scope="module")
def report(tmp_path_factory) -> dict:
    python = Path(_ENV).expanduser() / "bin" / "python"
    real = [str(Path(p).expanduser()) for p in os.environ.get("MLX_SLIDER_FILES", "").split(os.pathsep) if p]
    out = subprocess.run(
        [str(python), "-I", "-B", str(_PROBE), str(_ROOT / "mlx_server"),
         str(tmp_path_factory.mktemp("sliders")), *real],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_every_probe_check_is_listed(report):
    assert sorted(report) == sorted(CHECKS)


@pytest.mark.parametrize("check", CHECKS)
def test_slider_bank(report, check):
    if check == "real_krea2_files" and not os.environ.get("MLX_SLIDER_FILES"):
        pytest.skip("set MLX_SLIDER_FILES to run")
    assert report[check] == "ok", report[check]
