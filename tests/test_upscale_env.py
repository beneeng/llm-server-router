"""HAT-L in the real `upscale` env with the real weights. Opt-in:

    MLX_UPSCALE_ENV=~/.local/share/mlx/venvs/upscale MLX_TEST_PHOTO=photo.png \
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_upscale_env.py -v -s

Checks what the fake-model tests cannot: that spandrel loads these files as HAT-L,
that MPS computes the same as the CPU, that tiling leaves no seams, and that the
model is better than bicubic at restoring a downscaled photo (a wrong value range
or channel order would not be).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

_ENV = os.environ.get("MLX_UPSCALE_ENV")
_PHOTO = os.environ.get("MLX_TEST_PHOTO")
pytestmark = pytest.mark.skipif(not (_ENV and _PHOTO), reason="set MLX_UPSCALE_ENV and MLX_TEST_PHOTO to run")

_WRAPPER_DIR = Path(__file__).resolve().parent.parent / "mlx_server"
_WEIGHTS = Path(os.environ.get("MLX_HAT_WEIGHTS", "~/.local/share/mlx/upscalers/hat-l")).expanduser()

# Runs inside the upscale env. Prints one JSON report; the assertions live here.
_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from pathlib import Path
from PIL import Image
import hat_wrapper as hat

models = hat.load_models(Path(sys.argv[2]), "mps")
photo = Image.open(sys.argv[3]).convert("RGB")
cx, cy = photo.width // 2, photo.height // 2
report = {}
for scale, model in models.items():
    truth = photo.crop((cx - 240, cy - 240, cx + 240, cy + 240))
    low = truth.resize((480 // scale, 480 // scale), Image.Resampling.BICUBIC)
    big = np.asarray(truth.resize((480, 480), Image.Resampling.BICUBIC), np.float32) / 255
    run = hat.tile_runner(model, "mps")
    x = np.asarray(low, np.float32) / 255
    result = run(x)
    reference = np.asarray(truth, np.float32) / 255
    bicubic = np.asarray(low.resize((480, 480), Image.Resampling.BICUBIC), np.float32) / 255
    psnr = lambda a: float(10 * np.log10(1 / np.mean((a - reference) ** 2)))

    # Tiled (as served) against one pass, on an input larger than one tile.
    wide = np.asarray(photo.crop((cx - 200, cy - 200, cx + 200, cy + 200)), np.float32) / 255
    whole = run(wide)
    tiled = hat.tiled_upscale(wide, scale, run, hat.TILE, hat.OVERLAP, lambda *a: None)
    diff = np.abs(whole - tiled).max(axis=2) * 255
    columns = diff.mean(axis=0)
    seam = [s * scale for s in hat.tile_starts(400, hat.TILE, hat.OVERLAP)[1:]]
    seam_band = np.concatenate([columns[s:s + hat.OVERLAP * scale] for s in seam])

    cpu = hat.tile_runner(model.to("cpu"), "cpu")(x[:48, :48])
    model.to("mps")
    mps = run(x[:48, :48])
    report[scale] = {
        "psnr_model": psnr(result), "psnr_bicubic": psnr(bicubic),
        "tile_mean_diff": float(diff.mean()), "tile_p999_diff": float(np.percentile(diff, 99.9)),
        "seam_mean_diff": float(seam_band.mean()),
        "mps_cpu_max_diff": float(np.abs(cpu - mps).max() * 255),
    }
print("REPORT " + json.dumps(report))
"""


@pytest.fixture(scope="module")
def report():
    python = Path(_ENV).expanduser() / "bin" / "python3"
    run = subprocess.run([str(python), "-c", _PROBE, str(_WRAPPER_DIR), str(_WEIGHTS), _PHOTO],
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-3000:]
    data = json.loads(run.stdout.split("REPORT ", 1)[1])
    print(json.dumps(data, indent=2))
    return data


@pytest.mark.parametrize("scale", ["2", "4"])
def test_restores_better_than_bicubic(report, scale):
    assert report[scale]["psnr_model"] > report[scale]["psnr_bicubic"] + 0.5


@pytest.mark.parametrize("scale", ["2", "4"])
def test_mps_matches_cpu(report, scale):
    assert report[scale]["mps_cpu_max_diff"] < 1.0   # grey levels of 255


@pytest.mark.parametrize("scale", ["2", "4"])
def test_tiling_leaves_no_seams(report, scale):
    r = report[scale]
    assert r["tile_mean_diff"] < 0.5 and r["seam_mean_diff"] < 1.0 and r["tile_p999_diff"] < 8
