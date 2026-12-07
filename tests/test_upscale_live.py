"""Live upscaler check against a running router: real weights. Opt-in:

    MLX_LIVE_UPSCALE=hat-l,seedvr2-7b,seedvr2-3b MLX_TEST_PHOTO=photo.png \
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_upscale_live.py -v -s

The photo is cut to a size that is no multiple of 16, so the right and bottom edge
(where padding happens) are checked too. MLX_LIVE_UPSCALE_OUT keeps the results.
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

MODELS = [m for m in os.environ.get("MLX_LIVE_UPSCALE", "").split(",") if m]
PHOTO = os.environ.get("MLX_TEST_PHOTO")
pytestmark = pytest.mark.skipif(not (MODELS and PHOTO), reason="set MLX_LIVE_UPSCALE and MLX_TEST_PHOTO to run")

URL = os.environ.get("MLX_LIVE_UPSCALE_URL", "http://127.0.0.1:6300")
OUT = os.environ.get("MLX_LIVE_UPSCALE_OUT")


def _source() -> Image.Image:
    photo = Image.open(PHOTO).convert("RGB")
    # Away from the photo's own border, 333 x 251: neither side divides by 16.
    return photo.crop((40, 40, 373, 291))


@pytest.mark.parametrize("model", MODELS or ["-"])
def test_upscale_is_faithful_at_the_right_size_and_edges(model):
    source = _source()
    buf = io.BytesIO()
    source.save(buf, format="PNG")
    started = time.time()
    r = httpx.post(f"{URL}/v1/images/upscale", timeout=900, json={
        "model": model, "scale": 2, "images": [base64.b64encode(buf.getvalue()).decode()]})
    assert r.status_code == 200, r.text
    item = r.json()["data"][0]
    result = Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))
    print(f"{model}: {time.time() - started:.1f}s, notes={item['notes']}")
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        result.save(Path(OUT) / f"{model}.png")

    assert result.format == "PNG"
    assert result.size == (item["width"], item["height"]) == (666, 502)

    # Shrunk again it must be the source, everywhere and in particular along the edges.
    back = np.asarray(result.resize(source.size, Image.Resampling.LANCZOS), np.float32)
    diff = np.abs(back - np.asarray(source, np.float32)).mean(axis=2)
    edges = {"right": diff[:, -3:], "bottom": diff[-3:], "left": diff[:, :3], "top": diff[:3]}
    print(f"  mean difference {diff.mean():.2f}, edges "
          + ", ".join(f"{k} {v.mean():.2f}" for k, v in edges.items()))
    assert diff.mean() < 8
    for name, edge in edges.items():
        assert edge.mean() < 12, f"{name} edge differs from the source"
