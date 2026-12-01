"""Live slider check against a running router: real weights, same seed.

Opt-in, with the router running and a model that has sliders:

    MLX_LIVE_SLIDERS=krea2-turbo \
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_sliders_live.py -s

MLX_LIVE_SLIDERS_URL overrides the server (default http://127.0.0.1:6300). A
wrapper started by hand has no slider list; name them as
MLX_LIVE_SLIDERS_IDS=id:min:max[,id:min:max].
MLX_LIVE_SLIDERS_OUT keeps the images in that directory for a look at them.
Toggles are checked too when the model has any; for a wrapper started by hand name
them as MLX_LIVE_TOGGLES_IDS=id:scale[,id:scale].
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageChops, ImageStat

MODEL = os.environ.get("MLX_LIVE_SLIDERS")
pytestmark = pytest.mark.skipif(not MODEL, reason="set MLX_LIVE_SLIDERS to a model with sliders")

URL = os.environ.get("MLX_LIVE_SLIDERS_URL", "http://127.0.0.1:6300")
OUT = os.environ.get("MLX_LIVE_SLIDERS_OUT")
PROMPT = "portrait photo of an old fisherman at the harbour, overcast light"


def _generate(name: str, sliders: dict | None, toggles: dict | None = None) -> tuple[Image.Image, str]:
    body = {"model": MODEL, "prompt": PROMPT, "seed": 42, "width": 768, "height": 768}
    if sliders is not None:
        body["sliders"] = sliders
    if toggles is not None:
        body["toggles"] = toggles
    started = time.time()
    r = httpx.post(f"{URL}/v1/images/generations", json=body, timeout=900)
    assert r.status_code == 200, r.text
    item = r.json()["data"][0]
    data = base64.b64decode(item["b64_json"])
    print(f"{name}: {time.time() - started:.1f}s sliders={sliders} toggles={toggles}")
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / f"{name}.png").write_bytes(data)
    return Image.open(io.BytesIO(data)).convert("RGB"), item["revised_prompt"]


def _difference(a: Image.Image, b: Image.Image) -> float:
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3


def _sliders() -> list[dict]:
    if ids := os.environ.get("MLX_LIVE_SLIDERS_IDS"):
        parts = (entry.split(":") for entry in ids.split(","))
        return [{"id": i, "min": float(lo), "max": float(hi)} for i, lo, hi in parts]
    models = httpx.get(f"{URL}/v1/models", timeout=30).json()["data"]
    found = next(m for m in models if m["id"] == MODEL).get("sliders")
    assert found, f"{MODEL} has no sliders (router restarted after the config change?)"
    return found


def test_sliders_change_the_image_and_leave_no_trace():
    sliders = _sliders()
    baseline, _ = _generate("baseline", None)
    zero, prompt = _generate("zero", {s["id"]: 0 for s in sliders})
    assert _difference(baseline, zero) == 0 and prompt == PROMPT

    for s in sliders:
        images = {}
        for sign, value in (("minus", s["min"]), ("plus", s["max"])):
            if value == 0:
                continue
            images[sign], prompt = _generate(f"{s['id']}_{sign}", {s["id"]: value})
            difference = _difference(baseline, images[sign])
            print(f"  difference to baseline: {difference:.2f}, prompt: {prompt}")
            assert difference > 0.5
            assert s.get("trigger", "") in prompt
        if len(images) == 2:
            assert _difference(images["minus"], images["plus"]) > 0.5

    after, _ = _generate("after", None)
    assert _difference(baseline, after) == 0


def _toggles() -> list[dict]:
    if ids := os.environ.get("MLX_LIVE_TOGGLES_IDS"):
        return [{"id": i, "scale": float(scale)} for i, scale in (entry.split(":") for entry in ids.split(","))]
    models = httpx.get(f"{URL}/v1/models", timeout=30).json()["data"]
    return next(m for m in models if m["id"] == MODEL).get("toggles") or []


def test_toggles_change_the_image_and_leave_no_trace():
    toggles = _toggles()
    if not toggles:
        pytest.skip(f"{MODEL} has no toggles")
    baseline, _ = _generate("toggle_baseline", None)
    off, prompt = _generate("toggle_off", None, {t["id"]: False for t in toggles})
    assert _difference(baseline, off) == 0 and prompt == PROMPT

    for t in toggles:
        on, prompt = _generate(f"toggle_{t['id']}_on", None, {t["id"]: True})
        difference = _difference(baseline, on)
        print(f"  difference to baseline: {difference:.2f}, prompt: {prompt}")
        assert difference > 0.5
        assert t.get("trigger", "") in prompt

    after, _ = _generate("toggle_after", None, {})
    assert _difference(baseline, after) == 0
