"""The upscaler server (with a fake engine), HAT's tiling and SeedVR2's padding.

No torch, no mflux, no weights. Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_upscale_app.py -v
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _upscale_app as app_core  # noqa: E402
import hat_wrapper  # noqa: E402
import seedvr2_wrapper  # noqa: E402


def b64_png(w=40, h=30, colour=(10, 20, 30)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def nearest(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST))


class FakeEngine:
    def __init__(self, black=False, error=None):
        self.calls: list[dict] = []
        self.black = black
        self.error = error

    def __call__(self, rgb, size, seed, progress):
        self.calls.append({"size": size, "seed": seed})
        if self.error:
            raise self.error
        progress(1, 2)
        progress(2, 2)
        out = nearest(rgb, size)
        return np.zeros_like(out) if self.black else out


FREE = app_core.UpscaleSpec(label="free", scales=None, seeded=True)
FIXED = app_core.UpscaleSpec(label="fixed", scales=(2, 4), seeded=False)


def client(spec=FREE, engine=None, max_megapixels=1.0):
    engine = engine or FakeEngine()
    app = app_core.create_app(spec, engine, concurrent.futures.ThreadPoolExecutor(1), "src",
                              max_megapixels=max_megapixels)
    return TestClient(app), engine


def post(c, body=None, url="/v1/images/upscale", **fields):
    return c.post(url, json=body if body is not None else {"model": "m", "images": [b64_png()], **fields})


def test_response_carries_sizes_and_png():
    c, engine = client()
    r = post(c, scale=2)
    assert r.status_code == 200, r.text
    item = r.json()["data"][0]
    assert (item["width"], item["height"]) == (80, 60)
    assert (item["source_width"], item["source_height"]) == (40, 30)
    assert item["notes"] == []
    assert decode(item["b64_json"]).size == (80, 60)
    assert engine.calls == [{"size": (80, 60), "seed": 42}]


def test_seed_is_passed_through():
    c, engine = client()
    assert post(c, scale=2, seed=7).status_code == 200
    assert engine.calls[0]["seed"] == 7


def test_short_edge():
    c, _ = client()
    item = post(c, short_edge=90).json()["data"][0]
    assert (item["width"], item["height"]) == (120, 90)


@pytest.mark.parametrize("spec, fields, match", [
    (FREE, {}, "exactly one"),
    (FREE, {"scale": 2, "short_edge": 90}, "exactly one"),
    (FREE, {"scale": 2, "prompt": "sharper"}, "prompt"),
    (FREE, {"scale": 2, "softness": 0.5}, "softness"),
    (FREE, {"scale": "2"}, "scale"),
    (FREE, {"scale": 9}, "scale"),
    (FREE, {"scale": 2, "response_format": "url"}, "response_format"),
    (FIXED, {"scale": 3}, "2 or 4"),
    (FIXED, {"short_edge": 90}, "2 or 4"),
    (FIXED, {"scale": 2, "seed": 1}, "seed"),
])
def test_bad_requests(spec, fields, match):
    c, engine = client(spec)
    r = post(c, **fields)
    assert r.status_code == 400, r.text
    assert match in r.json()["error"]["message"]
    assert not engine.calls


@pytest.mark.parametrize("images", [[], [b64_png(), b64_png()], ["%%%"]])
def test_needs_exactly_one_valid_image(images):
    c, _ = client()
    assert post(c, {"images": images, "scale": 2}).status_code == 400


def test_megapixel_limit():
    c, engine = client(max_megapixels=0.004)   # 4000 px < 80x60
    r = post(c, scale=2)
    assert r.status_code == 400 and "megapixel" in r.json()["error"]["message"]
    assert not engine.calls


def test_black_result_from_a_visible_image_is_an_error():
    c, _ = client(engine=FakeEngine(black=True))
    assert post(c, scale=2).status_code == 500


def test_black_input_may_stay_black():
    c, _ = client(engine=FakeEngine(black=True))
    assert post(c, {"images": [b64_png(colour=(0, 0, 0))], "scale": 2}).status_code == 200


def test_engine_crash_is_a_json_500():
    c, _ = client(engine=FakeEngine(error=RuntimeError("out of memory")))
    r = post(c, scale=2)
    assert r.status_code == 500 and "out of memory" in r.json()["error"]["message"]


def test_sse_progress_then_done():
    c, _ = client()
    r = post(c, scale=2, url="/v1/images/upscale?sse=true")
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["progress", "progress", "done"]
    assert events[0]["percent"] == 50
    assert events[-1]["data"][0]["width"] == 80


def test_health():
    c, _ = client()
    assert c.get("/").json()["backend"] == "free"


# ── HAT tiling ───────────────────────────────────────────────────────────────

def repeat2(tile: np.ndarray) -> np.ndarray:
    return tile.repeat(2, axis=0).repeat(2, axis=1)


@pytest.mark.parametrize("h, w", [(20, 30), (256, 256), (257, 600), (700, 333)])
def test_tiling_equals_the_untiled_result_for_a_local_operation(h, w):
    img = np.random.default_rng(1).random((h, w, 3), np.float32)
    out = hat_wrapper.tiled_upscale(img, 2, repeat2, tile=256, overlap=32, progress=lambda *a: None)
    assert out.shape == (2 * h, 2 * w, 3)
    assert np.allclose(out, repeat2(img), atol=1e-6)


@pytest.mark.parametrize("length", [17, 256, 257, 480, 481, 1000, 4096])
def test_tile_starts_are_on_the_window_grid_and_cover_everything(length):
    starts = hat_wrapper.tile_starts(length, tile=256, overlap=32)
    assert all(s % 16 == 0 for s in starts)
    assert starts[0] == 0 and starts[-1] + 256 >= length
    for a, b in zip(starts, starts[1:]):
        assert 32 <= a + 256 - b


def test_tile_borders_do_not_contribute():
    """A model that is wrong at the tile borders (no context there) must not show."""
    def bad_borders(tile):
        out = tile.copy()
        out[:4] = out[-4:] = 5.0
        out[:, :4] = out[:, -4:] = 5.0
        return out

    img = np.zeros((600, 600, 3), np.float32)
    out = hat_wrapper.tiled_upscale(img, 1, bad_borders, tile=256, overlap=32, progress=lambda *a: None)
    assert np.abs(out[8:-8, 8:-8]).max() == 0   # only the real image border stays wrong


def test_tiling_reports_progress_per_tile():
    seen = []
    hat_wrapper.tiled_upscale(np.zeros((300, 500, 3), np.float32), 1, lambda t: t,
                              tile=256, overlap=32, progress=lambda i, n: seen.append((i, n)))
    assert seen == [(i, 6) for i in range(1, 7)]


# ── SeedVR2 padding ──────────────────────────────────────────────────────────

class FakeSeedVR2:
    """Records what mflux would see and returns it unchanged."""

    def __init__(self):
        self.callbacks = SimpleNamespace(register=lambda cb: setattr(self, "cb", cb))

    def generate_image(self, seed, image_path, resolution):
        self.seen = np.asarray(Image.open(image_path).convert("RGB"))
        self.resolution = resolution
        self.cb.call_in_loop(t=0, seed=seed, prompt="", latents=None, config=None, time_steps=None)
        return SimpleNamespace(image=Image.fromarray(self.seen))


def test_seedvr2_gets_the_exact_size_on_a_16_grid_with_repeated_edges():
    model = FakeSeedVR2()
    engine = seedvr2_wrapper.SeedVR2Engine(model, reset_callbacks=lambda: None)
    rgb = np.random.default_rng(2).integers(0, 256, (30, 45, 3), np.uint8)
    out = engine(rgb, (99, 66), 5, lambda *a: None)

    assert out.shape == (66, 99, 3)
    h, w = model.seen.shape[:2]
    assert (h, w) == (80, 112)
    # mflux resizes by resolution / short side: it must be exactly 1.
    assert model.resolution == min(h, w)
    expected = np.asarray(Image.fromarray(rgb).resize((99, 66), Image.Resampling.BICUBIC))
    assert np.array_equal(out, expected)
    assert np.array_equal(model.seen[:66, 99], expected[:, -1])    # no black padding
    assert np.array_equal(model.seen[66, :99], expected[-1])


def test_seedvr2_temp_file_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    engine = seedvr2_wrapper.SeedVR2Engine(FakeSeedVR2(), reset_callbacks=lambda: None)
    engine(np.zeros((32, 32, 3), np.uint8), (64, 64), 1, lambda *a: None)
    assert not list(tmp_path.iterdir())
