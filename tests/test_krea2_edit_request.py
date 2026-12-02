"""Krea 2 edit requests through the image server with a fake model and bank: which requests
are an in-context edit, what is rejected, what reaches `generate_image`. No mflux, no weights.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_krea2_edit_request.py -v
"""
from __future__ import annotations

import concurrent.futures
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _mflux_image_app as core  # noqa: E402
import _mflux_sliders as sliders  # noqa: E402

from test_mflux_image_wrappers import SPECS, FakeModel, _png_b64  # noqa: E402
from test_slider_wrappers import FakeBank  # noqa: E402

REGISTRY = {
    "idt": sliders.Slider("idt", Path("/l/i.safetensors"), scale=1.0, group="edit", scale_shared=0.6,
                          ref_boost=2.0, grounding_px=768),
    "gen": sliders.Slider("gen", Path("/l/g.safetensors"), scale=1.0, group="edit", scale_shared=0.6,
                          ref_boost=4.0, grounding_px=640),
    "grain": sliders.Slider("grain", Path("/l/gr.safetensors"), scale=0.8),
}


def _client(model, bank=None):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    app = core.create_app(SPECS["krea2"], model, executor, "alias", sliders=REGISTRY, bank=bank or FakeBank())
    return TestClient(app)


def _edit(body, model=None, path="/v1/images/edits", bank=None):
    model = model or FakeModel()
    body = {"prompt": "p", "images": [_png_b64(100, 70)], **body}
    return _client(model, bank).post(path, json=body), model


def test_spec_is_an_in_context_edit_family():
    assert SPECS["krea2"].in_context_edit
    assert not any(s.in_context_edit for k, s in SPECS.items() if k != "krea2")


def test_an_edit_toggle_makes_an_in_context_edit():
    r, model = _edit({"toggles": {"idt": True}})
    assert r.status_code == 200
    call = model.calls[0]
    params = call["edit_params"]
    assert (params.ref_boost, params.grounding_px, params.ref_position) == (2.0, 768, "aligned")
    assert (call["width"], call["height"]) == (96, 64)  # snapped down to a multiple of 16
    assert "image_strength" not in call


def test_both_toggles_run_at_the_shared_strength_with_the_larger_settings():
    bank = FakeBank()
    r, model = _edit({"toggles": {"idt": True, "gen": True}}, bank=bank)
    assert r.status_code == 200
    assert bank.scopes == [[("idt", 0.6), ("gen", 0.6)]]
    params = model.calls[0]["edit_params"]
    assert (params.ref_boost, params.grounding_px) == (4.0, 768)


def test_request_values_win_over_the_toggle_defaults():
    r, model = _edit({"toggles": {"idt": True}, "ref_boost": 3, "grounding_px": 512, "ref_position": "beside"})
    assert r.status_code == 200
    params = model.calls[0]["edit_params"]
    assert (params.ref_boost, params.grounding_px, params.ref_position) == (3, 512, "beside")


@pytest.mark.parametrize("extra,word", [
    ({}, "needs an edit toggle"),                                       # image without a toggle
    ({"toggles": {"grain": True}}, "needs an edit toggle"),             # a toggle that is not an edit one
    ({"toggles": {"idt": True}, "image_strength": 0.5}, "image_strength"),
    ({"toggles": {"idt": True}, "ref_boost": 0}, "ref_boost"),
    ({"toggles": {"idt": True}, "ref_boost": -1}, "ref_boost"),
    ({"toggles": {"idt": True}, "grounding_px": -1}, "grounding_px"),
    ({"toggles": {"idt": True}, "ref_position": "left"}, "ref_position"),
])
def test_bad_edits_are_400_and_do_not_generate(extra, word):
    r, model = _edit(extra)
    assert r.status_code == 400
    assert word in r.json()["error"]["message"]
    assert model.calls == []


def test_the_error_names_the_available_edit_toggles():
    r, _ = _edit({})
    assert "available: idt, gen" in r.json()["error"]["message"]


def test_an_edit_toggle_without_an_image_is_400():
    model = FakeModel()
    r = _client(model).post("/v1/images/generations", json={"prompt": "p", "toggles": {"idt": True}})
    assert r.status_code == 400
    assert "reference image" in r.json()["error"]["message"]
    assert model.calls == []


@pytest.mark.parametrize("extra", [{"ref_boost": 2}, {"grounding_px": 768}, {"ref_position": "beside"}])
def test_edit_fields_without_an_edit_are_400(extra):
    model = FakeModel()
    r = _client(model).post("/v1/images/generations", json={"prompt": "p", **extra})
    assert r.status_code == 400
    assert "edit" in r.json()["error"]["message"]
    assert model.calls == []


def test_text_to_image_is_untouched_by_the_edit_machinery():
    model = FakeModel()
    r = _client(model).post("/v1/images/generations", json={"prompt": "p", "width": 64, "height": 64})
    assert r.status_code == 200
    assert "edit_params" not in model.calls[0] and "image_path" not in model.calls[0]


def test_other_toggles_still_work_in_text_to_image():
    bank = FakeBank()
    r = _client(FakeModel(), bank).post("/v1/images/generations", json={"prompt": "p", "toggles": {"grain": True}})
    assert r.status_code == 200 and bank.scopes == [[("grain", 0.8)]]


def test_a_too_large_reference_is_400():
    r, model = _edit({"toggles": {"idt": True}, "images": [_png_b64(2000, 2000)]})
    assert r.status_code == 400
    assert "megapixels" in r.json()["error"]["message"]
    assert model.calls == []


def test_a_tiny_reference_is_400():
    r, model = _edit({"toggles": {"idt": True}, "images": [_png_b64(8, 8)]})
    assert r.status_code == 400 and model.calls == []
