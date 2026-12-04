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


# ── two references ───────────────────────────────────────────────────────────

def _two(body, model=None):
    model = model or FakeModel()
    body = {"prompt": "p", "toggles": {"idt": True}, "images": [_png_b64(100, 70), _png_b64(160, 90)], **body}
    return _client(model).post("/v1/images/edits", json=body), model


def test_two_references_are_one_edit_at_the_requested_size():
    r, model = _two({"width": 1024, "height": 576})
    assert r.status_code == 200
    call = model.calls[0]
    assert (call["width"], call["height"]) == (1024, 576)
    assert len(call["image_path"]) == 2 and "image_paths" not in call
    params = call["edit_params"]
    assert (params.ref_boost, params.ref_boost_a, params.fit_mode) == (2.0, 1.0, "fit")


def test_two_references_without_a_size_use_the_first_images_size():
    r, model = _two({})
    assert r.status_code == 200
    assert (model.calls[0]["width"], model.calls[0]["height"]) == (96, 64)


def test_two_reference_settings_reach_the_model():
    r, model = _two({"width": 1024, "height": 576, "ref_boost": 1.7, "ref_boost_a": 3.5,
                     "ref_position_a": "beside", "fit_mode": "crop"})
    assert r.status_code == 200
    p = model.calls[0]["edit_params"]
    assert (p.ref_boost, p.ref_boost_a, p.ref_position_a, p.fit_mode) == (1.7, 3.5, "beside", "crop")


def _one(body, model=None):
    model = model or FakeModel()
    body = {"prompt": "p", "toggles": {"idt": True}, "images": [_png_b64(100, 70)], **body}
    return _client(model).post("/v1/images/edits", json=body), model


def test_one_reference_renders_at_its_own_size_by_default():
    r, model = _one({"width": 1024, "height": 576})
    assert r.status_code == 200
    assert (model.calls[0]["width"], model.calls[0]["height"]) == (96, 64)


def test_one_reference_renders_at_the_requested_size_with_output_size_request():
    r, model = _one({"width": 1024, "height": 576, "output_size": "request"})
    assert r.status_code == 200
    assert (model.calls[0]["width"], model.calls[0]["height"]) == (1024, 576)
    assert "output_size" not in model.calls[0]


@pytest.mark.parametrize("body,fragment", [({"output_size": "wide"}, "output_size must be"),
                                           ({"output_size": "request"}, "needs width and height")])
def test_bad_output_size_is_400(body, fragment):
    r, model = _one(body)
    assert r.status_code == 400 and fragment in r.json()["error"]["message"] and not model.calls


def test_three_references_are_400():
    model = FakeModel()
    body = {"prompt": "p", "toggles": {"idt": True}, "images": [_png_b64(64, 64)] * 3}
    r = _client(model).post("/v1/images/edits", json=body)
    assert r.status_code == 400 and "at most 2" in r.json()["error"]["message"] and not model.calls


@pytest.mark.parametrize("extra", [{"ref_boost_a": 2.0}, {"ref_position_a": "beside"}])
def test_first_reference_settings_need_two_images(extra):
    r, model = _edit({"toggles": {"idt": True}, **extra})
    assert r.status_code == 400 and "two reference images" in r.text and not model.calls


def test_a_fit_mode_without_an_edit_is_400():
    r = _client(FakeModel()).post("/v1/images/generations", json={"prompt": "p", "fit_mode": "fit"})
    assert r.status_code == 400 and "fit_mode" in r.text


def test_a_bad_fit_mode_is_400():
    r, model = _two({"fit_mode": "stretch"})
    assert r.status_code == 400 and "fit_mode" in r.text and not model.calls


# ── NAG ──────────────────────────────────────────────────────────────────────

def test_nag_reaches_the_model_with_its_defaults():
    r, model = _edit({"toggles": {"idt": True}, "nag_phi": 4.0, "negative_prompt": "gray plastic", "guidance_scale": 1})
    assert r.status_code == 200
    p = model.calls[0]["edit_params"]
    assert (p.nag_phi, p.nag_tau, p.nag_alpha) == (4.0, 2.5, 0.25)
    assert model.calls[0]["negative_prompt"] == "gray plastic"


def test_nag_settings_are_passed_on():
    r, model = _edit({"toggles": {"idt": True}, "nag_phi": 3, "nag_tau": 2, "nag_alpha": 0.5, "negative_prompt": "x"})
    assert r.status_code == 200
    p = model.calls[0]["edit_params"]
    assert (p.nag_phi, p.nag_tau, p.nag_alpha) == (3, 2, 0.5)


@pytest.mark.parametrize("extra,word", [
    ({"nag_phi": 4}, "negative_prompt"),                                           # nothing to guide away from
    ({"nag_phi": 4, "negative_prompt": "x", "guidance_scale": 3}, "guidance_scale 1"),
    ({"nag_tau": 2}, "need nag_phi"),
    ({"nag_alpha": 0.2}, "need nag_phi"),
    ({"nag_phi": 4, "negative_prompt": "x", "nag_alpha": 2}, "nag_alpha"),
    ({"nag_phi": 0, "negative_prompt": "x"}, "nag_phi"),
])
def test_bad_nag_requests_are_400(extra, word):
    r, model = _edit({"toggles": {"idt": True}, **extra})
    assert r.status_code == 400 and word in r.text and not model.calls


def test_nag_without_an_edit_is_400():
    r = _client(FakeModel()).post("/v1/images/generations", json={"prompt": "p", "nag_phi": 4, "negative_prompt": "x"})
    assert r.status_code == 400 and "nag_phi" in r.text


def _size_of(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def test_ref_crop_crops_the_reference_and_sets_the_size():
    seen = {}

    class Spy(FakeModel):
        def generate_image(self, **kw):
            seen["size"] = _size_of(kw["image_path"])
            return super().generate_image(**kw)

    r, model = _one({"ref_crop": [0.5, 0.0, 1.0, 1.0], "images": [_png_b64(160, 80)]}, Spy())
    assert r.status_code == 200
    assert seen["size"] == (80, 80)
    assert (model.calls[0]["width"], model.calls[0]["height"]) == (80, 80)


def test_ref_crop_per_image_allows_null():
    seen = []

    class Spy(FakeModel):
        def generate_image(self, **kw):
            seen.extend(_size_of(p) for p in kw["image_path"])
            return super().generate_image(**kw)

    r, _ = _two({"width": 1024, "height": 576, "ref_crop": [None, [0, 0, 0.5, 0.5]]}, Spy())
    assert r.status_code == 200
    assert seen == [(100, 70), (80, 45)]


def test_a_bad_ref_crop_is_400():
    for bad in ([0.5, 0, 0.5, 1], [0, 0, 1.2, 1], [0, 0, 1], "x", [[0, 0, 1, 1], [0, 0, 1, 1]]):
        r, model = _one({"ref_crop": bad})
        assert r.status_code == 400 and "ref_crop" in r.text and not model.calls, bad


def test_a_ref_crop_without_an_edit_is_400():
    r = _client(FakeModel()).post("/v1/images/generations", json={"prompt": "p", "ref_crop": [0, 0, 1, 1]})
    assert r.status_code == 400 and "ref_crop" in r.text
