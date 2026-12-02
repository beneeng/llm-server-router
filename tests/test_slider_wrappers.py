"""Slider requests through the three image servers that take them, with a fake bank
and fake models: scope of the adapters, prompts, and error mapping. No mflux, no weights.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_slider_wrappers.py -v
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _mflux_image_app as core  # noqa: E402
import _mflux_sliders as sliders  # noqa: E402
import mflux_ideogram_wrapper as ideogram  # noqa: E402

from test_mflux_ideogram_wrapper import FakeIdeogram  # noqa: E402
from test_mflux_image_wrappers import SPECS, FakeKlein, FakeModel, _png_b64, _sse_events, mflux2  # noqa: E402,F401

REGISTRY = {
    "detail": sliders.Slider("detail", Path("/loras/d.safetensors"), -2.0, 2.0),
    "real": sliders.Slider("real", Path("/loras/r.safetensors"), -2.0, 2.0, trigger="xTok"),
    "grain": sliders.Slider("grain", Path("/loras/g.safetensors"), trigger="xGrain", scale=0.8),
    "edit": sliders.Slider("edit", Path("/loras/e.safetensors"), scale=1.0, ref_boost=2.0, grounding_px=768),
}
WANT = {"real": -1, "detail": 1.5}
APPLIED = [("detail", 1.5), ("real", -1.0)]
TOGGLE = {"grain": True}
APPLIED_ALL = [*APPLIED, ("grain", 0.8)]
LOAD_ERROR = sliders.SliderLoadError("slider 'detail' cannot be loaded: broken")


class FakeBank:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.scopes: list[list[tuple[str, float]]] = []
        self.open = False

    @contextmanager
    def apply(self, active):
        if self.error:
            raise self.error
        self.scopes.append([(s.id, v) for s, v in active])
        self.open = True
        try:
            yield
        finally:
            self.open = False


def _record(model, bank):
    """Note for every generation whether the sliders were on, and the prompt."""
    seen: list[tuple[bool, str]] = []
    original = model.generate_image

    def generate_image(*args, **kw):
        seen.append((bank.open, kw["prompt"]))
        return original(*args, **kw)

    model.generate_image = generate_image
    return seen


def _result(response, sse: bool) -> list[dict]:
    if sse:
        last = _sse_events(response.text)[-1]
        assert last["type"] == "done", last
        return last["data"]
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _assert_load_error(response, sse: bool):
    if sse:
        events = _sse_events(response.text)
        assert [e["type"] for e in events] == ["error"]
        assert "'detail' cannot be loaded" in events[0]["message"]
    else:
        assert response.status_code == 500
        assert response.json()["error"]["type"] == "server_error"
        assert "'detail' cannot be loaded" in response.json()["error"]["message"]


# ── shared core (krea2) ──────────────────────────────────────────────────────

def _core(model, bank, label="krea2", registry=REGISTRY) -> TestClient:
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    return TestClient(core.create_app(SPECS[label], model, executor, "alias", sliders=registry, bank=bank),
                      raise_server_exceptions=False)


def test_only_krea2_of_the_shared_core_takes_sliders():
    assert {s.label: s.slider_family for s in SPECS.values() if s.slider_family} == {"krea2": sliders.KREA2}


def test_sliders_flag_exists_only_for_slider_families(tmp_path):
    file = tmp_path / "a.safetensors"
    file.write_bytes(b"x")
    value = json.dumps([{"id": "a", "path": str(file), "min": -1, "max": 1}])
    argv = ["--model", "m", "--port", "1", "--sliders", value]
    assert list(core.build_parser(SPECS["krea2"]).parse_args(argv).sliders) == ["a"]
    with pytest.raises(SystemExit):
        core.build_parser(SPECS["moss-image"]).parse_args(argv)


def test_missing_slider_file_stops_the_server_before_the_model_loads(tmp_path, capsys):
    value = json.dumps([{"id": "gone", "path": str(tmp_path / "gone.safetensors"), "min": -1, "max": 1}])
    with pytest.raises(SystemExit):
        core.build_parser(SPECS["krea2"]).parse_args(["--model", "m", "--port", "1", "--sliders", value])
    assert "'gone': file not found" in capsys.readouterr().err


def test_create_app_builds_its_own_bank(monkeypatch):
    made = []
    monkeypatch.setattr(core, "SliderBank", lambda *a: made.append(a) or FakeBank())
    model = FakeModel()
    _core(model, None)
    assert made == [(model, REGISTRY, sliders.KREA2)]


@pytest.mark.parametrize("sse", [False, True])
def test_core_applies_sliders_around_all_images(sse):
    model, bank = FakeModel(), FakeBank()
    seen = _record(model, bank)
    r = _core(model, bank).post(f"/v1/images/generations{'?sse=true' if sse else ''}",
                                json={"prompt": "cat", "n": 2, "steps": 1, "sliders": WANT})
    data = _result(r, sse)
    assert bank.scopes == [APPLIED] and not bank.open
    assert seen == [(True, "cat xTok")] * 2
    assert [d["revised_prompt"] for d in data] == ["cat xTok"] * 2


@pytest.mark.parametrize("extra", [{}, {"sliders": {}}, {"sliders": None}, {"sliders": {"real": 0}}])
def test_core_without_active_sliders_leaves_the_bank_alone(extra):
    model, bank = FakeModel(), FakeBank(error=AssertionError("must not be used"))
    r = _core(model, bank).post("/v1/images/generations", json={"prompt": "cat", **extra})
    assert r.status_code == 200 and model.calls[0]["prompt"] == "cat"


def test_core_edit_uses_sliders():
    # An edit needs an edit toggle (no img2img); the sliders ride along with it.
    model, bank = FakeModel(), FakeBank()
    seen = _record(model, bank)
    r = _core(model, bank).post("/v1/images/edits", json={
        "prompt": "cat", "images": [_png_b64(32, 32)], "sliders": WANT, "toggles": {"edit": True}})
    assert r.status_code == 200 and seen == [(True, "cat xTok")]
    assert bank.scopes == [[*APPLIED, ("edit", 1.0)]]


@pytest.mark.parametrize("bad", [{"nope": 1}, {"detail": 3}, {"detail": "1"}, [1]])
def test_core_bad_sliders_are_a_400_before_anything_happens(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(core.tempfile, "tempdir", str(tmp_path))
    model, bank = FakeModel(), FakeBank()
    r = _core(model, bank).post("/v1/images/edits",
                                json={"prompt": "p", "images": [_png_b64(32, 32)], "sliders": bad})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert model.calls == [] and bank.scopes == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("label", ["krea2", "moss-image", "qwen-image-21", "flux3-klein"])
def test_core_servers_without_sliders_reject_them(label):
    model = FakeModel()
    r = _core(model, None, label=label, registry=None).post(
        "/v1/images/generations", json={"prompt": "p", "sliders": {"detail": 1}})
    assert r.status_code == 400 and "no sliders" in r.json()["error"]["message"]
    assert model.calls == []


@pytest.mark.parametrize("sse", [False, True])
def test_core_applies_toggles_with_sliders(sse):
    model, bank = FakeModel(), FakeBank()
    seen = _record(model, bank)
    r = _core(model, bank).post(f"/v1/images/generations{'?sse=true' if sse else ''}",
                                json={"prompt": "cat", "n": 2, "steps": 1, "sliders": WANT, "toggles": TOGGLE})
    data = _result(r, sse)
    assert bank.scopes == [APPLIED_ALL] and not bank.open
    assert seen == [(True, "cat xTok xGrain")] * 2
    assert [d["revised_prompt"] for d in data] == ["cat xTok xGrain"] * 2


@pytest.mark.parametrize("extra", [{"toggles": {"grain": False}}, {"toggles": {}}, {"toggles": None}])
def test_core_with_toggles_off_leaves_the_bank_alone(extra):
    model, bank = FakeModel(), FakeBank(error=AssertionError("must not be used"))
    r = _core(model, bank).post("/v1/images/generations", json={"prompt": "cat", **extra})
    assert r.status_code == 200 and model.calls[0]["prompt"] == "cat"


def test_core_edit_uses_toggles():
    model, bank = FakeModel(), FakeBank()
    seen = _record(model, bank)
    r = _core(model, bank).post("/v1/images/edits", json={
        "prompt": "cat", "images": [_png_b64(32, 32)], "toggles": {**TOGGLE, "edit": True}})
    assert r.status_code == 200 and seen == [(True, "cat xGrain")]
    assert bank.scopes == [[("grain", 0.8), ("edit", 1.0)]]


@pytest.mark.parametrize("bad", [{"nope": True}, {"grain": 1}, {"grain": "true"}, {"detail": True}, [True]])
def test_core_bad_toggles_are_a_400_before_anything_happens(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(core.tempfile, "tempdir", str(tmp_path))
    model, bank = FakeModel(), FakeBank()
    r = _core(model, bank).post("/v1/images/edits",
                                json={"prompt": "p", "images": [_png_b64(32, 32)], "toggles": bad})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert model.calls == [] and bank.scopes == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("label,registry", [("moss-image", None), ("krea2", {"detail": REGISTRY["detail"]})])
def test_core_servers_without_toggles_reject_them(label, registry):
    model = FakeModel()
    r = _core(model, None, label=label, registry=registry).post(
        "/v1/images/generations", json={"prompt": "p", "toggles": TOGGLE})
    assert r.status_code == 400 and "no toggles" in r.json()["error"]["message"]
    assert model.calls == []


@pytest.mark.parametrize("sse", [False, True])
def test_core_reports_a_broken_slider(sse):
    model = FakeModel()
    r = _core(model, FakeBank(error=LOAD_ERROR)).post(
        f"/v1/images/generations{'?sse=true' if sse else ''}", json={"prompt": "p", "sliders": WANT})
    _assert_load_error(r, sse)
    assert model.calls == []


@pytest.mark.parametrize("error", [RuntimeError("boom"), ValueError("bad"), core.GenerationAborted()])
@pytest.mark.parametrize("sse", [False, True])
def test_core_closes_the_scope_on_failure_and_abort(error, sse):
    model, bank = FakeModel(error=error), FakeBank()
    _core(model, bank).post(f"/v1/images/generations{'?sse=true' if sse else ''}",
                            json={"prompt": "p", "sliders": WANT})
    assert bank.scopes == [APPLIED] and not bank.open


# ── ideogram ─────────────────────────────────────────────────────────────────

@pytest.fixture
def ideo(monkeypatch):
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    model, bank = FakeIdeogram(), FakeBank()
    monkeypatch.setattr(ideogram, "_mlx_executor", pool)
    monkeypatch.setattr(ideogram, "_model", model)
    monkeypatch.setattr(ideogram, "_sliders", REGISTRY)
    monkeypatch.setattr(ideogram, "_bank", bank)
    yield SimpleNamespace(model=model, bank=bank, client=TestClient(ideogram.app, raise_server_exceptions=False))
    pool.shutdown(wait=True)


def _post(client, body, sse):
    return client.post(f"/v1/images/generations{'?sse=true' if sse else ''}", json=body)


@pytest.mark.parametrize("sse", [False, True])
def test_ideogram_applies_sliders_around_all_images(ideo, sse):
    seen = []
    original = ideo.model.generate_image

    def generate_image(seed, prompt, **kw):
        seen.append((ideo.bank.open, prompt))
        return original(seed, prompt, **kw)

    ideo.model.generate_image = generate_image
    r = _post(ideo.client, {"prompt": "cat", "n": 2, "steps": 1, "sliders": WANT}, sse)
    data = _result(r, sse)
    assert ideo.bank.scopes == [APPLIED] and not ideo.bank.open
    assert seen == [(True, "cat xTok")] * 2
    assert {d["revised_prompt"] for d in data} == {"cat xTok"}


@pytest.mark.parametrize("sse", [False, True])
@pytest.mark.parametrize("body", [
    {"prompt": "p", "sliders": {"nope": 1}},
    {"prompt": '{"high_level_description": "a cat"}', "sliders": {"real": 1}},
])
def test_ideogram_bad_slider_requests_are_a_400(ideo, body, sse):
    r = _post(ideo.client, body, sse)
    assert r.status_code == 400
    assert ideo.model.calls == [] and ideo.bank.scopes == []


@pytest.mark.parametrize("sse", [False, True])
def test_ideogram_applies_toggles_with_sliders(ideo, sse):
    r = _post(ideo.client, {"prompt": "cat", "n": 2, "steps": 1, "sliders": WANT, "toggles": TOGGLE}, sse)
    data = _result(r, sse)
    assert ideo.bank.scopes == [APPLIED_ALL] and not ideo.bank.open
    assert {d["revised_prompt"] for d in data} == {"cat xTok xGrain"}


@pytest.mark.parametrize("sse", [False, True])
def test_ideogram_bad_toggles_are_a_400(ideo, sse):
    for body in ({"prompt": "p", "toggles": {"grain": 1}},
                 {"prompt": '{"high_level_description": "a cat"}', "toggles": TOGGLE}):
        assert _post(ideo.client, body, sse).status_code == 400
    assert ideo.model.calls == [] and ideo.bank.scopes == []


@pytest.mark.parametrize("sse", [False, True])
def test_ideogram_reports_a_broken_slider(ideo, sse):
    ideo.bank.error = LOAD_ERROR
    _assert_load_error(_post(ideo.client, {"prompt": "p", "sliders": WANT}, sse), sse)
    assert ideo.model.calls == []


@pytest.mark.parametrize("sse", [False, True])
def test_ideogram_closes_the_scope_on_failure(ideo, sse):
    ideo.model.error = RuntimeError("boom")
    _post(ideo.client, {"prompt": "p", "sliders": WANT}, sse)
    assert ideo.bank.scopes == [APPLIED] and not ideo.bank.open


# ── mflux2: five generation paths ────────────────────────────────────────────

PATHS = {
    "single": ({"n": 1}, False),
    "batch": ({"n": 2}, False),
    "edit": ({"n": 1, "edit_mode": True, "images": True}, False),
    "sse-single": ({"n": 1}, True),
    "sse-batch": ({"n": 2}, True),
    "sse-edit": ({"n": 1, "edit_mode": True, "images": True}, True),
}


@pytest.fixture
def klein(mflux2, monkeypatch):  # noqa: F811
    model, bank = FakeKlein(mflux2), FakeBank()
    made = []
    monkeypatch.setattr(mflux2, "_model", model)
    monkeypatch.setattr(mflux2, "_sliders", REGISTRY)
    monkeypatch.setattr(mflux2, "_bank", None)
    monkeypatch.setattr(mflux2, "SliderBank", lambda *a: made.append(a) or bank)

    def post(path: str, **body):
        fields, sse = PATHS[path]
        fields = dict(fields)
        if fields.get("images"):
            fields["images"] = [_png_b64(32, 32)]
            mflux2._model_mode = "edit"
        client = TestClient(mflux2.app, raise_server_exceptions=False)
        return client.post(f"/v1/images/generations{'?sse=true' if sse else ''}",
                           json={"prompt": "cat", "steps": 1, **fields, **body}), sse

    return SimpleNamespace(w=mflux2, model=model, bank=bank, made=made, post=post)


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_applies_sliders_on_every_path(klein, path):
    seen = _record(klein.model, klein.bank)
    r, sse = klein.post(path, sliders=WANT)
    data = _result(r, sse)
    assert klein.bank.scopes == [APPLIED] and not klein.bank.open
    assert seen == [(True, "cat xTok")] * len(data)
    assert {d["revised_prompt"] for d in data} == {"cat xTok"}
    assert klein.made == [(klein.model, REGISTRY, sliders.FLUX2)]


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_without_sliders_builds_no_bank(klein, path):
    r, sse = klein.post(path)
    _result(r, sse)
    assert klein.made == []


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_applies_toggles_on_every_path(klein, path):
    seen = _record(klein.model, klein.bank)
    r, sse = klein.post(path, sliders=WANT, toggles=TOGGLE)
    data = _result(r, sse)
    assert klein.bank.scopes == [APPLIED_ALL] and not klein.bank.open
    assert seen == [(True, "cat xTok xGrain")] * len(data)


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_with_toggles_off_builds_no_bank(klein, path):
    r, sse = klein.post(path, toggles={"grain": False})
    _result(r, sse)
    assert klein.made == []


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_rejects_bad_toggles_before_writing_files(klein, path, tmp_path, monkeypatch):
    monkeypatch.setattr(klein.w.tempfile, "tempdir", str(tmp_path))
    r, _ = klein.post(path, toggles={"grain": "yes"})
    assert r.status_code == 400
    assert klein.model.calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_reports_a_broken_slider_on_every_path(klein, path, tmp_path, monkeypatch):
    monkeypatch.setattr(klein.w.tempfile, "tempdir", str(tmp_path))
    klein.bank.error = LOAD_ERROR
    r, sse = klein.post(path, sliders=WANT)
    _assert_load_error(r, sse)
    assert klein.model.calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_rejects_bad_sliders_before_writing_files(klein, path, tmp_path, monkeypatch):
    monkeypatch.setattr(klein.w.tempfile, "tempdir", str(tmp_path))
    r, _ = klein.post(path, sliders={"detail": 5})
    assert r.status_code == 400
    assert klein.model.calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", PATHS)
def test_mflux2_closes_the_scope_when_generation_fails(klein, path):
    klein.model.error = RuntimeError("boom")
    r, sse = klein.post(path, sliders=WANT)
    assert klein.bank.scopes == [APPLIED] and not klein.bank.open
    if sse:
        last = _sse_events(r.text)[-1]
        assert last["type"] == "error" and "boom" in last["message"]


def test_mflux2_mode_switch_drops_the_bank(klein, monkeypatch):
    for name, attr in (("txt2img.flux2_klein", "Flux2Klein"), ("edit.flux2_klein_edit", "Flux2KleinEdit")):
        module = types.ModuleType(f"mflux.models.flux2.variants.{name}")
        setattr(module, attr, lambda **kw: object())
        monkeypatch.setitem(sys.modules, module.__name__, module)
    config = types.ModuleType("mflux.models.common.config.model_config")
    config.ModelConfig = SimpleNamespace(from_name=lambda name: name)
    monkeypatch.setitem(sys.modules, config.__name__, config)
    monkeypatch.setattr(klein.w, "_bank", klein.bank)
    klein.w._ensure_mode("txt2img")
    assert klein.w._bank is klein.bank
    klein.w._ensure_mode("edit")
    assert klein.w._bank is None
