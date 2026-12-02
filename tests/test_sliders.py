"""Slider LoRAs without weights: registry config, backend argv, router gate and request rules.

The adapter handling itself runs against real mlx/mflux in test_mflux_sliders_env.py.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_sliders.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mlx_server import router
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig, ServerConfig, SliderDef, ToggleDef, load_config

# Wrapper-side modules import their siblings by plain name (the script dir is on sys.path when run).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _mflux_sliders as sliders  # noqa: E402

SLIDER_BACKENDS = {"mflux2", "mflux-ideogram", "krea2"}


def _def(**kw) -> dict:
    return {"path": "/loras/a.safetensors", "min": -2, "max": 2, **kw}


def _toggle(**kw) -> dict:
    return {"path": "/loras/t.safetensors", **kw}


def _config(model_sliders=("detail",), backend="krea2", registry=None,
            model_toggles=(), toggles=None) -> ServerConfig:
    return ServerConfig(
        sliders=registry if registry is not None else {"detail": _def()},
        toggles=toggles or {},
        models=[ModelConfig(name="img", source="krea-2", backend=backend, sliders=list(model_sliders),
                            toggles=list(model_toggles))],
    )


# ── registry ─────────────────────────────────────────────────────────────────

def test_path_is_expanded_to_an_absolute_path():
    slider = SliderDef(**_def(path="~/loras/a.safetensors"))
    assert slider.path == str(Path.home() / "loras/a.safetensors")


@pytest.mark.parametrize("bad", [
    {"path": "loras/a.safetensors"},          # relative: the server's cwd is not the user's
    {"path": "org/repo:a.safetensors"},       # no downloads
    {"path": "/loras/a.ckpt"},
    {"min": 0.5}, {"max": -0.5},              # 0 (= off) must be inside the range
    {"min": 0, "max": 0},
    {"min": float("-inf")}, {"max": float("nan")},
    {"trigger": "   "},
    {"scale": 1.0},                           # unknown key
])
def test_registry_rejects_bad_definitions(bad):
    with pytest.raises(ValidationError):
        SliderDef(**_def(**bad))


def test_registry_requires_a_range():
    with pytest.raises(ValidationError):
        SliderDef(path="/loras/a.safetensors")


def test_label_is_stripped_and_not_blank():
    assert SliderDef(**_def(label=" Detail ")).label == "Detail"
    assert ToggleDef(**_toggle(label=" Grain ")).label == "Grain"
    with pytest.raises(ValueError):
        SliderDef(**_def(label="  "))


def test_trigger_is_stripped():
    assert SliderDef(**_def(trigger=" abc ")).trigger == "abc"


@pytest.mark.parametrize("bad_id", ["", "-x", "a b", "a/b"])
def test_registry_rejects_bad_ids(bad_id):
    with pytest.raises(ValidationError, match="slider id"):
        _config(model_sliders=(), registry={bad_id: _def()})


def test_model_may_only_reference_known_sliders():
    with pytest.raises(ValidationError, match="unknown slider.*nope"):
        _config(model_sliders=("nope",))


def test_model_may_not_list_a_slider_twice():
    with pytest.raises(ValidationError, match="more than once"):
        _config(model_sliders=("detail", "detail"))


@pytest.mark.parametrize("backend", ["mflux", "moss-image", "qwen-image-21", "flux3-klein", "mlx-lm"])
def test_backends_without_slider_support_reject_them(backend):
    with pytest.raises(ValidationError, match="does not support sliders"):
        _config(backend=backend)


def test_exactly_these_backends_support_sliders():
    assert {name for name, b in BACKENDS.items() if b.supports_sliders} == SLIDER_BACKENDS


# ── registry: toggles ────────────────────────────────────────────────────────

def test_a_toggle_defaults_to_full_strength():
    assert ToggleDef(**_toggle()).scale == 1.0


def test_a_toggle_may_have_a_negative_scale_and_a_trigger():
    toggle = ToggleDef(**_toggle(scale=-0.5, trigger=" tok "))
    assert (toggle.scale, toggle.trigger) == (-0.5, "tok")


@pytest.mark.parametrize("bad", [
    {"path": "loras/t.safetensors"}, {"path": "org/repo:t.safetensors"}, {"path": "/loras/t.ckpt"},
    {"scale": 0}, {"scale": float("nan")}, {"scale": float("inf")},
    {"trigger": "  "},
    {"min": -1}, {"max": 1},                  # a toggle has no range
])
def test_registry_rejects_bad_toggles(bad):
    with pytest.raises(ValidationError):
        ToggleDef(**_toggle(**bad))


def test_model_may_reference_toggles():
    cfg = _config(model_sliders=(), toggles={"grain": _toggle(scale=0.8)}, model_toggles=("grain",))
    assert [(i, d.scale) for i, d in cfg.models[0].toggle_defs()] == [("grain", 0.8)]


def test_model_may_only_reference_known_toggles():
    with pytest.raises(ValidationError, match="unknown toggle.*nope"):
        _config(model_toggles=("nope",))


def test_model_may_not_list_a_toggle_twice():
    with pytest.raises(ValidationError, match="more than once"):
        _config(toggles={"t": _toggle()}, model_toggles=("t", "t"))


@pytest.mark.parametrize("bad_id", ["", "-x", "a b", "a/b"])
def test_registry_rejects_bad_toggle_ids(bad_id):
    with pytest.raises(ValidationError, match="toggle id"):
        _config(model_sliders=(), toggles={bad_id: _toggle()})


def test_slider_and_toggle_ids_share_one_namespace():
    # The wrapper caches loaded files per id.
    with pytest.raises(ValidationError, match="both a slider and a toggle.*detail"):
        _config(toggles={"detail": _toggle()})


@pytest.mark.parametrize("backend", ["mflux", "moss-image", "qwen-image-21", "flux3-klein", "mlx-lm"])
def test_backends_without_slider_support_reject_toggles(backend):
    with pytest.raises(ValidationError, match="does not support"):
        _config(model_sliders=(), backend=backend, toggles={"t": _toggle()}, model_toggles=("t",))


def test_unresolved_toggles_are_never_silently_dropped():
    lone = ModelConfig(name="img", source="krea-2", backend="krea2", toggles=["t"])
    with pytest.raises(ValueError, match="ServerConfig"):
        lone.toggle_defs()


def test_load_config_reads_the_registry(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "sliders:\n  detail: {path: /loras/a.safetensors, min: -2, max: 2}\n"
        "models:\n  - {name: img, source: krea-2, backend: krea2, sliders: [detail]}\n"
    )
    cfg = load_config(path)
    assert list(cfg.sliders) == ["detail"]
    assert [d.path for _, d in cfg.models[0].slider_defs()] == ["/loras/a.safetensors"]


def test_load_config_reads_the_toggle_registry(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "toggles:\n  grain: {path: /loras/t.safetensors, scale: 0.8, trigger: tok}\n"
        "models:\n  - {name: img, source: krea-2, backend: krea2, toggles: [grain]}\n"
    )
    cfg = load_config(path)
    assert [(i, d.scale) for i, d in cfg.models[0].toggle_defs()] == [("grain", 0.8)]


def test_load_config_accepts_an_empty_registry_key(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("sliders:\ntoggles:\nmodels: []\n")
    cfg = load_config(path)
    assert cfg.sliders == {} and cfg.toggles == {}


def test_example_slider_block_is_valid_once_uncommented():
    import re

    import yaml

    text = (Path(__file__).resolve().parent.parent / "config" / "models.example.yaml").read_text()
    block = text.split("# ── Slider and toggle LoRAs")[1].split("\nmodels:")[0]
    start = block.index("# sliders:")
    lines = [re.sub(r"^# ?", "", line) for line in block[start:].splitlines() if line.startswith("#")]
    loaded = yaml.safe_load("\n".join(lines))
    registry, toggles = loaded["sliders"], loaded["toggles"]
    cfg = _config(model_sliders=tuple(registry), registry=registry,
                  toggles=toggles, model_toggles=tuple(toggles))
    assert [i for i, _ in cfg.models[0].slider_defs()] == ["detail", "realism"]
    assert [i for i, _ in cfg.models[0].toggle_defs()] == ["film-grain", "identity-edit", "general-edit"]
    identity = dict(cfg.models[0].toggle_defs())["identity-edit"]
    assert (identity.group, identity.scale_shared, identity.edit.ref_boost) == ("krea2-edit", 0.6, 2.0)


# ── backend argv ─────────────────────────────────────────────────────────────

def _argv(backend, cfg: ServerConfig, monkeypatch) -> list[str]:
    monkeypatch.setattr(type(BACKENDS[backend]), "python", lambda self: "python")
    return cfg.models[0].server_args()


@pytest.mark.parametrize("backend", sorted(SLIDER_BACKENDS))
def test_argv_carries_the_models_sliders_in_config_order(backend, monkeypatch):
    registry = {"a": _def(trigger="tok"), "b": _def(path="/loras/b.safetensors"), "unused": _def()}
    cfg = _config(model_sliders=("b", "a"), backend=backend, registry=registry)
    argv = _argv(backend, cfg, monkeypatch)
    sent = json.loads(argv[argv.index("--sliders") + 1])
    assert sent == [
        {"id": "b", "path": "/loras/b.safetensors", "min": -2.0, "max": 2.0},
        {"id": "a", "path": "/loras/a.safetensors", "min": -2.0, "max": 2.0, "trigger": "tok"},
    ]


def test_argv_has_no_slider_flag_without_sliders(monkeypatch):
    assert "--sliders" not in _argv("krea2", _config(model_sliders=()), monkeypatch)



def test_argv_lists_toggles_after_the_sliders(monkeypatch):
    cfg = _config(model_sliders=("detail",), toggles={"grain": _toggle(scale=0.8, trigger="tk",
                                                                      description="Grain")},
                  model_toggles=("grain",))
    argv = _argv("krea2", cfg, monkeypatch)
    sent = json.loads(argv[argv.index("--sliders") + 1])
    assert sent == [
        {"id": "detail", "path": "/loras/a.safetensors", "min": -2.0, "max": 2.0},
        {"id": "grain", "path": "/loras/t.safetensors", "scale": 0.8, "trigger": "tk"},
    ]


def test_a_model_with_only_toggles_still_gets_the_flag(monkeypatch):
    cfg = _config(model_sliders=(), toggles={"grain": _toggle()}, model_toggles=("grain",))
    argv = _argv("krea2", cfg, monkeypatch)
    assert json.loads(argv[argv.index("--sliders") + 1]) == [
        {"id": "grain", "path": "/loras/t.safetensors", "scale": 1.0}]


def test_unresolved_sliders_are_never_silently_dropped(monkeypatch):
    monkeypatch.setattr(type(BACKENDS["krea2"]), "python", lambda self: "python")
    lone = ModelConfig(name="img", source="krea-2", backend="krea2", sliders=["detail"])
    with pytest.raises(ValueError, match="ServerConfig"):
        lone.server_args()


# ── router ───────────────────────────────────────────────────────────────────

class _Memory:
    before_stop = None

    def __init__(self):
        self.started: list[str] = []

    async def ensure_model_ready(self, name: str) -> None:
        self.started.append(name)

    def mark_busy(self, name: str) -> None: ...
    def mark_idle(self, name: str) -> None: ...


@pytest.fixture
def routed(monkeypatch):
    cfg = ServerConfig(
        sliders={"detail": _def(trigger="tok", label="Det", description="Detail"), "other": _def()},
        toggles={"grain": _toggle(scale=0.8, trigger="tk", label="Gr", description="Grain")},
        models=[
            ModelConfig(name="with", source="krea-2", backend="krea2", sliders=["detail"]),
            ModelConfig(name="toggled", source="krea-2", backend="krea2", toggles=["grain"]),
            ModelConfig(name="without", source="krea-2", backend="krea2"),
            ModelConfig(name="legacy", source="schnell", backend="mflux"),
            ModelConfig(name="llm", source="org/llm", backend="mlx-lm"),
        ],
    )
    memory = _Memory()
    forwarded: list[dict] = []

    def handler(request):
        forwarded.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    real = httpx.AsyncClient
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", memory)
    monkeypatch.setattr(router.httpx, "AsyncClient",
                        lambda *a, **k: real(transport=httpx.MockTransport(handler), **k))
    return TestClient(router.app), memory, forwarded


@pytest.mark.parametrize("model", ["without", "legacy"])
@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/images/edits"])
def test_router_rejects_sliders_before_starting_the_model(routed, model, path):
    client, memory, forwarded = routed
    r = client.post(path, json={"model": model, "prompt": "p", "sliders": {"detail": 1}})
    assert r.status_code == 400
    assert "no sliders" in r.json()["error"]["message"]
    assert memory.started == [] and forwarded == []


@pytest.mark.parametrize("empty", [None, {}])
def test_router_lets_empty_sliders_through(routed, empty):
    client, memory, _ = routed
    r = client.post("/v1/images/generations", json={"model": "without", "prompt": "p", "sliders": empty})
    assert r.status_code == 200 and memory.started == ["without"]


def test_router_forwards_sliders_untouched(routed):
    client, _, forwarded = routed
    # Values (even invalid ones) are the wrapper's business.
    r = client.post("/v1/images/generations", json={"model": "with", "prompt": "p", "sliders": {"zzz": 9}})
    assert r.status_code == 200
    assert forwarded[0]["sliders"] == {"zzz": 9}


def test_router_ignores_a_sliders_field_on_non_image_models(routed):
    client, memory, _ = routed
    r = client.post("/v1/chat/completions", json={"model": "llm", "messages": [], "sliders": {"a": 1}})
    assert r.status_code == 200 and memory.started == ["llm"]


def test_models_list_describes_sliders_without_paths(routed):
    client, _, _ = routed
    r = client.get("/v1/models")
    by_id = {m["id"]: m for m in r.json()["data"]}
    assert by_id["with"]["sliders"] == [
        {"id": "detail", "min": -2.0, "max": 2.0, "trigger": "tok", "label": "Det", "description": "Detail"}]
    assert "sliders" not in by_id["without"] and "sliders" not in by_id["llm"]
    assert "/loras/" not in r.text


@pytest.mark.parametrize("model", ["with", "without", "legacy"])
@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/images/edits"])
def test_router_rejects_toggles_before_starting_the_model(routed, model, path):
    client, memory, forwarded = routed
    r = client.post(path, json={"model": model, "prompt": "p", "toggles": {"grain": True}})
    assert r.status_code == 400
    assert "no toggles" in r.json()["error"]["message"]
    assert memory.started == [] and forwarded == []


def test_router_rejects_sliders_on_a_model_that_only_has_toggles(routed):
    client, memory, _ = routed
    r = client.post("/v1/images/generations", json={"model": "toggled", "prompt": "p", "sliders": {"a": 1}})
    assert r.status_code == 400 and "no sliders" in r.json()["error"]["message"]
    assert memory.started == []


@pytest.mark.parametrize("empty", [None, {}])
def test_router_lets_empty_toggles_through(routed, empty):
    client, memory, _ = routed
    r = client.post("/v1/images/generations", json={"model": "without", "prompt": "p", "toggles": empty})
    assert r.status_code == 200 and memory.started == ["without"]


def test_router_forwards_toggles_untouched(routed):
    client, _, forwarded = routed
    r = client.post("/v1/images/generations", json={"model": "toggled", "prompt": "p", "toggles": {"zzz": 9}})
    assert r.status_code == 200 and forwarded[0]["toggles"] == {"zzz": 9}


def test_models_list_describes_toggles_without_paths(routed):
    client, _, _ = routed
    by_id = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
    assert by_id["toggled"]["toggles"] == [{"id": "grain", "scale": 0.8, "trigger": "tk", "label": "Gr", "description": "Grain"}]
    assert "sliders" not in by_id["toggled"] and "toggles" not in by_id["with"]
    assert "/loras/" not in client.get("/v1/models").text


# ── wrapper side: argument ───────────────────────────────────────────────────

def _spec(tmp_path, **kw) -> dict:
    path = tmp_path / f"{kw.get('id', 'a')}.safetensors"
    path.write_bytes(b"x")
    return {"id": "a", "path": str(path), "min": -2.0, "max": 2.0, **kw}


def test_load_sliders_keeps_the_order(tmp_path):
    loaded = sliders.load_sliders(json.dumps([_spec(tmp_path, id="b", trigger="t"), _spec(tmp_path)]))
    assert list(loaded) == ["b", "a"]
    assert (loaded["b"].trigger, loaded["a"].trigger) == ("t", None)


def test_load_sliders_fails_on_a_missing_file(tmp_path):
    spec = {"id": "gone", "path": str(tmp_path / "gone.safetensors"), "min": -1, "max": 1}
    with pytest.raises(sliders.SliderLoadError, match="gone"):
        sliders.load_sliders(json.dumps([spec]))


def test_load_sliders_reads_toggles_with_their_scale(tmp_path):
    spec = _spec(tmp_path, id="t")
    for key in ("min", "max"):
        del spec[key]
    loaded = sliders.load_sliders(json.dumps([_spec(tmp_path), {**spec, "scale": 0.7, "trigger": "tk"}]))
    assert list(loaded) == ["a", "t"]
    assert (loaded["a"].scale, loaded["t"].scale, loaded["t"].trigger) == (None, 0.7, "tk")


# ── wrapper side: request rules ──────────────────────────────────────────────

def _registry(*specs: tuple[str, str | None]) -> dict:
    return {i: sliders.Slider(i, Path(f"/loras/{i}.safetensors"), -2.0, 1.0, trigger) for i, trigger in specs}


def _prepare(raw, prompt="a cat", registry=None, family=sliders.KREA2):
    return sliders.prepare(raw, prompt, registry if registry is not None else _registry(("a", None), ("b", None)),
                           family)


def _active(selection) -> list[tuple[str, float]]:
    return [(s.id, v) for s, v in selection.active]


@pytest.mark.parametrize("raw", [None, {}])
def test_no_sliders_means_nothing_happens(raw):
    selection = _prepare(raw, registry={}, family=None)
    assert selection.active == () and selection.prompt == "a cat"


def test_active_sliders_follow_the_config_order():
    assert _active(_prepare({"b": -2, "a": 0.5})) == [("a", 0.5), ("b", -2.0)]


@pytest.mark.parametrize("zero", [0, 0.0, -0.0])
def test_zero_is_off(zero):
    selection = _prepare({"a": zero}, registry=_registry(("a", "tok")))
    assert selection.active == () and selection.prompt == "a cat"


@pytest.mark.parametrize("raw,word", [
    ([1], "object"), ("a", "object"), (1, "object"), (False, "object"), ([], "object"),
    ({"nope": 1}, "nope"),
    ({"a": "1"}, "number"), ({"a": True}, "number"), ({"a": None}, "number"), ({"a": [1]}, "number"),
    ({"a": 1.01}, "between -2.0 and 1.0"), ({"a": -2.01}, "between"),
    ({"a": float("nan")}, "between"), ({"a": float("inf")}, "between"), ({"a": 10**400}, "between"),
    ({"nope": 0}, "nope"),
])
def test_bad_requests_are_rejected(raw, word):
    with pytest.raises(sliders.SliderRequestError, match=word):
        _prepare(raw)


@pytest.mark.parametrize("registry,family", [({}, sliders.KREA2), (None, None)])
def test_a_model_without_sliders_rejects_them(registry, family):
    with pytest.raises(sliders.SliderRequestError, match="no sliders"):
        sliders.prepare({"a": 1}, "p", registry, family)


def test_error_classes_map_to_400_and_500():
    # _mflux_image_app turns every ValueError into a 400; a broken server file must not be one.
    assert issubclass(sliders.SliderRequestError, ValueError)
    assert not issubclass(sliders.SliderLoadError, ValueError)


# ── wrapper side: triggers ───────────────────────────────────────────────────

def _triggered(prompt, raw=None, triggers=(("a", "xTok"),), family=sliders.KREA2) -> str:
    return sliders.prepare(raw or {"a": 1}, prompt, _registry(*triggers), family).prompt


def test_trigger_is_appended():
    assert _triggered("a cat  ") == "a cat xTok"


def test_trigger_is_appended_for_negative_values_too():
    assert _triggered("a cat", raw={"a": -1}) == "a cat xTok"


@pytest.mark.parametrize("prompt", ["xTok a cat", "a cat, xTok.", "a (xTok) cat"])
def test_a_trigger_already_in_the_prompt_is_not_repeated(prompt):
    assert _triggered(prompt) == prompt


def test_a_trigger_inside_another_word_does_not_count():
    assert _triggered("a xToken") == "a xToken xTok"


def test_a_trigger_with_punctuation_is_matched_literally():
    assert _triggered("a <s> cat", triggers=(("a", "<s>"),)) == "a <s> cat"


def test_shared_and_distinct_triggers_in_config_order():
    triggers = (("a", "one"), ("b", "two"), ("c", "one"))
    assert _triggered("p", raw={"c": 1, "b": 1, "a": 1}, triggers=triggers) == "p one two"


def test_json_caption_without_the_trigger_is_rejected():
    caption = json.dumps({"high_level_description": "a cat"})
    with pytest.raises(sliders.SliderRequestError, match="xTok.*caption"):
        _triggered(f"  {caption}", family=sliders.IDEOGRAM4)


def test_json_caption_with_the_trigger_is_untouched():
    caption = json.dumps({"high_level_description": "a cat, xTok"})
    assert _triggered(caption, family=sliders.IDEOGRAM4) == caption


@pytest.mark.parametrize("prompt", ["{not json", "a cat"])
def test_ideogram_appends_to_anything_that_is_not_a_json_caption(prompt):
    assert _triggered(prompt, family=sliders.IDEOGRAM4) == f"{prompt} xTok"


def test_other_families_treat_json_as_text():
    assert _triggered('{"a": 1}') == '{"a": 1} xTok'


# ── wrapper side: toggles ────────────────────────────────────────────────────

def _toggles(*specs: tuple[str, float, str | None]) -> dict:
    return {i: sliders.Slider(i, Path(f"/loras/{i}.safetensors"), trigger=trigger, scale=scale)
            for i, scale, trigger in specs}


def _mixed(**kw) -> dict:
    # Sliders first, then toggles: the order the backend writes `--sliders`.
    return {**_registry(("a", None), ("b", None)), **_toggles(("t", 0.8, None), ("u", -1.0, None)), **kw}


def _prep(sliders_raw=None, toggles_raw=None, prompt="a cat", registry=None, family=sliders.KREA2):
    return sliders.prepare(sliders_raw, prompt, registry if registry is not None else _mixed(), family,
                           toggles=toggles_raw)


def test_a_true_toggle_is_applied_at_its_configured_scale():
    assert _active(_prep(toggles_raw={"t": True, "u": True})) == [("t", 0.8), ("u", -1.0)]


def test_false_and_missing_toggles_are_off():
    selection = _prep(toggles_raw={"t": False}, registry=_toggles(("t", 0.8, "tk"), ("u", 1.0, "uk")))
    assert selection.active == () and selection.prompt == "a cat"


@pytest.mark.parametrize("raw,word", [
    ([True], "object"), ("t", "object"), (True, "object"), (1, "object"),
    ({"nope": True}, "nope"), ({"nope": False}, "nope"),
    ({"t": 1}, "true or false"), ({"t": 0}, "true or false"), ({"t": 1.0}, "true or false"),
    ({"t": "true"}, "true or false"), ({"t": None}, "true or false"), ({"t": [True]}, "true or false"),
    ({"a": True}, "slider"),            # a slider named as a toggle
])
def test_bad_toggle_requests_are_rejected(raw, word):
    with pytest.raises(sliders.SliderRequestError, match=word):
        _prep(toggles_raw=raw)


def test_a_toggle_named_as_a_slider_points_to_the_right_field():
    with pytest.raises(sliders.SliderRequestError, match="'t' is a toggle"):
        _prep(sliders_raw={"t": 1})


def test_sliders_and_toggles_combine_in_configuration_order():
    selection = _prep(sliders_raw={"b": -1, "a": 0.5}, toggles_raw={"u": True, "t": True})
    assert _active(selection) == [("a", 0.5), ("b", -1.0), ("t", 0.8), ("u", -1.0)]


def test_a_model_without_toggles_rejects_them():
    for registry, family in ((_registry(("a", None)), sliders.KREA2), ({}, sliders.KREA2), (None, None)):
        with pytest.raises(sliders.SliderRequestError, match="no toggles"):
            _prep(toggles_raw={"t": True}, registry=registry, family=family)


def test_a_model_with_only_toggles_rejects_sliders():
    with pytest.raises(sliders.SliderRequestError, match="no sliders"):
        _prep(sliders_raw={"a": 1}, registry=_toggles(("t", 0.8, None)))


@pytest.mark.parametrize("empty", [None, {}])
def test_empty_toggles_are_nothing(empty):
    assert _prep(toggles_raw=empty, registry={}, family=None).active == ()


def test_toggle_triggers_are_appended_once_with_slider_triggers():
    registry = {**_registry(("a", "one")), **_toggles(("t", 1.0, "one"), ("u", 1.0, "two"))}
    selection = _prep(sliders_raw={"a": 1}, toggles_raw={"t": True, "u": True}, registry=registry)
    assert selection.prompt == "a cat one two"


def test_a_json_caption_needs_the_toggle_trigger_too():
    caption = json.dumps({"high_level_description": "a cat"})
    with pytest.raises(sliders.SliderRequestError, match="toggle 't'.*caption"):
        _prep(toggles_raw={"t": True}, prompt=caption, registry=_toggles(("t", 1.0, "xTok")),
              family=sliders.IDEOGRAM4)
