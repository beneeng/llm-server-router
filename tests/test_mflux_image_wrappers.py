"""Image wrappers on mflux 0.24 (krea2, moss-image, qwen-image-21 and the mflux2 port),
driven through FastAPI with a fake model: no mflux, no weights.

What the real mflux classes accept is checked separately, against the installed
image env, by tests/test_mflux_image_env.py.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_mflux_image_wrappers.py -v
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import io
import json
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Wrappers import their siblings by plain name (the script dir is on sys.path when run).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _mflux_image_app as core  # noqa: E402
import flux3_wrapper  # noqa: E402
import krea2_wrapper  # noqa: E402
import moss_image_wrapper  # noqa: E402
import qwen21_wrapper  # noqa: E402

SPECS = {s.label: s for s in (
    flux3_wrapper.SPEC, krea2_wrapper.SPEC, moss_image_wrapper.SPEC, qwen21_wrapper.SPEC)}


# ── fakes ────────────────────────────────────────────────────────────────────

class FakeRegistry:
    def __init__(self):
        self.callbacks = []

    def register(self, cb):
        self.callbacks.append(cb)


class FakeModel:
    """Mimics an mflux model: runs the callbacks like GenerationContext does."""

    def __init__(self, raw=False, error=None, default_steps=3, black=False):
        self.black = black
        self.callbacks = FakeRegistry()
        self.calls: list[dict] = []
        self.raw = raw
        self.error = error
        self.default_steps = default_steps
        self.image_existed: list[bool] = []

    def generate_image(self, seed, prompt, **kw):
        self.calls.append({"seed": seed, "prompt": prompt, **kw})
        if kw.get("image_path"):
            paths = kw["image_path"]
            self.image_existed.extend(Path(p).exists() for p in ([paths] if isinstance(paths, str) else paths))
        self.image_existed.extend(Path(p).exists() for p in kw.get("image_paths", ()))
        if self.error:
            raise self.error
        steps = kw.get("num_inference_steps", self.default_steps)
        config = SimpleNamespace(num_inference_steps=steps, init_time_step=0)
        for cb in self.callbacks.callbacks:
            cb.call_before_loop(seed=seed, prompt=prompt, latents=None, config=config)
        for t in range(steps):
            for cb in self.callbacks.callbacks:
                cb.call_in_loop(t=t, seed=seed, prompt=prompt, latents=None, config=config, time_steps=None)
        img = Image.new("RGB", (kw.get("width", 32), kw.get("height", 32)), (0, 0, 0) if self.black else (seed % 256, 1, 0))
        return img if self.raw else SimpleNamespace(image=img)


def _client(label: str, model: FakeModel) -> TestClient:
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    return TestClient(core.create_app(SPECS[label], model, executor, "alias"))


def _png_b64(w: int, h: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (0, 128, 0)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _sse_events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


# ── generation ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", sorted(SPECS))
def test_txt2img_returns_png_and_passes_only_set_fields(label):
    model = FakeModel()
    r = _client(label, model).post("/v1/images/generations", json={"prompt": "apple", "seed": 7})
    assert r.status_code == 200
    assert _decode(r.json()["data"][0]["b64_json"]).format == "PNG"
    # Unset fields fall back to the mflux class defaults, so they are not passed at all.
    assert model.calls == [{"seed": 7, "prompt": "apple"}]


def test_router_defaults_map_to_mflux_kwargs():
    model = FakeModel()
    body = {"prompt": "p", "seed": 1, "steps": 4, "guidance_scale": 2.5, "width": 64, "height": 48,
            "negative_prompt": "blur"}
    r = _client("krea2", model).post("/v1/images/generations", json=body)
    assert r.status_code == 200
    assert model.calls[0] == {"seed": 1, "prompt": "p", "num_inference_steps": 4, "guidance": 2.5,
                              "width": 64, "height": 48, "negative_prompt": "blur"}
    assert _decode(r.json()["data"][0]["b64_json"]).size == (64, 48)


def test_size_string_used_without_width_and_height():
    model = FakeModel()
    _client("moss-image", model).post("/v1/images/generations", json={"prompt": "p", "size": "80x40"})
    assert (model.calls[0]["width"], model.calls[0]["height"]) == (80, 40)


def test_bad_size_is_400():
    r = _client("moss-image", FakeModel()).post("/v1/images/generations", json={"prompt": "p", "size": "big"})
    assert r.status_code == 400


def test_raw_pil_result_is_encoded():
    r = _client("qwen-image-21", FakeModel(raw=True)).post("/v1/images/generations", json={"prompt": "p"})
    assert r.status_code == 200
    assert _decode(r.json()["data"][0]["b64_json"]).size == (32, 32)


@pytest.mark.parametrize("raw", [False, True])
def test_all_black_result_is_an_error_not_an_image(raw):
    # Non-finite pixels are cast to 0, so a numerical failure arrives as a pure black picture.
    r = _client("krea2", FakeModel(black=True, raw=raw)).post("/v1/images/generations", json={"prompt": "p", "seed": 5})
    assert r.status_code == 500
    assert r.json()["error"]["type"] == "server_error"
    assert "seed 5" in r.json()["error"]["message"]


def test_all_black_result_is_an_sse_error_event():
    r = _client("krea2", FakeModel(black=True)).post("/v1/images/generations?sse=true", json={"prompt": "p"})
    last = _sse_events(r.text)[-1]
    assert last["type"] == "error" and "black" in last["message"]


def test_n_generates_consecutive_seeds():
    model = FakeModel()
    r = _client("krea2", model).post("/v1/images/generations", json={"prompt": "p", "seed": 10, "n": 3})
    assert [c["seed"] for c in model.calls] == [10, 11, 12]
    assert len(r.json()["data"]) == 3


def test_family_fields_pass_through():
    moss = FakeModel()
    _client("moss-image", moss).post("/v1/images/generations", json={
        "prompt": "p", "uncond_skip_layers": [20, 22], "step_cache_ratio": 0.3})
    assert moss.calls[0]["uncond_skip_layers"] == (20, 22)
    assert moss.calls[0]["step_cache_ratio"] == 0.3

    krea = FakeModel()
    _client("krea2", krea).post("/v1/images/generations", json={
        "prompt": "p", "pid_decode": True, "pid_degrade_sigma": 0.1, "scheduler": "euler"})
    assert {k: krea.calls[0][k] for k in ("pid_decode", "pid_degrade_sigma", "scheduler")} == {
        "pid_decode": True, "pid_degrade_sigma": 0.1, "scheduler": "euler"}

    qwen = FakeModel()
    _client("qwen-image-21", qwen).post("/v1/images/generations", json={
        "prompt": "p", "scheduler": "linear", "teacache_ratio": 0.2})
    assert qwen.calls[0]["scheduler"] == "linear" and qwen.calls[0]["teacache_ratio"] == 0.2


@pytest.mark.parametrize("label,field,value", [
    ("moss-image", "pid_decode", True),
    ("moss-image", "scheduler", "linear"),
    ("krea2", "uncond_skip_layers", [22]),
    ("qwen-image-21", "pid_decode", True),
])
def test_field_the_family_does_not_take_is_400(label, field, value):
    model = FakeModel()
    r = _client(label, model).post("/v1/images/generations", json={"prompt": "p", field: value})
    assert r.status_code == 400
    assert field in r.json()["error"]["message"]
    assert model.calls == []


def test_mflux_value_error_is_400_with_its_message():
    model = FakeModel(error=ValueError("Qwen-Image-2.1-Turbo needs 4 steps"))
    r = _client("qwen-image-21", model).post("/v1/images/generations", json={"prompt": "p", "steps": 30})
    assert r.status_code == 400
    assert r.json()["error"]["message"] == "Qwen-Image-2.1-Turbo needs 4 steps"


# ── editing ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", ["qwen-image-21"])  # krea2 edits need an edit toggle: test_krea2_edit_request.py
@pytest.mark.parametrize("path", ["/v1/images/edits", "/v1/images/generations"])
def test_edit_renders_at_the_input_size(label, path):
    model = FakeModel()
    body = {"prompt": "make it blue", "images": [_png_b64(96, 48)], "image_strength": 0.6,
            "width": 1024, "height": 1024}  # router defaults must not win over the input
    r = _client(label, model).post(path, json=body)
    assert r.status_code == 200
    call = model.calls[0]
    assert (call["width"], call["height"]) == (96, 48)
    assert call["image_strength"] == 0.6
    assert model.image_existed == [True]
    assert not Path(call["image_path"]).exists()  # temp file cleaned up
    assert _decode(r.json()["data"][0]["b64_json"]).size == (96, 48)


@pytest.mark.parametrize("path,body", [
    ("/v1/images/edits", {"prompt": "p", "images": ["x"]}),
    ("/v1/images/edits", {"prompt": "p"}),
    ("/v1/images/generations", {"prompt": "p", "images": ["x"]}),
])
def test_moss_rejects_editing(path, body):
    if "images" in body:
        body["images"] = [_png_b64(16, 16)]
    model = FakeModel()
    r = _client("moss-image", model).post(path, json=body)
    assert r.status_code == 400
    assert "does not support image editing" in r.json()["error"]["message"]
    assert model.calls == []


@pytest.mark.parametrize("body,message", [
    ({"prompt": "p"}, "needs at least one image"),
    ({"prompt": "p", "images": ["not base64!"]}, "not valid base64"),
    ({"prompt": "p", "images": [base64.b64encode(b"text").decode()]}, "not a readable image"),
])
def test_bad_edit_input_is_400(body, message):
    r = _client("qwen-image-21", FakeModel()).post("/v1/images/edits", json=body)
    assert r.status_code == 400
    assert message in r.json()["error"]["message"]


def test_image_strength_without_image_is_400():
    r = _client("krea2", FakeModel()).post("/v1/images/generations", json={"prompt": "p", "image_strength": 0.5})
    assert r.status_code == 400


# ── SSE ──────────────────────────────────────────────────────────────────────

def test_sse_progress_spans_all_images_and_ends_with_done():
    model = FakeModel()
    r = _client("krea2", model).post("/v1/images/generations?sse=true",
                                     json={"prompt": "p", "n": 2, "steps": 3})
    events = _sse_events(r.text)
    progress = [e for e in events if e["type"] == "progress"]
    assert [e["step"] for e in progress] == [1, 2, 3, 4, 5, 6]
    assert progress[-1]["total"] == 6 and progress[-1]["percent"] == 100
    assert events[-1]["type"] == "done" and len(events[-1]["data"]) == 2


def test_eta_is_measured_between_steps(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(core.time, "time", lambda: clock.now)
    pushed: list[dict] = []
    cb = core.ProgressCallback(1, pushed.append)
    cb.call_before_loop(seed=1, prompt="p", latents=None,
                        config=SimpleNamespace(num_inference_steps=4, init_time_step=0))
    # mflux calls in_loop before a step is evaluated; the encoding before step 1 does not count.
    for t, now in enumerate([160.0, 170.0, 180.0, 190.0]):
        clock.now = now
        cb.call_in_loop(t=t, seed=1, prompt="p", latents=None, config=None, time_steps=None)
    assert [e["eta_seconds"] for e in pushed] == [0, 30.0, 20.0, 10.0]


def test_closing_the_sse_stream_aborts_the_generation():
    """Starlette drops the stream on a disconnect, often before the watcher notices it."""
    gate = threading.Event()

    class Gated(FakeModel):
        steps_run = 0

        def generate_image(self, seed, prompt, **kw):
            config = SimpleNamespace(num_inference_steps=10, init_time_step=0)
            for cb in self.callbacks.callbacks:
                cb.call_before_loop(seed=seed, prompt=prompt, latents=None, config=config)
            for t in range(10):
                if t > 0:
                    assert gate.wait(5)
                for cb in self.callbacks.callbacks:
                    cb.call_in_loop(t=t, seed=seed, prompt=prompt, latents=None, config=config, time_steps=None)
                self.steps_run += 1

    class Connected:
        async def is_disconnected(self):
            return False

    model = Gated()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    app = core.create_app(SPECS["krea2"], model, executor, "alias")
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/v1/images/generations")

    async def run():
        response = await endpoint(core.ImageGenRequest(prompt="p"), Connected(), sse=True)
        await anext(response.body_iterator)
        await response.body_iterator.aclose()
        gate.set()
        await asyncio.get_running_loop().run_in_executor(executor, lambda: None)

    asyncio.run(run())
    assert model.steps_run == 1


def test_sse_value_error_becomes_error_event():
    model = FakeModel(error=ValueError("bad guidance"))
    r = _client("qwen-image-21", model).post("/v1/images/generations?sse=true", json={"prompt": "p"})
    assert _sse_events(r.text) == [{"type": "error", "message": "bad guidance"}]


# ── model loading ────────────────────────────────────────────────────────────

@pytest.fixture
def fake_mflux(monkeypatch):
    """Fake mflux modules for every family's class path plus ModelConfig."""
    made = {}

    def make_class(name):
        class Fake:
            def __init__(self, **kw):
                self.init_kwargs = kw
        Fake.__name__ = name
        return Fake

    for spec in SPECS.values():
        module_name, class_name = spec.model_class.split(":")
        mod = types.ModuleType(module_name)
        setattr(mod, class_name, make_class(class_name))
        monkeypatch.setitem(sys.modules, module_name, mod)
        made[spec.label] = mod
    cfg = types.ModuleType("mflux.models.common.config.model_config")
    cfg.ModelConfig = SimpleNamespace(from_name=lambda name: f"config:{name}")
    monkeypatch.setitem(sys.modules, cfg.__name__, cfg)
    return made


def _load(label, argv):
    spec = SPECS[label]
    args = core.build_parser(spec).parse_args(["--model", "m", "--port", "1", *argv])
    return core.load_model(spec, args).init_kwargs


def test_load_model_passes_common_flags(fake_mflux):
    kw = _load("krea2", ["--quantize", "8", "--model-path", "~/w", "--lora-paths", "~/a.safetensors",
                         "--lora-scales", "0.7"])
    assert kw == {"model_config": "config:m", "quantize": 8, "model_path": str(Path("~/w").expanduser()),
                  "lora_paths": [str(Path("~/a.safetensors").expanduser())], "lora_scales": [0.7]}


def test_moss_bake_lora_defaults_to_the_class_default(fake_mflux):
    assert "bake_lora" not in _load("moss-image", [])
    assert _load("moss-image", ["--bake-lora"])["bake_lora"] is True
    assert _load("moss-image", ["--no-bake-lora"])["bake_lora"] is False


def test_qwen_small_text_encoder_flag(fake_mflux):
    assert "small_text_encoder" not in _load("qwen-image-21", [])
    assert _load("qwen-image-21", ["--small-text-encoder"])["small_text_encoder"] is True


def test_specs_only_declare_known_fields():
    for spec in SPECS.values():
        assert spec.extra_fields <= set(core.EXTRA_FIELDS)
    assert SPECS["moss-image"].supports_edit is False
    assert SPECS["krea2"].supports_edit and SPECS["qwen-image-21"].supports_edit


# ── mflux2 on mflux 0.24 ─────────────────────────────────────────────────────

@pytest.fixture
def mflux2(monkeypatch):
    reg = types.ModuleType("mflux.callbacks.callback_registry")
    reg.CallbackRegistry = FakeRegistry
    monkeypatch.setitem(sys.modules, reg.__name__, reg)
    import mflux2_wrapper as w
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(w, "_mlx_executor", executor)
    monkeypatch.setattr(w, "_model_mode", "txt2img")
    return w


class FakeKlein(FakeModel):
    """mflux 0.24 Flux2Klein surface: no generate_images, no batch_size."""

    def __init__(self, wrapper):
        super().__init__()
        self._w = wrapper
        self.encoded: list[dict] = []

    def generate_image(self, seed, prompt, **kw):
        self._encode_prompt_pair(prompt=prompt, negative_prompt=" ", guidance=kw.get("guidance"))
        steps = kw.get("num_inference_steps", 2)
        for step in range(1, steps + 1):  # what _BatchProgressTqdm.update would relay
            fn = getattr(self._w._tqdm_local, "push_fn", None)
            if fn:
                fn(step, steps)
        return super().generate_image(seed, prompt, **kw)

    def _encode_prompt_pair(self, *, prompt, negative_prompt, guidance):
        self.encoded.append({"prompt": prompt, "negative_prompt": negative_prompt, "guidance": guidance})


def test_mflux2_batch_runs_sequentially(mflux2, monkeypatch):
    model = FakeKlein(mflux2)
    monkeypatch.setattr(mflux2, "_model", model)
    r = TestClient(mflux2.app).post("/v1/images/generations",
                                    json={"prompt": "p", "n": 3, "seed": 5, "steps": 2})
    assert r.status_code == 200
    assert [c["seed"] for c in model.calls] == [5, 6, 7]
    assert len(r.json()["data"]) == 3


def test_mflux2_batch_sse_progress_spans_all_images(mflux2, monkeypatch):
    model = FakeKlein(mflux2)
    monkeypatch.setattr(mflux2, "_model", model)
    r = TestClient(mflux2.app).post("/v1/images/generations?sse=true",
                                    json={"prompt": "p", "n": 2, "steps": 2})
    events = _sse_events(r.text)
    assert [(e["step"], e["total"]) for e in events if e["type"] == "progress"] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert events[-1]["type"] == "done" and len(events[-1]["data"]) == 2
    assert getattr(mflux2._tqdm_local, "push_fn", None) is None


def test_mflux2_negative_prompt_patch_matches_the_0_24_signature(mflux2, monkeypatch):
    model = FakeKlein(mflux2)
    monkeypatch.setattr(mflux2, "_model", model)
    r = TestClient(mflux2.app).post("/v1/images/generations", json={
        "prompt": "p", "negative_prompt": "blurry", "guidance_scale": 4.0, "steps": 1})
    assert r.status_code == 200
    assert model.encoded == [{"prompt": "p", "negative_prompt": "blurry", "guidance": 4.0}]
    # Afterwards the original method is back: mflux's own " " passes through untouched.
    model._encode_prompt_pair(prompt="q", negative_prompt=" ", guidance=4.0)
    assert model.encoded[-1]["negative_prompt"] == " "


# ── FLUX 3 klein: several references, no negative prompt or strength ─────────

@pytest.mark.parametrize("path", ["/v1/images/edits", "/v1/images/generations"])
def test_flux3_edit_passes_all_references_and_leaves_the_size_to_mflux(path):
    model = FakeModel()
    body = {"prompt": "p", "images": [_png_b64(96, 48), _png_b64(32, 32)],
            "width": 1024, "height": 1024}  # router defaults
    r = _client("flux3-klein", model).post(path, json=body)
    assert r.status_code == 200
    call = model.calls[0]
    assert set(call) == {"seed", "prompt", "image_paths"}
    assert [Path(p).suffix for p in call["image_paths"]] == [".png", ".png"]
    assert model.image_existed == [True, True]
    assert not any(Path(p).exists() for p in call["image_paths"])


def test_flux3_txt2img_keeps_the_requested_size():
    model = FakeModel()
    _client("flux3-klein", model).post("/v1/images/generations",
                                       json={"prompt": "p", "seed": 1, "width": 64, "height": 48})
    assert model.calls == [{"seed": 1, "prompt": "p", "width": 64, "height": 48}]


@pytest.mark.parametrize("extra,word", [
    ({"negative_prompt": "blur"}, "negative_prompt"),
    ({"images": ["x"], "image_strength": 0.5}, "image_strength"),
    ({"images": ["x"] * 11}, "10"),
])
def test_flux3_rejects_what_the_model_cannot_do(extra, word):
    model = FakeModel()
    r = _client("flux3-klein", model).post("/v1/images/generations", json={"prompt": "p", **extra})
    assert r.status_code == 400
    assert word in r.json()["error"]["message"]
    assert model.calls == []


@pytest.mark.parametrize("bad", ["not base64!", base64.b64encode(b"no image").decode()])
def test_flux3_bad_second_reference_removes_the_first_temp_file(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(core.tempfile, "tempdir", str(tmp_path))
    r = _client("flux3-klein", FakeModel()).post(
        "/v1/images/edits", json={"prompt": "p", "images": [_png_b64(32, 32), bad]})
    assert r.status_code == 400
    assert "images[1]" in r.json()["error"]["message"]
    assert list(tmp_path.iterdir()) == []


# ── FLUX 3 klein: the unified model class (mflux stubbed) ────────────────────

@pytest.fixture
def flux3_model_cls(monkeypatch):
    class Core:
        def __init__(self, supports_guidance):
            self.model_config = SimpleNamespace(supports_guidance=supports_guidance)
            self.prompt_cache = {}

    class Txt(Core):
        def generate_image(self, **kw):
            return ("txt2img", kw)

    class Edit(Core):
        def generate_image(self, **kw):
            return ("edit", kw)

    for name, attr, cls in (("txt2img.flux3_klein", "Flux3Klein", Txt),
                            ("edit.flux3_klein_edit", "Flux3KleinEdit", Edit)):
        full = f"mflux.models.flux3.variants.{name}"
        parts = full.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
        mod = types.ModuleType(full)
        setattr(mod, attr, cls)
        monkeypatch.setitem(sys.modules, full, mod)
    monkeypatch.delitem(sys.modules, "_mflux_flux3_model", raising=False)
    module, cls_name = flux3_wrapper.SPEC.model_class.split(":")
    yield getattr(__import__(module), cls_name)
    sys.modules.pop("_mflux_flux3_model", None)


def test_flux3_model_picks_the_variant_by_references(flux3_model_cls):
    model = flux3_model_cls(supports_guidance=False)
    kind, kw = model.generate_image(seed=1, prompt="p")
    assert kind == "txt2img" and (kw["width"], kw["height"]) == (1024, 1024)
    kind, kw = model.generate_image(seed=1, prompt="p", image_paths=["a.png"])
    assert kind == "edit" and kw["image_paths"] == ["a.png"]
    assert (kw["width"], kw["height"]) == (None, None)


def test_flux3_distilled_accepts_guidance_and_base_takes_it(flux3_model_cls):
    # mflux drops it on the distilled model; clients that always send it must not get a 400.
    flux3_model_cls(supports_guidance=False).generate_image(seed=1, prompt="p", guidance=1.0)
    _, kw = flux3_model_cls(supports_guidance=True).generate_image(seed=1, prompt="p", guidance=3.5)
    assert kw["guidance"] == 3.5


def test_flux3_prompt_cache_stays_bounded(flux3_model_cls):
    model = flux3_model_cls(supports_guidance=False)
    for i in range(100):
        model.generate_image(seed=1, prompt=str(i))
        model.prompt_cache[str(i)] = object()  # what mflux's _encode_prompt does
    assert len(model.prompt_cache) <= 17


# ── MLX buffer cache ─────────────────────────────────────────────────────────

def test_cache_limit_defaults_to_16_gb_and_is_configurable():
    parser = core.build_parser(krea2_wrapper.SPEC)
    base = ["--model", "krea-2", "--port", "1"]
    assert parser.parse_args(base).cache_limit_gb == 16
    assert parser.parse_args([*base, "--cache-limit-gb", "4.5"]).cache_limit_gb == 4.5
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--cache-limit-gb", "-1"])


@pytest.mark.parametrize("sse", [False, True])
@pytest.mark.parametrize("error", [None, ValueError("bad steps")])
def test_memory_is_reported_after_every_request_on_the_model_thread(sse, error):
    threads: list[int] = []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    model_thread = executor.submit(threading.get_ident).result()
    app = core.create_app(SPECS["krea2"], FakeModel(error=error), executor, "alias",
                          after_request=lambda: threads.append(threading.get_ident()))

    TestClient(app).post(f"/v1/images/generations?sse={str(sse).lower()}", json={"prompt": "p"})

    assert threads == [model_thread]


def test_a_failing_memory_report_does_not_fail_the_request():
    def broken():
        raise RuntimeError("no metal")

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    app = core.create_app(SPECS["krea2"], FakeModel(), executor, "alias", after_request=broken)

    assert TestClient(app).post("/v1/images/generations", json={"prompt": "p"}).status_code == 200


def test_memory_line_names_active_cache_and_peak(monkeypatch, capsys):
    calls = []
    mx = types.ModuleType("mlx.core")
    mx.get_active_memory = lambda: 30 * 2**30
    mx.get_cache_memory = lambda: 16 * 2**30
    mx.get_peak_memory = lambda: 52 * 2**30
    mx.reset_peak_memory = lambda: calls.append("reset")
    package = types.ModuleType("mlx")
    package.core = mx
    monkeypatch.setitem(sys.modules, "mlx", package)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    core.log_memory("krea2")

    assert capsys.readouterr().out == "[krea2] memory: active=30.0G cache=16.0G peak=52.0G\n"
    assert calls == ["reset"]  # the next line's peak is that request's own


@pytest.mark.parametrize("body, status, reason", [
    ({"prompt": "p", "sliders": {"nope": 1}}, 400, "this model has no sliders"),
    ({"prompt": "p", "steps": "many"}, 422, "steps: "),
])
def test_rejections_say_why_in_response_and_log(capsys, body, status, reason):
    resp = _client("krea2", FakeModel()).post("/v1/images/generations", json=body)

    assert resp.status_code == status
    assert reason in resp.json()["error"]["message"]
    assert f"[krea2] error {status}: " in capsys.readouterr().out
