"""Job backends in the registry and config: no ports, strict `video:` block,
and no way to start them as a server."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from mlx_server import cli, manager, router
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig, ServerConfig


def _video(name: str = "vid", **kw) -> ModelConfig:
    kw.setdefault("memory_gb", 20)
    kw.setdefault("video", {"family": "basic"})
    return ModelConfig(name=name, source="org/vid", backend="fake-video", **kw)


def _text(name: str) -> ModelConfig:
    return ModelConfig(name=name, source=f"org/{name}", backend="mlx-lm")


# ── registry ────────────────────────────────────────────────────────────────

def test_only_video_backends_are_job_backends():
    jobs = {name for name, b in BACKENDS.items() if b.kind == "job"}
    assert jobs == {"mlxgen", "ltx", "bernini", "h3"}
    assert all(b.modalities == {"video"} for b in BACKENDS.values() if b.kind == "job")


def test_job_model_is_a_video_model(fake_backend):
    model = _video()
    assert model.is_job
    assert model.modality == "video"
    assert not _text("t").is_job


# ── ports ───────────────────────────────────────────────────────────────────

def test_job_models_get_no_port_and_do_not_shift_server_ports(fake_backend):
    cfg = ServerConfig(base_port=6301, models=[_text("a"), _video(), _text("b")])
    assert [m.port for m in cfg.models] == [6301, 0, 6302]


def test_job_model_cannot_be_used_as_a_server(fake_backend):
    model = _video()
    with pytest.raises(RuntimeError, match="/v1/videos"):
        model.server_args()
    with pytest.raises(RuntimeError, match="/v1/videos"):
        manager.start_model(model)


# ── config validation ───────────────────────────────────────────────────────

def test_job_model_requires_memory_gb(fake_backend):
    with pytest.raises(ValidationError, match="memory_gb"):
        _video(memory_gb=None)


def test_job_model_requires_a_video_block(fake_backend):
    with pytest.raises(ValidationError, match="video"):
        _video(video=None)


def test_family_must_be_one_the_backend_serves(fake_backend):
    with pytest.raises(ValidationError, match="family"):
        _video(video={"family": "nope"})


def test_video_block_is_rejected_on_server_models():
    with pytest.raises(ValidationError, match="video"):
        ModelConfig(name="t", source="s", backend="mlx-lm", video={"family": "basic"})


@pytest.mark.parametrize("field", [{"extra_args": ["--x"]}, {"defaults": {"steps": 4}}])
def test_server_only_fields_are_rejected_on_job_models(fake_backend, field):
    with pytest.raises(ValidationError, match="video"):
        _video(**field)


@pytest.mark.parametrize("video", [
    {"family": "basic", "typo": 1},
    {"family": "basic", "defaults": {"steps": 4}},
    {"family": "basic", "loras": {"a": {"path": "o/r:f.safetensors", "sclae": 1}}},
])
def test_unknown_keys_in_the_video_block_are_rejected(fake_backend, video):
    with pytest.raises(ValidationError):
        _video(video=video)


@pytest.mark.parametrize("lora", [
    {},
    {"high": "o/r:h.safetensors"},
    {"low": "o/r:l.safetensors"},
    {"path": "o/r:f.safetensors", "high": "o/r:h.safetensors", "low": "o/r:l.safetensors"},
])
def test_lora_is_either_one_file_or_a_high_low_pair(fake_backend, lora):
    with pytest.raises(ValidationError, match="path.*high.*low"):
        _video(video={"family": "basic", "loras": {"a": lora}})


@pytest.mark.parametrize("ref", [
    {"default_loras": ["missing"]},
    {"control_loras": {"depth": "missing"}},
])
def test_lora_references_must_exist(fake_backend, ref):
    with pytest.raises(ValidationError, match="missing"):
        _video(video={"family": "basic", **ref})


def test_unknown_control_type_is_rejected(fake_backend):
    lora = {"a": {"path": "o/r:f.safetensors"}}
    with pytest.raises(ValidationError):
        _video(video={"family": "basic", "loras": lora, "control_loras": {"normals": "a"}})


def test_complete_video_block_is_accepted(fake_backend):
    model = _video(video={
        "family": "basic",
        "defaults": {"seconds": 4, "size": "768x448", "fps": 24, "num_inference_steps": 8},
        "loras": {
            "one": {"path": "o/r:f.safetensors", "scale": 0.8},
            "pair": {"high": "o/r:h.safetensors", "low": "o/r:l.safetensors"},
        },
        "default_loras": ["pair"],
        "control_loras": {"depth": "one"},
    })
    assert model.video.defaults.size == "768x448"
    assert model.video.loras["one"].scale == 0.8


@pytest.mark.parametrize("size", ["768", "768x", "ax448", "0x448"])
def test_default_size_must_be_width_x_height(fake_backend, size):
    with pytest.raises(ValidationError, match="size"):
        _video(video={"family": "basic", "defaults": {"size": size}})


# ── router and CLI ──────────────────────────────────────────────────────────

class _ExplodingMemory:
    before_stop = None

    async def ensure_model_ready(self, name: str) -> None:
        raise AssertionError("a job model must never be started by the proxy")


def test_proxy_rejects_job_models(fake_backend, monkeypatch):
    monkeypatch.setattr(router, "_cfg", ServerConfig(models=[_video()]))
    monkeypatch.setattr(router, "_mem", _ExplodingMemory())

    resp = TestClient(router.app).post(
        "/v1/chat/completions", json={"model": "vid", "messages": []}
    )

    assert resp.status_code == 400
    assert "/v1/videos" in resp.json()["error"]["message"]


def _cli(monkeypatch, cfg: ServerConfig, *args: str):
    started: list[str] = []
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "start_model", lambda m: started.append(m.name) or 1)
    monkeypatch.setattr(cli, "start_router", lambda c: 2)
    result = CliRunner().invoke(cli.app, list(args))
    return result, started


def test_start_all_skips_job_models_even_when_not_lazy(fake_backend, monkeypatch):
    cfg = ServerConfig(models=[
        ModelConfig(name="a", source="s", backend="mlx-lm", lazy=False),
        _video(lazy=False),
    ])
    result, started = _cli(monkeypatch, cfg, "start", "--no-wait")
    assert result.exit_code == 0, result.output
    assert started == ["a"]


def test_start_of_a_job_model_is_refused_with_a_hint(fake_backend, monkeypatch):
    result, started = _cli(
        monkeypatch, ServerConfig(models=[_video()]), "start", "--model", "vid", "--no-wait"
    )
    assert result.exit_code == 1
    assert "/v1/videos" in result.output
    assert started == []


def test_status_lists_only_servers(fake_backend):
    cfg = ServerConfig(models=[_text("a"), _video()])
    assert [s.name for s in manager.status_all(cfg)] == ["a", manager.ROUTER_NAME]
