"""Tests for the backend registry (mlx_server/backends.py) and how ModelConfig
resolves to it.

These exercise the pieces that used to be inline in config.server_args() and
router.proxy() — argv construction and request transforms — without starting any
subprocess or model.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_backends.py -v
"""

from pathlib import Path

import pytest

from mlx_server.backends import BACKENDS, MFLUX_PIN, Mflux, MlxAudio, MlxLm, MlxVlm
from mlx_server.config import ModelConfig


# ── registry ────────────────────────────────────────────────────────────────

def test_registry_keys():
    assert set(BACKENDS) == {
        "mlx-lm", "mlx-vlm", "mlx-vlm-dsv4", "mlx-vlm-zoo", "mlx-vlm-embedding",
        "mtplx", "omlx", "mlx-audio", "mflux", "mflux2", "mflux-ideogram",
        "krea2", "moss-image", "qwen-image-21", "flux3-klein", "seedvr2", "hat",
        "mlxgen", "ltx", "bernini", "h3",
    }


def test_envs_and_packages():
    assert BACKENDS["mlx-lm"].env == "main"
    assert BACKENDS["mlx-vlm"].env == "main"
    assert BACKENDS["mlx-audio"].env == "audio"
    assert BACKENDS["mflux"].env == "image"
    assert BACKENDS["mlx-vlm-zoo"].env == "zoo"
    # main backends declare no install packages; optional ones do.
    assert BACKENDS["mlx-lm"].packages == ()
    assert MFLUX_PIN in BACKENDS["mflux"].packages
    assert "mlx-audio" in BACKENDS["mlx-audio"].packages


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="Unknown backend"):
        ModelConfig(name="x", source="y", backend="nope")


# ── modality / capability resolution ──────────────────────────────────────────

def test_modality_derived_from_backend():
    assert ModelConfig(name="t", source="s", backend="mlx-lm").modality == "text"
    assert ModelConfig(name="a", source="s", backend="mlx-audio").modality == "audio"
    assert ModelConfig(name="i", source="s", backend="mflux").modality == "image"


def test_accepts_image_input_default_and_override():
    # mlx-vlm accepts images by default; mlx-lm does not.
    assert ModelConfig(name="v", source="s", backend="mlx-vlm").accepts_image_input is True
    assert ModelConfig(name="l", source="s", backend="mlx-lm").accepts_image_input is False
    # per-model override wins (the gemma4-e4b-qat case).
    assert ModelConfig(name="o", source="s", backend="mlx-lm", multimodal=True).accepts_image_input is True


# ── argv construction ─────────────────────────────────────────────────────────

def _args_for(model: ModelConfig) -> list[str]:
    """build_args without resolving the real interpreter path."""
    backend = model.resolve_backend()
    backend.python = lambda: "PY"  # type: ignore[method-assign]
    try:
        return backend.build_args(model, model.port or 6301)
    finally:
        del backend.python  # restore the class method


def test_mlx_lm_argv():
    m = ModelConfig(name="m", source="repo/x", backend="mlx-lm", port=6301)
    args = _args_for(m)
    assert args[:1] == ["PY"]
    assert args[1].endswith("mlx_lm_wrapper.py")
    assert "--trust-remote-code" in args
    assert ["--model", "repo/x"] == args[2:4]
    assert "--host" in args and "127.0.0.1" in args


def test_mlx_vlm_argv_thinking_flag():
    on = ModelConfig(name="m", source="s", backend="mlx-vlm", thinking=True, port=6301)
    off = ModelConfig(name="m", source="s", backend="mlx-vlm", thinking=False, port=6301)
    assert "--enable-thinking" in _args_for(on)
    assert "--enable-thinking" not in _args_for(off)


def test_extra_args_appended_last():
    m = ModelConfig(name="m", source="s", backend="mflux", extra_args=["--quantize", "8"], port=6301)
    args = _args_for(m)
    assert args[-2:] == ["--quantize", "8"]
    assert args[1].endswith("mflux_wrapper.py")



# ── mflux image backends (shared `image` env) ────────────────────────────────

_IMAGE_BACKENDS = {
    "mflux": "mflux_wrapper.py",
    "mflux2": "mflux2_wrapper.py",
    "mflux-ideogram": "mflux_ideogram_wrapper.py",
    "krea2": "krea2_wrapper.py",
    "moss-image": "moss_image_wrapper.py",
    "qwen-image-21": "qwen21_wrapper.py",
    "flux3-klein": "flux3_wrapper.py",
}


@pytest.mark.parametrize("name,wrapper", sorted(_IMAGE_BACKENDS.items()))
def test_image_backends_share_the_pinned_image_env(name, wrapper):
    b = BACKENDS[name]
    assert b.env == "image"
    assert b.modalities == frozenset({"image"})
    assert MFLUX_PIN in b.packages and MFLUX_PIN.startswith("mflux==")
    # One env, one package list: provisioning must not depend on which model starts first.
    assert b.packages == BACKENDS["mflux2"].packages
    assert (Path(__file__).parent.parent / "mlx_server" / wrapper).is_file()


@pytest.mark.parametrize("name,source", [
    ("krea2", "krea-2"), ("moss-image", "moss-image"),
    ("qwen-image-21", "qwen-image-2.1"), ("qwen-image-21", "qwen-image-2.1-turbo"),
    ("flux3-klein", "flux3-image-klein"),
])
def test_new_image_backend_argv(name, source):
    m = ModelConfig(name="m", source=source, backend=name,
                    extra_args=["--quantize", "8", "--lora-paths", "~/l.safetensors"], port=6305)
    args = _args_for(m)
    assert args[0] == "PY"
    assert args[1].endswith(_IMAGE_BACKENDS[name])
    assert args[2:8] == ["--model", source, "--port", "6305", "--host", "127.0.0.1"]
    assert args[-4:] == ["--quantize", "8", "--lora-paths", "~/l.safetensors"]
    assert m.modality == "image"
    assert m.accepts_image_input is False

# ── request transforms ────────────────────────────────────────────────────────

# ── env vars (APC) ────────────────────────────────────────────────────────────

def test_env_vars_default_empty():
    m = ModelConfig(name="m", source="s", backend="mlx-lm")
    assert m.resolve_backend().env_vars(m) == {}
    for name in ("mlx-audio", "mflux"):
        assert BACKENDS[name].env_vars(m) == {}


def test_mlx_vlm_env_vars_enable_apc():
    m = ModelConfig(name="qwen3.6-27b", source="s", backend="mlx-vlm")
    env = m.resolve_backend().env_vars(m)
    assert env["APC_ENABLED"] == "1"
    assert env["APC_DISK_PATH"].endswith("apc/qwen3.6-27b")


def test_mlx_vlm_transform_renames_thinking_budget():
    m = ModelConfig(name="m", source="s", backend="mlx-vlm")
    body = {"thinking_token_budget": 2048, "chat_template_kwargs": {"x": 1}}
    m.resolve_backend().transform_request(body, m)
    assert body["thinking_budget"] == 2048
    assert "thinking_token_budget" not in body
    assert "chat_template_kwargs" not in body  # stripped for mlx_vlm


def test_mlx_vlm_transform_drops_budget_under_mtp():
    m = ModelConfig(name="m", source="s", backend="mlx-vlm", mtp=True)
    body = {"thinking_token_budget": 2048}
    m.resolve_backend().transform_request(body, m)
    assert "thinking_budget" not in body
    assert "thinking_token_budget" not in body


def test_mlx_lm_transform_moves_enable_thinking_false():
    m = ModelConfig(name="m", source="s", backend="mlx-lm")
    body = {"enable_thinking": False}
    m.resolve_backend().transform_request(body, m)
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert "enable_thinking" not in body


def test_mlx_lm_transform_leaves_enable_thinking_true():
    m = ModelConfig(name="m", source="s", backend="mlx-lm")
    body = {"enable_thinking": True}
    m.resolve_backend().transform_request(body, m)
    assert body["enable_thinking"] is True


# ── mlx-vlm-dsv4 (DeepSeek-V4) ────────────────────────────────────────────────

def _dsv4(**kw) -> ModelConfig:
    return ModelConfig(name="ds", source="mlx-community/DeepSeek-V4-Flash-4bit",
                       backend="mlx-vlm-dsv4", **kw)


def test_dsv4_is_text_only_mlx_vlm_variant():
    b = BACKENDS["mlx-vlm-dsv4"]
    assert isinstance(b, MlxVlm) and b.env == "main"
    assert b.wrapper == "mlx_vlm_dsv4_wrapper.py"
    assert _dsv4().accepts_image_input is False


def test_dsv4_argv_uses_dsv4_wrapper_and_thinking_flag():
    args = _dsv4(thinking=True, port=6301).server_args()
    assert args[1].endswith("mlx_vlm_dsv4_wrapper.py")
    assert "--enable-thinking" in args and "--trust-remote-code" in args


def test_dsv4_selects_dsml_parser_only_with_tools():
    m = _dsv4()
    with_tools = {"messages": [], "tools": [{"type": "function"}]}
    m.resolve_backend().transform_request(with_tools, m)
    assert with_tools["tool_parser"] == "deepseek_v4_dsml"

    plain = {"messages": []}
    m.resolve_backend().transform_request(plain, m)
    assert "tool_parser" not in plain


def test_dsv4_respects_caller_tool_parser():
    m = _dsv4()
    body = {"tools": [{}], "tool_parser": "json_tools"}
    m.resolve_backend().transform_request(body, m)
    assert body["tool_parser"] == "json_tools"


def test_dsv4_strips_chat_template_kwargs_like_mlx_vlm():
    m = _dsv4()
    body = {"chat_template_kwargs": {"x": 1}}
    m.resolve_backend().transform_request(body, m)
    assert "chat_template_kwargs" not in body


def test_source_tilde_is_expanded():
    cfg = ModelConfig(name="x", source="~/.cache/m", backend="mlx-vlm")
    assert cfg.source == str(Path("~/.cache/m").expanduser())
    assert not cfg.source.startswith("~")


def test_source_hf_repo_id_untouched():
    cfg = ModelConfig(name="x", source="org/model", backend="mlx-vlm")
    assert cfg.source == "org/model"


def test_mlx_vlm_reasoning_effort_map_rewrites_listed_value():
    m = ModelConfig(name="m", source="s", backend="mlx-vlm", reasoning_effort_map={"high": "xhigh"})
    body = {"reasoning_effort": "high"}
    m.resolve_backend().transform_request(body, m)
    assert body["reasoning_effort"] == "xhigh"


def test_mlx_vlm_reasoning_effort_passthrough_without_map():
    m = ModelConfig(name="m", source="s", backend="mlx-vlm")
    body = {"reasoning_effort": "high"}
    m.resolve_backend().transform_request(body, m)
    assert body["reasoning_effort"] == "high"


def test_mlx_vlm_reasoning_effort_map_leaves_unlisted_value():
    m = ModelConfig(name="m", source="s", backend="mlx-vlm", reasoning_effort_map={"high": "xhigh"})
    body = {"reasoning_effort": "low"}
    m.resolve_backend().transform_request(body, m)
    assert body["reasoning_effort"] == "low"


def test_mlx_vlm_reasoning_effort_map_nested_and_case_insensitive():
    m = ModelConfig(name="m", source="s", backend="mlx-vlm", reasoning_effort_map={"high": "xhigh"})
    body = {"reasoning": {"effort": " High "}}
    m.resolve_backend().transform_request(body, m)
    assert body["reasoning"]["effort"] == "xhigh"


# ── mlx-vlm-zoo (unsloth-zoo qwen4_exp fusions, isolated env) ─────────────────

def _zoo(**kw) -> ModelConfig:
    return ModelConfig(name="fn", source="/tmp/ckpt", backend="mlx-vlm-zoo", **kw)


def test_zoo_is_isolated_mlx_vlm_variant():
    b = BACKENDS["mlx-vlm-zoo"]
    assert isinstance(b, MlxVlm)
    # Own env: unsloth-zoo pins mlx and mlx-vlm and must not hold back the main venv.
    assert b.env == "zoo"
    assert b.wrapper == "mlx_vlm_zoo_wrapper.py"
    assert "unsloth-zoo==2026.11.4" in b.packages
    assert "mlx-vlm==0.7.12" in b.packages and "mlx==0.32.4" in b.packages
    # Keeps image input and the dashboard poller's "mlx-vlm" prefix match.
    assert _zoo().accepts_image_input is True
    assert b.name.startswith("mlx-vlm")


def test_zoo_env_does_not_share_packages_with_other_envs():
    # cli._installable_envs() unions packages per env name.
    others = {b.env for n, b in BACKENDS.items() if n != "mlx-vlm-zoo"}
    assert "zoo" not in others


def test_zoo_argv_and_inherited_apc_env():
    argv = _args_for(_zoo(thinking=True, port=6306))
    assert argv[0] == "PY" and argv[1].endswith("mlx_vlm_zoo_wrapper.py")
    assert "--enable-thinking" in argv and "--trust-remote-code" in argv
    env = _zoo().resolve_backend().env_vars(_zoo())
    assert env["APC_ENABLED"] == "1" and env["APC_DISK_PATH"].endswith("apc/fn")


# ── mtplx ─────────────────────────────────────────────────────────────────────

def test_mtplx_env_and_packages():
    b = BACKENDS["mtplx"]
    assert b.env == "mtplx"
    # pinned: MTPLX's server flags and the on-disk pack contract change between releases
    assert any(p.startswith("mtplx==") for p in b.packages)
    assert b.modalities == frozenset({"text"})
    assert b.accepts_image_input is True


def _env_exists(env: str) -> bool:
    from mlx_server.manager import VENV_DIR

    return (VENV_DIR / env / "bin" / "python3").exists()


def _mtplx_pin() -> str:
    return next(p for p in BACKENDS["mtplx"].packages if p.startswith("mtplx==")).split("==")[1]


def test_mtplx_pin_can_load_inkling_2_mini():
    # 2.13.0 added the model; 2.13.3 is the release the bench numbers were taken on
    assert tuple(int(x) for x in _mtplx_pin().split(".")) >= (2, 13, 3)


def test_mtplx_env_matches_the_pin():
    # ensure_backend_env only provisions a missing env: after a pin bump the
    # existing env stays old until `mlx install mtplx` is run
    import subprocess
    py = BACKENDS["mtplx"].python() if _env_exists("mtplx") else None
    if py is None:
        pytest.skip("mtplx env not provisioned")
    out = subprocess.run(
        [py, "-P", "-c", "from importlib.metadata import version; print(version('mtplx'))"],
        capture_output=True, text=True, timeout=60,
    )
    assert out.stdout.strip() == _mtplx_pin(), "run `mlx install mtplx`"


def test_mtplx_argv_launches_serve_from_the_env_bin_dir():
    m = ModelConfig(name="flash", source="Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
                    backend="mtplx", port=6306)
    backend = m.resolve_backend()
    backend.python = lambda: "/venv/bin/python3"  # type: ignore[method-assign]
    try:
        args = backend.build_args(m, 6306)
    finally:
        del backend.python
    assert args[:2] == ["/venv/bin/mtplx", "serve"]
    assert ["--model", "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"] == args[2:4]
    assert args[args.index("--port") + 1] == "6306"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert "--no-auth" in args and "--yes" in args
    # the session cache is bounded and per model, never the default ~/.mtplx location
    assert args[args.index("--ssd-session-cache-dir") + 1].endswith("mtplx-cache/flash")
    assert args[args.index("--ssd-session-cache-max-size") + 1] == "32GB"


def test_mtplx_extra_args_come_last():
    m = ModelConfig(name="f", source="s", backend="mtplx", port=6306, extra_args=["--depth", "4"])
    backend = m.resolve_backend()
    backend.python = lambda: "/venv/bin/python3"  # type: ignore[method-assign]
    try:
        args = backend.build_args(m, 6306)
    finally:
        del backend.python
    assert args[-2:] == ["--depth", "4"]


def test_mtplx_transform_keeps_thinking_controls_and_drops_internal_budget():
    m = ModelConfig(name="f", source="s", backend="mtplx")
    body = {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False},
            "thinking_token_budget": 512, "messages": []}
    m.resolve_backend().transform_request(body, m)
    assert body["enable_thinking"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_token_budget" not in body


# ── omlx ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def omlx_setup(tmp_path, monkeypatch):
    import mlx_server.manager as manager

    monkeypatch.setattr(manager, "STATE_DIR", tmp_path / "state")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    m = ModelConfig(name="unc", source=str(ckpt), backend="omlx", port=6307)
    backend = m.resolve_backend()
    monkeypatch.setattr(backend, "python", lambda: "/venv/bin/python3", raising=False)
    return m, backend, ckpt, tmp_path / "state" / "omlx" / "unc"


def test_omlx_env_pinned_commit_and_kernel_build():
    b = BACKENDS["omlx"]
    assert b.env == "omlx"
    # not on PyPI: pinned to a commit, and the custom Metal kernels must be built
    assert any(p.startswith("omlx @ git+") and p.endswith(b.COMMIT) for p in b.packages)
    assert b.build_env == {"OMLX_WITH_CUSTOM_KERNEL": "1"}
    assert b.modalities == frozenset({"text"})


def test_omlx_argv_serves_a_private_model_dir_named_after_the_alias(omlx_setup):
    m, backend, ckpt, root = omlx_setup
    args = backend.build_args(m, 6307)
    assert args[:2] == ["/venv/bin/omlx", "serve"]
    assert args[args.index("--model-dir") + 1] == str(root / "models")
    assert args[args.index("--base-path") + 1] == str(root / "home")
    assert args[args.index("--port") + 1] == "6307"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert "--headless" in args
    # the SSD KV cache is bounded and per model
    assert args[args.index("--paged-ssd-cache-dir") + 1] == str(root / "ssd-cache")
    assert args[args.index("--paged-ssd-cache-max-size") + 1] == BACKENDS["omlx"].SSD_CACHE_MAX
    link = root / "models" / "unc"
    assert link.is_symlink() and link.resolve() == ckpt.resolve()


def test_omlx_env_has_the_qwen4_pin_and_xgrammar():
    b = BACKENDS["omlx"]
    # qwen4_moe needs oMLX >= 0.8.5; its tokenizer imports xgrammar
    assert b.COMMIT == "318f6c65e1ba74772233e67b0c0e1b094f5ba96c"
    assert "xgrammar" in b.packages


def test_omlx_settings_are_written_to_the_model_settings_file(omlx_setup):
    import json

    m, backend, _, root = omlx_setup
    m.omlx_settings = {"trust_remote_code": True, "mtp_enabled": True}
    backend.build_args(m, 6307)
    data = json.loads((root / "home" / "model_settings.json").read_text())
    assert data["version"] == 2
    assert data["models"]["unc"] == {"trust_remote_code": True, "mtp_enabled": True}


def test_omlx_settings_keep_what_omlx_saved_itself(omlx_setup):
    import json

    m, backend, _, root = omlx_setup
    home = root / "home"
    home.mkdir(parents=True)
    (home / "model_settings.json").write_text(json.dumps(
        {"version": 2, "models": {"unc": {"temperature": 0.5, "mtp_enabled": False},
                                  "other": {"top_k": 7}}}))
    m.omlx_settings = {"mtp_enabled": True}
    backend.build_args(m, 6307)
    data = json.loads((home / "model_settings.json").read_text())
    assert data["models"]["unc"] == {"temperature": 0.5, "mtp_enabled": True}
    assert data["models"]["other"] == {"top_k": 7}


def test_omlx_without_settings_writes_no_file(omlx_setup):
    m, backend, _, root = omlx_setup
    backend.build_args(m, 6307)
    assert not (root / "home" / "model_settings.json").exists()


def test_omlx_settings_survive_a_corrupt_file(omlx_setup):
    import json

    m, backend, _, root = omlx_setup
    (root / "home").mkdir(parents=True)
    (root / "home" / "model_settings.json").write_text("{not json")
    m.omlx_settings = {"trust_remote_code": True}
    backend.build_args(m, 6307)
    data = json.loads((root / "home" / "model_settings.json").read_text())
    assert data["models"]["unc"] == {"trust_remote_code": True}


def test_omlx_memory_guard_tier_is_not_the_too_tight_safe(omlx_setup):
    m, backend, _, _ = omlx_setup
    args = backend.build_args(m, 6307)
    assert args[args.index("--memory-guard") + 1] == backend.MEMORY_GUARD == "balanced"


def test_omlx_relinks_when_the_checkpoint_moves(omlx_setup, tmp_path):
    m, backend, ckpt, root = omlx_setup
    backend.build_args(m, 6307)
    other = tmp_path / "other"
    other.mkdir()
    m.source = str(other)
    backend.build_args(m, 6307)
    assert (root / "models" / "unc").resolve() == other.resolve()


def test_omlx_extra_args_come_last(omlx_setup):
    m, backend, _, _ = omlx_setup
    m.extra_args = ["--log-level", "debug"]
    assert backend.build_args(m, 6307)[-2:] == ["--log-level", "debug"]


def test_omlx_missing_hf_checkpoint_fails_with_download_hint(tmp_path, monkeypatch):
    import mlx_server.manager as manager

    monkeypatch.setattr(manager, "STATE_DIR", tmp_path / "state")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    m = ModelConfig(name="unc", source="nobody/not-downloaded", backend="omlx", port=6307)
    with pytest.raises(FileNotFoundError, match="hf download nobody/not-downloaded"):
        BACKENDS["omlx"].checkpoint_dir(m)


def test_omlx_transform_addresses_model_by_alias_and_drops_internal_budget():
    m = ModelConfig(name="unc", source="some/repo", backend="omlx")
    body = {"model": "some/repo", "thinking_token_budget": 512, "enable_thinking": False, "messages": []}
    m.resolve_backend().transform_request(body, m)
    assert body["model"] == "unc"
    assert body["enable_thinking"] is False
    assert "thinking_token_budget" not in body


def test_provision_env_passes_the_backend_build_env_to_pip(tmp_path, monkeypatch):
    import mlx_server.manager as manager

    monkeypatch.setattr(manager, "VENV_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(manager.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    manager.provision_env("omlx", ["omlx"])
    pip_call = [kw for cmd, kw in calls if cmd[-1] == "omlx" and "install" in cmd][0]
    assert pip_call["env"]["OMLX_WITH_CUSTOM_KERNEL"] == "1"
    calls.clear()
    manager.provision_env("audio", ["mlx-audio"])
    assert "OMLX_WITH_CUSTOM_KERNEL" not in calls[-1][1]["env"]


def test_mtplx_env_lowers_abort_floor_and_keeps_guard_on():
    m = ModelConfig(name="m", source="s", backend="mtplx")
    env = m.resolve_backend().env_vars(m)
    assert env["MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES"] == "1GiB"
    # the guard itself must stay enabled (kernel panics are documented without it)
    assert "MTPLX_SYSTEM_MEMORY_GUARD" not in env


def test_mtplx_swap_rate_patch_is_wired_and_applies(monkeypatch):
    import subprocess, sys
    m = ModelConfig(name="m", source="s", backend="mtplx")
    monkeypatch.setenv("PYTHONPATH", "/existing")
    env = m.resolve_backend().env_vars(m)
    assert env["MLX_MTPLX_SWAP_RATE_MIB_S"] == "128"
    assert env["PYTHONPATH"].endswith(":/existing")
    patch_dir = env["PYTHONPATH"].split(":")[0]
    assert (Path(patch_dir) / "sitecustomize.py").is_file()

    # the real mtplx env: the private constant must still exist and be patched
    py = BACKENDS["mtplx"].python()
    if not Path(py).exists():
        pytest.skip("mtplx env not provisioned")
    import os
    out = subprocess.run(
        [py, "-P", "-c",
         "from mtplx import system_memory as s; print(s._THRASH_SWAP_BYTES_PER_S)"],
        env={**os.environ, **env}, capture_output=True, text=True, timeout=120,
    )
    assert out.stdout.strip() == str(128 * 1024 * 1024), out.stderr
    assert "NOT applied" not in out.stderr


_GUARD_PROBE = r"""
import json, sys
from mtplx import system_memory as sm
G = 2**30
def rd(t, free, comp, swap):
    return sm.SystemMemory(available_bytes=20*G, total_bytes=128*G, level_percent=20,
        free_bytes=int(free*G), file_backed_bytes=19*G, wired_bytes=93*G,
        compressor_bytes=int(comp*G), swap_used_bytes=int(swap*G), monotonic_s=t)
cases = {
  # user's two real aborts: swap grows while the compressor shrinks by the same amount
  "swap_from_compressor": (rd(0, 5, 0.59, 9.14), rd(3.215, 0.98, 0.0, 9.71)),
  "swap_from_compressor_2": (rd(0, 5, 1.5, 9.0), rd(12.663, 0.9, 0.6, 9.8)),
  # real death pattern: free pages gone, swap AND compressor growing
  "swap_and_compressor_grow": (rd(0, 5, 0.5, 9.0), rd(3.0, 0.5, 1.5, 9.7)),
  # swap grows with no compressor shrink at all (kernel writing out other memory)
  "swap_only_fast": (rd(0, 5, 0.5, 9.0), rd(3.0, 0.5, 0.5, 9.7)),
}
print(json.dumps({k: sm.memory_thrashing(r, b) for k, (b, r) in cases.items()}))
"""


def _run_guard_probe(env_extra):
    import os, subprocess, json
    py = BACKENDS["mtplx"].python()
    if not Path(py).exists():
        pytest.skip("mtplx env not provisioned")
    out = subprocess.run([py, "-P", "-c", _GUARD_PROBE],
                         env={**os.environ, "MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES": "1GiB", **env_extra},
                         capture_output=True, text=True, timeout=120)
    assert "NOT applied" not in out.stderr, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_mtplx_stock_guard_aborts_the_swap_from_compressor_cases():
    # documents why the patch exists: stock MTPLX refuses these healthy prefills
    got = _run_guard_probe({})
    assert got["swap_from_compressor"] and got["swap_from_compressor_2"]


def test_mtplx_net_swap_patch_spares_compressor_moves_but_keeps_real_signatures():
    m = ModelConfig(name="m", source="s", backend="mtplx")
    got = _run_guard_probe(m.resolve_backend().env_vars(m))
    assert got["swap_from_compressor"] is False
    assert got["swap_from_compressor_2"] is False
    assert got["swap_and_compressor_grow"] is True
    assert got["swap_only_fast"] is True


# ── mlx-vlm-embedding (mlx_vlm.server serving /v1/embeddings) ─────────────────


def _embedding_model(**kw) -> ModelConfig:
    return ModelConfig(name="e", source="repo/embed", backend="mlx-vlm-embedding", port=6301, **kw)


def test_embedding_backend_preloads_as_embedding_model_not_as_chat_model():
    args = _args_for(_embedding_model())
    assert args[1].endswith("mlx_vlm_wrapper.py")
    assert args[2:4] == ["--embedding-model", "repo/embed"]
    assert "--model" not in args
    assert args[args.index("--port") + 1] == "6301"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert "--enable-thinking" not in args


def test_embedding_backend_appends_extra_args():
    assert _args_for(_embedding_model(extra_args=["--log-level", "DEBUG"]))[-2:] == ["--log-level", "DEBUG"]


def test_embedding_backend_has_no_chat_cache_and_leaves_requests_alone():
    model = _embedding_model()
    backend = model.resolve_backend()
    body = {"model": "repo/embed", "input": ["a", "b"]}
    backend.transform_request(body, model)
    assert body == {"model": "repo/embed", "input": ["a", "b"]}
    assert backend.env_vars(model) == {}
    assert backend.env == "main"


def test_embedding_backend_is_not_a_text_or_vision_model():
    model = _embedding_model()
    assert model.modality == "embedding"
    assert model.accepts_image_input is False


def test_mtplx_memory_gb_covers_an_explicit_engine_budget():
    # MTPLX fills its --memory-limit over a session (RAM session bank), so a
    # footprint measured on a few requests undersells what the router must plan
    from mlx_server.config import load_config

    example = Path(__file__).parent.parent / "config" / "models.example.yaml"
    capped = []
    for model in load_config(example).models:
        if model.backend == "mtplx" and "--memory-limit" in model.extra_args:
            limit = model.extra_args[model.extra_args.index("--memory-limit") + 1]
            capped.append(model.name)
            assert model.memory_gb >= float(limit.rstrip("G")) + 2, model.name
    assert "inkling-2-mini-mtplx" in capped


def test_example_mflux_024_entries_are_valid():
    # Active entries of the example config (weights are downloaded); they must
    # give loadable models, not a config that kills `mlx start`.
    import yaml

    text = (Path(__file__).parent.parent / "config" / "models.example.yaml").read_text()
    wanted = {"krea2-turbo", "kroma", "moss-image", "qwen-image-2.1", "qwen-image-2.1-turbo"}
    models = [ModelConfig(**e) for e in yaml.safe_load(text)["models"] if e["name"] in wanted]
    assert {(m.name, m.backend) for m in models} == {
        ("krea2-turbo", "krea2"), ("kroma", "krea2"), ("moss-image", "moss-image"),
        ("qwen-image-2.1", "qwen-image-21"), ("qwen-image-2.1-turbo", "qwen-image-21"),
    }
    for m in models:
        assert m.modality == "image" and m.lazy and m.memory_gb > 0
        # steps/guidance stay with mflux's per-model defaults (Qwen Turbo rejects others).
        assert m.defaults.steps is None and m.defaults.guidance_scale is None


def test_example_flux3_klein_entry_leaves_sampling_to_mflux():
    import yaml

    text = (Path(__file__).parent.parent / "config" / "models.example.yaml").read_text()
    entry = next(m for m in yaml.safe_load(text)["models"] if m["name"] == "flux3-klein")
    m = ModelConfig(**entry)
    assert (m.backend, m.source, m.lazy) == ("flux3-klein", "flux3-image-klein", True)
    # The router merges defaults into every body; the distilled checkpoint rejects guidance.
    assert m.defaults.steps is None and m.defaults.guidance_scale is None
