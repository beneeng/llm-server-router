"""Config overlays: `mlx start --config-overlay` layers YAML files over models.yaml."""
from __future__ import annotations

import textwrap

import pytest
from typer.testing import CliRunner

from mlx_server import cli, config
from mlx_server.config import OverlayError, load_config

BASE = """
server:
  base_port: 7001
  min_free_memory_gb: 8
sliders:
  detail: {path: /loras/detail.safetensors, min: -2, max: 2, label: Detail}
toggles:
  film: {path: /loras/film.safetensors, scale: 0.8}
models:
  - {name: a, source: org/a, backend: mlx-lm, memory_gb: 10, protected: true}
  - {name: img, source: org/img, backend: krea2, sliders: [detail], toggles: [film]}
  - {name: b, source: org/b, backend: mlx-lm}
"""


def _write(path, text):
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def base(tmp_path):
    return _write(tmp_path / "models.yaml", BASE)


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OVERLAY_STATE", tmp_path / "state" / "overlays.json")


def test_without_overlays_nothing_changes(base):
    cfg = load_config(base, overlays=[])
    assert [m.name for m in cfg.models] == ["a", "img", "b"]


def test_overlay_replaces_a_model_completely_and_keeps_its_port(base, tmp_path):
    before = {m.name: m.port for m in load_config(base, overlays=[]).models}
    ov = _write(tmp_path / "ov.yaml", "models:\n  - {name: a, source: org/a2}\n")
    cfg = load_config(base, overlays=[ov])
    a = cfg.model_by_name("a")
    assert a.source == "org/a2"
    assert a.memory_gb is None and a.protected is False  # nothing of the old entry survives
    assert {m.name: m.port for m in cfg.models} == before


def test_overlay_appends_new_models_after_the_existing_ones(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml", "models:\n  - {name: c, source: org/c}\n")
    cfg = load_config(base, overlays=[ov])
    assert [m.name for m in cfg.models] == ["a", "img", "b", "c"]
    assert cfg.model_by_name("c").port == 7004


def test_overlay_replaces_a_slider_and_a_toggle_completely(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml", """
        sliders:
          detail: {path: /loras/other.safetensors, min: -1, max: 1}
        toggles:
          film: {path: /loras/film2.safetensors}
    """)
    cfg = load_config(base, overlays=[ov])
    assert cfg.sliders["detail"].path == "/loras/other.safetensors"
    assert cfg.sliders["detail"].label is None
    assert cfg.toggles["film"].scale == 1.0
    img = cfg.model_by_name("img")
    assert [d.path for _, d in img.slider_defs()] == ["/loras/other.safetensors"]


def test_overlay_model_can_use_an_overlay_slider(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml", """
        sliders:
          extra: {path: /loras/extra.safetensors, min: -1, max: 1}
        models:
          - {name: img2, source: org/img2, backend: krea2, sliders: [extra]}
    """)
    cfg = load_config(base, overlays=[ov])
    assert [i for i, _ in cfg.model_by_name("img2").slider_defs()] == ["extra"]


def test_later_overlays_win_in_argument_order(base, tmp_path):
    one = _write(tmp_path / "one.yaml", "models:\n  - {name: a, source: org/one}\n")
    two = _write(tmp_path / "two.yaml", "models:\n  - {name: a, source: org/two}\n")
    assert load_config(base, overlays=[one, two]).model_by_name("a").source == "org/two"
    assert load_config(base, overlays=[two, one]).model_by_name("a").source == "org/one"


def test_server_block_is_merged_key_by_key(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml", "server:\n  min_free_memory_gb: 20\n")
    cfg = load_config(base, overlays=[ov])
    assert cfg.min_free_memory_gb == 20
    assert cfg.base_port == 7001


def test_empty_overlay_and_empty_keys_are_fine(base, tmp_path):
    empty = _write(tmp_path / "empty.yaml", "")
    keys = _write(tmp_path / "keys.yaml", "sliders:\ntoggles:\nmodels:\n")
    assert len(load_config(base, overlays=[empty, keys]).models) == 3


@pytest.mark.parametrize("text, message", [
    ("models: [", "not valid YAML"),
    ("- a\n- b\n", "must be a mapping"),
    ("modles: []\n", "unknown top-level key"),
    ("models: {a: 1}\n", "`models` must be a list"),
    ("sliders: [x]\n", "`sliders` must be a mapping"),
    ("models:\n  - {source: org/x}\n", "needs a `name`"),
    ("models:\n  - {name: c, source: x}\n  - {name: c, source: y}\n", "defined twice"),
])
def test_malformed_overlays_fail_naming_the_file(base, tmp_path, text, message):
    ov = _write(tmp_path / "bad.yaml", text)
    with pytest.raises(OverlayError, match=message) as err:
        load_config(base, overlays=[ov])
    assert str(ov) in str(err.value)


def test_missing_overlay_fails(base, tmp_path):
    with pytest.raises(OverlayError, match="not found"):
        load_config(base, overlays=[tmp_path / "nope.yaml"])


def test_invalid_model_in_overlay_names_the_overlay(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml", "models:\n  - {name: c, source: x, backend: nonsense}\n")
    with pytest.raises(OverlayError, match="Unknown backend") as err:
        load_config(base, overlays=[ov])
    assert str(ov) in str(err.value)


def test_unknown_slider_reference_in_overlay_fails(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml",
                "models:\n  - {name: c, source: x, backend: krea2, sliders: [ghost]}\n")
    with pytest.raises(OverlayError, match="unknown slider"):
        load_config(base, overlays=[ov])


def test_overlay_cannot_turn_a_used_slider_into_a_toggle_id_clash(base, tmp_path):
    ov = _write(tmp_path / "ov.yaml", "toggles:\n  detail: {path: /loras/t.safetensors}\n")
    with pytest.raises(OverlayError, match="both a slider and a toggle"):
        load_config(base, overlays=[ov])


def test_base_errors_are_not_blamed_on_overlays(tmp_path):
    bad = _write(tmp_path / "models.yaml", "models:\n  - {name: a, source: x, backend: nonsense}\n")
    with pytest.raises(ValueError) as err:
        load_config(bad, overlays=[])
    assert not isinstance(err.value, OverlayError)


# ── remembered overlays ────────────────────────────────────────────────────────

def test_state_roundtrip(tmp_path):
    assert config.saved_overlays() == []
    config.save_overlays([tmp_path / "a.yaml", tmp_path / "b.yaml"])
    assert config.saved_overlays() == [tmp_path / "a.yaml", tmp_path / "b.yaml"]
    config.clear_overlays()
    assert config.saved_overlays() == []
    config.clear_overlays()  # idempotent


def test_default_path_uses_remembered_overlays_but_explicit_path_does_not(base, tmp_path, monkeypatch):
    ov = _write(tmp_path / "ov.yaml", "models:\n  - {name: c, source: org/c}\n")
    other = _write(tmp_path / "other.yaml", BASE)
    config.save_overlays([ov])
    monkeypatch.setattr(config, "CONFIG_PATH", base)
    monkeypatch.setattr(config.load_config, "__defaults__", (base, None))
    assert load_config(other).model_by_name("c") is None  # explicit path: state ignored
    assert load_config().model_by_name("c") is not None  # default path: remembered overlays
    assert load_config(overlays=[]).model_by_name("c") is None  # explicit list wins


# ── CLI ────────────────────────────────────────────────────────────────────────

@pytest.fixture
def started(monkeypatch, base):
    """`mlx start` with the process layer stubbed; records what would have started."""
    monkeypatch.setattr(config, "CONFIG_PATH", base)
    monkeypatch.setattr(config.load_config, "__defaults__", (base, None))
    calls: list[str] = []
    monkeypatch.setattr(cli, "start_model", lambda m: calls.append(m.name) or 1)
    monkeypatch.setattr(cli, "start_router", lambda cfg: calls.append("router") or 2)
    monkeypatch.setattr(cli, "job_reservations", lambda store: [])
    monkeypatch.setattr(cli.video_service, "default_store", lambda: None)
    monkeypatch.setattr(cli, "_load_pids", lambda: {})
    return calls


def test_cli_start_resolves_relative_repeated_overlays_and_remembers_them(started, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "one.yaml", "models:\n  - {name: c, source: org/c, lazy: false}\n")
    _write(tmp_path / "two.yaml", "models:\n  - {name: d, source: org/d, lazy: false}\n")
    result = CliRunner().invoke(cli.app, [
        "start", "--no-wait", "--config-overlay", "one.yaml", "--config-overlay", "./two.yaml",
    ])
    assert result.exit_code == 0, result.output
    assert started == ["c", "d", "router"]
    assert config.saved_overlays() == [(tmp_path / "one.yaml").resolve(), (tmp_path / "two.yaml").resolve()]


def test_cli_start_with_a_broken_overlay_starts_nothing_and_remembers_nothing(started, tmp_path):
    bad = _write(tmp_path / "bad.yaml", "modles: []\n")
    result = CliRunner().invoke(cli.app, ["start", "--no-wait", "--config-overlay", str(bad)])
    assert result.exit_code == 1
    assert "unknown top-level key" in result.output
    assert started == []
    assert config.saved_overlays() == []


def test_cli_start_refuses_overlays_while_the_router_runs(started, tmp_path, monkeypatch):
    ov = _write(tmp_path / "ov.yaml", "models: []\n")
    monkeypatch.setattr(cli, "_load_pids", lambda: {cli.ROUTER_NAME: 123})
    monkeypatch.setattr(cli, "_is_alive", lambda pid: True)
    result = CliRunner().invoke(cli.app, ["start", "--no-wait", "--config-overlay", str(ov)])
    assert result.exit_code == 1
    assert "mlx stop" in result.output
    assert started == [] and config.saved_overlays() == []


def test_cli_full_stop_forgets_overlays_even_if_one_vanished(started, tmp_path, monkeypatch):
    config.save_overlays([tmp_path / "gone.yaml"])
    monkeypatch.setattr(cli, "stop_process", lambda name: False)
    monkeypatch.setattr(cli, "_cancel_jobs", lambda model=None: [])
    result = CliRunner().invoke(cli.app, ["stop"])
    assert result.exit_code == 0, result.output
    assert "base config only" in result.output
    assert config.saved_overlays() == []
