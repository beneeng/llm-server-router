"""Edit toggles (Krea 2 Identity/General Edit): config fields and the shared-strength rule.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_edit_toggles.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig, ServerConfig, ToggleDef

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _mflux_sliders as sliders  # noqa: E402


def _toggle(**kw) -> dict:
    return {"path": "/loras/t.safetensors", **kw}


# ── config ───────────────────────────────────────────────────────────────────

def test_edit_defaults():
    t = ToggleDef(**_toggle(edit={}))
    assert (t.edit.ref_boost, t.edit.grounding_px) == (1.0, 768)


@pytest.mark.parametrize("bad", [
    {"edit": {"ref_boost": 0}}, {"edit": {"ref_boost": -1}}, {"edit": {"grounding_px": -1}},
    {"edit": {"nope": 1}},
    {"scale_shared": 0.6},                       # needs a group
    {"group": "g", "scale_shared": 0},
    {"group": "  "},
])
def test_bad_edit_toggles_are_rejected(bad):
    with pytest.raises(ValidationError):
        ToggleDef(**_toggle(**bad))


def test_argv_carries_group_shared_scale_and_edit():
    cfg = ServerConfig(
        toggles={"idt": _toggle(group="g", scale_shared=0.6, edit={"ref_boost": 2})},
        models=[ModelConfig(name="k", source="krea-2", backend="krea2", toggles=["idt"])])
    argv = BACKENDS["krea2"].extra_flags(cfg.models[0])
    spec = json.loads(argv[argv.index("--sliders") + 1])[0]
    assert (spec["group"], spec["scale_shared"], spec["edit"]) == ("g", 0.6, {"ref_boost": 2.0, "grounding_px": 768})


# ── wrapper side ─────────────────────────────────────────────────────────────

def _registry(**extra) -> dict:
    def t(i, **kw):
        return sliders.Slider(i, Path(f"/loras/{i}.safetensors"), scale=1.0, **kw)
    reg = {
        "idt": t("idt", group="edit", scale_shared=0.6, ref_boost=2.0, grounding_px=768),
        "gen": t("gen", group="edit", scale_shared=0.6, ref_boost=4.0, grounding_px=640),
        "grain": t("grain"),
    }
    reg.update(extra)
    return reg


def _prepare(toggles, registry=None):
    return sliders.prepare(None, "p", registry or _registry(), sliders.KREA2, toggles=toggles)


def _active(sel):
    return {s.id: v for s, v in sel.active}


def test_single_group_member_keeps_full_strength():
    assert _active(_prepare({"idt": True})) == {"idt": 1.0}


def test_two_group_members_use_the_shared_strength():
    assert _active(_prepare({"idt": True, "gen": True})) == {"idt": 0.6, "gen": 0.6}


def test_other_toggles_do_not_join_the_group():
    assert _active(_prepare({"idt": True, "grain": True})) == {"idt": 1.0, "grain": 1.0}


def test_edit_settings_are_none_without_an_edit_toggle():
    assert _prepare({"grain": True}).edit is None


def test_edit_settings_of_one_toggle():
    edit = _prepare({"gen": True}).edit
    assert (edit.ref_boost, edit.grounding_px) == (4.0, 640)


def test_edit_settings_of_two_toggles_take_the_larger_values():
    edit = _prepare({"idt": True, "gen": True}).edit
    assert (edit.ref_boost, edit.grounding_px) == (4.0, 768)


def test_load_sliders_reads_the_new_fields(tmp_path):
    f = tmp_path / "a.safetensors"
    f.write_bytes(b"x")
    spec = {"id": "a", "path": str(f), "scale": 1.0, "group": "g", "scale_shared": 0.6,
            "edit": {"ref_boost": 2.0, "grounding_px": 768}}
    s = sliders.load_sliders(json.dumps([spec]))["a"]
    assert (s.group, s.scale_shared, s.ref_boost, s.grounding_px, s.is_edit) == ("g", 0.6, 2.0, 768, True)
