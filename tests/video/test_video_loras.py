"""LoRA references from models.yaml and which of them a job uses."""
from __future__ import annotations

from pathlib import Path

import pytest

from mlx_server.video import loras
from mlx_server.video.config import VideoConfig
from mlx_server.video.downloads import Download


def test_hub_reference():
    assert loras.parse_ref("org/repo:sub/file.safetensors") == loras.HubFile(
        "org/repo", "sub/file.safetensors"
    )


@pytest.mark.parametrize("ref", ["/abs/a.safetensors", "~/a.safetensors", "./a.safetensors"])
def test_local_reference(ref):
    assert loras.parse_ref(ref) == Path(ref).expanduser()


@pytest.mark.parametrize("ref", [
    "a.safetensors", "org/repo", "org/repo:", "org/repo:../x.safetensors",
    "org/repo:/etc/passwd", "org/repo:weights.bin", "",
])
def test_bad_references_are_rejected(ref):
    with pytest.raises(ValueError, match="LoRA"):
        loras.parse_ref(ref)


def _model(**video):
    class Model:
        pass

    model = Model()
    model.video = VideoConfig(family="x", **video)
    return model


class _Request:
    def __init__(self, loras=(), control_type=None):
        from mlx_server.video.schema import JobLora

        self.loras = [JobLora(**entry) for entry in loras]
        self.control_type = control_type


def test_selected_uses_the_declared_scale_unless_overridden():
    model = _model(loras={
        "a": {"path": "o/r:a.safetensors", "scale": 0.5},
        "b": {"path": "o/r:b.safetensors", "scale": 0.7},
    })
    chosen = loras.selected(model, _Request([{"name": "a"}, {"name": "b", "scale": 0.1}]))
    assert [(c.name, c.scale) for c in chosen] == [("a", 0.5), ("b", 0.1)]


def test_control_lora_is_added_for_its_control_type():
    model = _model(
        loras={"d": {"path": "o/r:d.safetensors"}}, control_loras={"depth": "d"},
    )
    assert [c.name for c in loras.selected(model, _Request(control_type="depth"))] == ["d"]
    assert loras.selected(model, _Request()) == []


def test_control_lora_already_requested_is_not_added_twice():
    model = _model(
        loras={"d": {"path": "o/r:d.safetensors"}}, control_loras={"depth": "d"},
    )
    chosen = loras.selected(model, _Request([{"name": "d", "scale": 0.4}], "depth"))
    assert [(c.name, c.scale) for c in chosen] == [("d", 0.4)]


def test_lora_removed_from_the_config_is_an_error():
    with pytest.raises(ValueError, match="gone"):
        loras.selected(_model(), _Request([{"name": "gone"}]))


def test_downloads_fetch_single_files_and_pin_known_repos(tmp_path):
    local = tmp_path / "l.safetensors"
    local.write_bytes(b"x")
    model = _model(loras={
        "pair": {"high": "pin/ned:h.safetensors", "low": "pin/ned:l.safetensors"},
        "free": {"path": "any/repo:f.safetensors"},
        "disk": {"path": str(local)},
    })
    request = _Request([{"name": "pair"}, {"name": "free"}, {"name": "disk"}])

    needed = loras.downloads(model, request, pins={"pin/ned": "abc"})

    assert needed == [
        Download("pin/ned", "abc", ("h.safetensors",)),
        Download("pin/ned", "abc", ("l.safetensors",)),
        Download("any/repo", None, ("f.safetensors",)),
    ]
    assert loras.local_path("any/repo:f.safetensors", {"any/repo": Path("/snap")}) == Path(
        "/snap/f.safetensors"
    )
    assert loras.local_path(str(local), {}) == local


def test_missing_local_lora_is_reported(tmp_path):
    model = _model(loras={"disk": {"path": str(tmp_path / "nope.safetensors")}})
    with pytest.raises(FileNotFoundError, match="disk"):
        loras.downloads(model, _Request([{"name": "disk"}]), pins={})
