"""The shipped example config must load: it is where users copy entries from."""
from __future__ import annotations

from pathlib import Path

import yaml

from mlx_server.config import ModelConfig, load_config

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "models.example.yaml"


def test_example_config_loads():
    cfg = load_config(EXAMPLE)
    videos = {m.name for m in cfg.models if m.is_job}
    assert {"wan-2.2-i2v-fast", "wan-vace-1.3b", "bernini-r-1.3b"} <= videos


def test_video_entries_do_not_move_server_ports():
    cfg = load_config(EXAMPLE)
    ports = [m.port for m in cfg.models if not m.is_job]
    assert ports == list(range(cfg.base_port, cfg.base_port + len(ports)))


def _commented_block(name: str) -> str:
    lines = EXAMPLE.read_text().splitlines()
    start = lines.index(f"  # >>> {name}")
    end = lines.index(f"  # <<< {name}")
    return "\n".join(line.replace("  # ", "  ", 1) for line in lines[start + 1:end])


def test_h3_ships_disabled_with_a_licence_notice():
    cfg = load_config(EXAMPLE)
    assert not any(m.backend == "h3" for m in cfg.models)
    text = EXAMPLE.read_text()
    notice = text[:text.index("# >>> h3")][-1500:]
    assert "European Union" in notice and "outputs" in notice


def test_h3_entry_is_valid_once_uncommented():
    [entry] = yaml.safe_load(_commented_block("h3"))
    model = ModelConfig(**entry)
    assert (model.backend, model.is_job) == ("h3", True)
