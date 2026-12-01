"""The shipped example config must load: it is where users copy entries from."""
from __future__ import annotations

from pathlib import Path

from mlx_server.config import load_config

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "models.example.yaml"


def test_example_config_loads():
    cfg = load_config(EXAMPLE)
    videos = {m.name for m in cfg.models if m.is_job}
    assert {"wan-2.2-i2v-fast", "wan-vace-1.3b", "bernini-r-1.3b"} <= videos


def test_video_entries_do_not_move_server_ports():
    cfg = load_config(EXAMPLE)
    ports = [m.port for m in cfg.models if not m.is_job]
    assert ports == list(range(cfg.base_port, cfg.base_port + len(ports)))


