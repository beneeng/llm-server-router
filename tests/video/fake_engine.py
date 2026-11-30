"""A job backend that needs no weights, for testing the video machinery.

`extra_params["behavior"]` selects what the engine process does (see
fake_engine_main.py).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from mlx_server.backend_base import JobBackend
from mlx_server.video.schema import JobRequest

_ENGINE = Path(__file__).with_name("fake_engine_main.py")
_PROGRESS = re.compile(r"progress (\d+)/(\d+)")


class FakeVideoBackend(JobBackend):
    name = "fake-video"
    env = "fake-video"
    packages = ("fake-engine==1.0",)
    families = frozenset({"basic", "other"})

    def command(self, model, request: JobRequest, job_dir: Path, output: Path) -> list[str]:
        behavior = request.extra_params.get("behavior", "ok")
        return [sys.executable, str(_ENGINE), "--output", str(output), "--behavior", behavior]

    def parse_progress(self, line: str) -> float | None:
        m = _PROGRESS.search(line)
        return 100 * int(m[1]) / int(m[2]) if m else None
