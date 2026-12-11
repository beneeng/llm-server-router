"""A job backend that needs no weights, for testing the video machinery.

`extra_params["behavior"]` selects what the engine process does (see
fake_engine_main.py).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from mlx_server.backend_base import JobBackend
from mlx_server.video.capabilities import Capabilities, ModeSpec
from mlx_server.video.downloads import Download
from mlx_server.video.schema import JobRequest

_ENGINE = Path(__file__).with_name("fake_engine_main.py")
_PROGRESS = re.compile(r"progress (\d+)/(\d+)")


BASIC = Capabilities(
    modes={
        "t2v": ModeSpec(),
        "i2v": ModeSpec(required={"first_frame"}),
        "flf2v": ModeSpec(required={"first_frame", "last_frame"}),
        "v2v": ModeSpec(required={"source_video"}, optional={"mask"}, fields={"strength"}),
        "ref2v": ModeSpec(required={"reference_images"}),
        "control": ModeSpec(required={"control_video"}, optional={"first_frame"}),
        "retake": ModeSpec(required={"source_video"}, sized=False),
        "a2v": ModeSpec(required={"audio"}, optional={"first_frame"}),
    },
    fields={"seed", "negative_prompt", "num_inference_steps", "loras"},
    control_types={"depth", "layout"},
    size_multiple=16,
    max_pixels=1280 * 768,
    default_size="64x48",
    default_seconds=1.0,
    default_fps=8,
    fps_range=(1, 60),
    frame_step=8,
    max_frames=241,
    extra_params={"behavior": str},
    covering_inputs={"source_video"},
)
OTHER = Capabilities(
    modes={"t2v": ModeSpec()}, default_size="64x64", default_seconds=1.0, default_fps=24,
)


class FakeVideoBackend(JobBackend):
    name = "fake-video"
    env = "fake-video"
    packages = ("fake-engine==1.0",)
    families = frozenset({"basic", "other"})

    # Repos the engine pretends to need; tests set this to exercise downloads.
    repos: tuple[str, ...] = ()

    def capabilities(self, model) -> Capabilities:
        return BASIC if model.video.family == "basic" else OTHER

    def downloads(self, model, request: JobRequest) -> list[Download]:
        return [Download(repo) for repo in self.repos]

    def command(
        self, model, request: JobRequest, job_dir: Path, output: Path, repos
    ) -> list[str]:
        behavior = request.extra_params.get("behavior", "ok")
        argv = [sys.executable, str(_ENGINE), "--output", str(output), "--behavior", behavior]
        for repo, path in repos.items():
            argv += ["--repo", f"{repo}={path}"]
        return argv

    def parse_progress(self, line: str) -> float | None:
        m = _PROGRESS.search(line)
        return 100 * int(m[1]) / int(m[2]) if m else None
