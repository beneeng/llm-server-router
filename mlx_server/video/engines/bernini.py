"""Bernini-R 14B (ByteDance, renderer only) through xocialize/bernini-r-mlx on
mlx-video's Wan 2.2 backbone. Instruction-style video editing and
reference-to-video.

The engine is a young port without a command line; bernini_main.py wraps it.
Both repositories are pinned: mlx-video from git because the PyPI package of
that name is a different project.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Set
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...backend_base import JobBackend
from ..capabilities import Capabilities, ModeSpec
from ..downloads import Download

if TYPE_CHECKING:
    from ...config import ModelConfig
    from ..media import VideoInfo
    from ..schema import JobRequest

PINNED = {
    "mlx-community/Bernini-R-int4": "cde3acb70d220f8f4ae29cf844108bddcde0376d",
    "mlx-community/Bernini-R-bf16": "960f9e1c94a44b4b039a7a65f31c5fe75502933b",
}
# The engine loads the tokenizer by repo name (default branch, offline), so it
# is not pinned. Only its tokenizer files: the repo also holds 52 GB of weights.
_TOKENIZER = Download("google/umt5-xxl", None, (
    "config.json", "special_tokens_map.json", "spiece.model", "tokenizer.json",
    "tokenizer_config.json",
))
_DEFAULT_STEPS = 40
_PROGRESS = re.compile(r"\[bernini\] step (\d+)/(\d+)")
_FLAGS = {
    "omega_video": "--omega-video", "omega_image": "--omega-image",
    "omega_text": "--omega-text", "eta": "--eta",
}

_CAPABILITIES = Capabilities(
    modes={
        "ref2v": ModeSpec(required={"reference_images"}),
        "v2v": ModeSpec(required={"source_video"}, optional={"reference_images"}),
    },
    fields={"seed", "negative_prompt", "num_inference_steps"},
    default_size="832x480",
    default_seconds=3,
    default_fps=16,
    integer_fps=True,
    size_multiple=16,
    max_pixels=1280 * 720,
    frame_step=4,
    frame_offset=1,
    max_frames=81,
    max_references=5,  # source ids the model was trained on
    covering_inputs={"source_video"},
    extra_params={name: float for name in _FLAGS},
    extra_ranges={
        "omega_video": (0, 30), "omega_image": (0, 30), "omega_text": (0, 30), "eta": (0, 1),
    },
)


class Bernini(JobBackend):
    name = "bernini"
    env = "bernini"
    packages = (
        "mlx-video @ git+https://github.com/Blaizzy/mlx-video@87db56a51758fefb748a359b90a5283bb8ba4837",
        "bernini-r-mlx @ git+https://github.com/xocialize/bernini-r-mlx@9d2d5e0e913a87e90021287749af603706f7d740",
        # As locked by that mlx-video commit.
        "mlx==0.31.1", "mlx-lm==0.31.1", "mlx-vlm==0.4.0", "transformers==5.3.0",
        "imageio==2.37.2", "imageio-ffmpeg==0.6.0",
        "opencv-python==4.13.0.92", "librosa==0.11.0",
    )
    families = frozenset({"bernini-14b"})

    def capabilities(self, model: "ModelConfig") -> Capabilities:
        return _CAPABILITIES

    def check_job(
        self,
        model: "ModelConfig",
        job: Mapping[str, Any],
        inputs: Set[str],
        videos: "Mapping[str, VideoInfo]",
    ) -> None:
        extras = job["extra_params"]
        if "reference_images" not in inputs:
            for key in ("omega_video", "omega_image"):
                if key in extras:
                    raise ValueError(f"extra_params.{key} only applies with reference images")
        if job["mode"] == "ref2v" and "omega_video" in extras:
            raise ValueError("extra_params.omega_video needs a source video")
        if job["mode"] != "ref2v" and "eta" in extras:
            raise ValueError("extra_params.eta applies only to reference-to-video")

    def downloads(self, model: "ModelConfig", request: "JobRequest") -> list[Download]:
        return [Download(model.source, PINNED.get(model.source)), _TOKENIZER]

    def command(
        self,
        model: "ModelConfig",
        request: "JobRequest",
        job_dir: Path,
        output: Path,
        repos: Mapping[str, Path],
    ) -> list[str]:
        inputs = request.inputs
        argv = [
            # -P: keep this package's directory off the engine's import path.
            self.python(), "-P", str(Path(__file__).with_name("bernini_main.py")),
            "--model", str(repos[model.source]),
            f"--prompt={request.prompt}",
            "--width", str(request.width),
            "--height", str(request.height),
            "--frames", str(request.num_frames),
            "--steps", str(request.num_inference_steps or _DEFAULT_STEPS),
            "--seed", str(request.seed),
            "--output", str(output),
        ]
        if request.negative_prompt is not None:
            argv.append(f"--negative-prompt={request.negative_prompt}")
        if inputs.source_video:
            argv += ["--video", str(job_dir / inputs.source_video)]
        for reference in inputs.reference_images:
            argv += ["--reference", str(job_dir / reference)]
        for key, value in request.extra_params.items():
            argv += [_FLAGS[key], str(value)]
        return argv

    def parse_progress(self, line: str) -> float | None:
        match = _PROGRESS.search(line)
        if not match or not int(match[2]):
            return None
        return 95 * int(match[1]) / int(match[2])
