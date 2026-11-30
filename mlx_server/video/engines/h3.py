"""MiniMax-H3 through antirez/h3.c (C + Metal): start/end frame, image and video
references, with audio.

LICENCE: the MiniMax H3 Community License excludes the European Union, the
United Kingdom, South Korea and the United States; it covers neither use nor
outputs there. For that reason the example config ships the model commented out.

The engine is built from source into its env. It runs from its source directory
because it loads its Metal shaders relative to the working directory.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Mapping, Set
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from ...backend_base import JobBackend
from ..capabilities import Capabilities, ModeSpec
from ..downloads import Download

if TYPE_CHECKING:
    from ...config import ModelConfig
    from ..media import VideoInfo
    from ..schema import JobRequest

_REPOSITORY = "https://github.com/antirez/h3.c"
_COMMIT = "8974cc055ea9c02fcd14cc27dfda3e1027c05153"

PINNED = {"MiniMaxAI/MiniMax-H3": "12253298adb81e36757eabebb81d2ba1c0cc70cc"}
_DEFAULT_STEPS = 20
# A kept soundtrack is cut to the reference frames and needs 2 s, which on the
# 17n+5 grid means 56 frames.
_AUDIO_FRAMES = 56

_CAPABILITIES = Capabilities(
    modes={
        "t2v": ModeSpec(),
        "i2v": ModeSpec(required={"first_frame"}),
        "flf2v": ModeSpec(required={"first_frame", "last_frame"}),
        # Both use the Ref2VA checkpoint: the media are references, the output
        # is generated anew.
        "v2v": ModeSpec(required={"source_video"}, optional={"reference_images"}),
        "ref2v": ModeSpec(required={"reference_images"}),
    },
    fields={"seed", "num_inference_steps"},
    default_size="864x480",
    default_seconds=56 / 24,
    default_fps=24,
    integer_fps=True,
    size_multiple=32,
    max_pixels=768 * 1344,
    frame_step=17,
    frame_offset=22,  # the decoder needs at least one 22-frame chunk
    max_frames=362,
    max_references=9,
    extra_params={
        "reuse": int,
        "layers": int,
        "core_reuse": int,
        "token_reduction": bool,
        "ssd_streaming": bool,
        "int8_row_fc2": bool,
        "ref_image_size": ("match", "max"),
        "use_source_audio": bool,
    },
)
_RANGES = {"reuse": (1, 3), "layers": (35, 50), "core_reuse": (1, 6)}
_VALUE_FLAGS = {
    "reuse": "--reuse", "layers": "--layers", "core_reuse": "--core-reuse",
    "ref_image_size": "--ref-image-size",
}
_SWITCHES = {
    "token_reduction": "--token-reduction", "ssd_streaming": "--ssd-streaming",
    "int8_row_fc2": "--use-int8-row-fc2",
}
# Phase printed by the engine → share of the overall progress.
_PHASES = {
    "text encoder": (0, 10),
    "load transformer core": (10, 15),
    "denoise": (15, 85),
    "audio VAE": (85, 88),
    "video VAE load": (88, 95),
    "FFmpeg": (95, 97),
}
_PROGRESS = re.compile(rf"^({'|'.join(_PHASES)})\s+(\d+)/(\d+)\s*$")


class H3(JobBackend):
    name = "h3"
    env = "h3"
    families = frozenset({"h3"})

    # ── env: a source checkout and its build ───────────────────────────────

    def pins(self) -> tuple[str, ...]:
        return (f"{_REPOSITORY}@{_COMMIT}", "make h3")

    def source_dir(self) -> Path:
        from ... import manager

        return manager.VENV_DIR / self.env / "src"

    def installed(self) -> bool:
        return (self.source_dir() / "h3").exists()

    def install(self, log_fh: IO[str] | None = None) -> None:
        source = self.source_dir()
        shutil.rmtree(source, ignore_errors=True)
        source.parent.mkdir(parents=True, exist_ok=True)
        redirect = {"stdout": log_fh, "stderr": subprocess.STDOUT} if log_fh else {}
        for command in (
            ["git", "init", "--quiet", str(source)],
            ["git", "-C", str(source), "fetch", "--quiet", "--depth", "1", _REPOSITORY, _COMMIT],
            ["git", "-C", str(source), "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            ["make", "-C", str(source), "-j8", "h3"],
        ):
            subprocess.run(command, check=True, **redirect)

    def working_dir(self, job_dir: Path) -> Path:
        return self.source_dir()

    # ── jobs ───────────────────────────────────────────────────────────────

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
        steps = job.get("num_inference_steps")
        if steps is not None and steps < 2:
            raise ValueError("num_inference_steps must be at least 2")
        for key, (low, high) in _RANGES.items():
            if key in extras and not low <= extras[key] <= high:
                raise ValueError(f"extra_params.{key} must be between {low} and {high}")
        if extras.get("reuse", 1) > 1 and extras.get("core_reuse", 1) > 1:
            raise ValueError("extra_params reuse and core_reuse cannot be combined")
        if extras.get("ssd_streaming") and extras.get("int8_row_fc2"):
            raise ValueError("extra_params ssd_streaming and int8_row_fc2 cannot be combined")
        if "ref_image_size" in extras and "reference_images" not in inputs:
            raise ValueError("extra_params.ref_image_size only applies with reference images")
        if "use_source_audio" in extras and "source_video" not in inputs:
            raise ValueError("extra_params.use_source_audio needs a source video")
        if extras.get("use_source_audio"):
            if job["num_frames"] < _AUDIO_FRAMES:
                raise ValueError(
                    f"use_source_audio needs at least {_AUDIO_FRAMES} output frames"
                )
            source = videos.get("source_video")
            if source is None:
                return
            if not source.has_audio:
                raise ValueError("use_source_audio: the source video has no audio track")
            shortest = _AUDIO_FRAMES / 24
            if source.duration is not None and not shortest <= source.duration <= 15:
                raise ValueError(
                    f"use_source_audio needs a source between {shortest:.2f} and 15 seconds "
                    f"(got {source.duration:.1f}s)"
                )

    def downloads(self, model: "ModelConfig", request: "JobRequest") -> list[Download]:
        revision = PINNED.get(model.source)
        needed = [Download(model.source, revision, ("FL2VA/*",))]
        inputs = request.inputs
        if inputs.reference_images or inputs.source_video:
            # The engine reads FL2VA's tokenizer and configs even then; the two
            # folders share their identical files in the HF cache.
            needed.append(Download(model.source, revision, ("Ref2VA/*",)))
        return needed

    def command(
        self,
        model: "ModelConfig",
        request: "JobRequest",
        job_dir: Path,
        output: Path,
        repos: Mapping[str, Path],
    ) -> list[str]:
        inputs, extras = request.inputs, request.extra_params
        argv = [
            str(self.source_dir() / "h3"),
            "-d", str(repos[model.source]),
            "-p", request.prompt,
            "-o", str(output),
            "--width", str(request.width),
            "--height", str(request.height),
            "--frames", str(request.num_frames),
            "--steps", str(request.num_inference_steps or _DEFAULT_STEPS),
            "--seed", str(request.seed),
        ]
        if inputs.first_frame:
            argv += ["--first-frame", str(job_dir / inputs.first_frame)]
        if inputs.last_frame:
            argv += ["--last-frame", str(job_dir / inputs.last_frame)]
        # Order matters: the model sees the images as Picture 1, 2, ...
        for image in inputs.reference_images:
            argv += ["--ref-image", str(job_dir / image)]
        if inputs.source_video:
            flag = "--ref-video" if extras.get("use_source_audio") else "--ref-silent-video"
            argv += [flag, str(job_dir / inputs.source_video)]
        for key, value in extras.items():
            if key in _VALUE_FLAGS:
                argv += [_VALUE_FLAGS[key], str(value)]
            elif key in _SWITCHES and value:
                argv.append(_SWITCHES[key])
        return argv

    def parse_progress(self, line: str) -> float | None:
        match = _PROGRESS.match(line.strip())
        if not match or not int(match[3]):
            return None
        low, high = _PHASES[match[1]]
        return low + (high - low) * int(match[2]) / int(match[3])
