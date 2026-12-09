"""ltx-2-mlx (dgrauet/ltx-2-mlx): LTX-2.5, through its `ltx-2-mlx` command.

Flags and limits were read from the pinned release; check them again on a bump
(tests/video/test_video_engine_envs.py parses real command lines).

Two quality levels, mapped onto the engine's pipelines:
  fast  distilled model, no CFG. The default.
  high  dev model with CFG plus the distilled refine LoRA; needs ~30 GB more
        weights, and is the only level that takes a negative prompt or guidance.
Control video and video-to-video run the engine's IC-LoRA pipeline.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Set
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...backend_base import JobBackend
from .. import loras
from ..capabilities import Capabilities, ModeSpec
from ..downloads import Download
from ..media import VideoInfo, probe

if TYPE_CHECKING:
    from ...config import ModelConfig
    from ..schema import JobRequest

_COMMIT = "b82b97e3d000e01361f8cfcb745244b15b89a521"  # v0.18.0
_SOURCE = f"git+https://github.com/dgrauet/ltx-2-mlx@{_COMMIT}#subdirectory=packages"

PINNED = {
    "dgrauet/ltx-2.5-mlx-q8": "746ca9aacb697d2c739f544d68b584214dedcc75",
    "Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render": "892901ee494ccc0b19b0928c68c12c230fa3a06b",
    "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control": "20a580c8606c06a0988d40375a61309e0fe5893d",
}
# What the distilled pipelines read from a pack; the dev transformer and its
# distilled LoRA (30 GB) are only fetched for quality=high.
_BASE_FILES = (
    "*.json", "*.jinja", "LICENSE", "audio_vae.safetensors", "connector.safetensors",
    "duration_head.safetensors", "spatial_upscaler_x2_v1_0.safetensors",
    "temporal_upscaler_x2_v1_0.safetensors", "text_encoder.safetensors",
    "transformer-distilled.safetensors", "vae_*.safetensors", "vocoder.safetensors",
)
_DEV_FILES = (
    "transformer-dev.safetensors", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
)

_GENERATE = ("t2v", "i2v", "flf2v")
_IC_LORA = ("control", "v2v")
_CFG_FIELDS = {"negative_prompt", "guidance_scale"}
_TOPOLOGIES = ("two-stage", "single-stage", "upsample-only")

_CAPABILITIES = Capabilities(
    modes={
        "t2v": ModeSpec(fields=_CFG_FIELDS | {"loras"}),
        "i2v": ModeSpec(required={"first_frame"}, fields=_CFG_FIELDS | {"loras"}),
        "flf2v": ModeSpec(
            required={"first_frame", "last_frame"}, fields=_CFG_FIELDS | {"loras"}
        ),
        "control": ModeSpec(
            required={"control_video"}, optional={"first_frame"}, fields={"strength", "loras"}
        ),
        "v2v": ModeSpec(
            required={"source_video"}, optional={"first_frame"}, fields={"strength", "loras"}
        ),
        "retake": ModeSpec(required={"source_video"}, fields=_CFG_FIELDS, sized=False),
        "extend": ModeSpec(required={"source_video"}, fields=_CFG_FIELDS, sized=False),
    },
    fields={"seed", "num_inference_steps"},
    control_types={"layout", "depth", "pose", "canny"},
    default_size="768x448",
    default_seconds=4,
    default_fps=24,
    fps_range=(8, 50),
    size_multiple=64,
    max_pixels=1920 * 1088,
    frame_step=8,
    frame_offset=1,
    max_frames=481,
    covering_inputs={"source_video", "control_video"},
    extra_ranges={"stage2_steps": (1, 50)},
    extra_params={
        "quality": ("fast", "high"),
        "topology": _TOPOLOGIES,
        "low_ram": bool,
        "stage2_steps": int,
        "start_seconds": float,
        "end_seconds": float,
        "extend_seconds": float,
        "direction": ("after", "before"),
    },
)

# `extend` on the distilled model carries this many source frames over.
_CARRIED_FRAMES = 25

_BAR = re.compile(r"Denoising[^|]*\|[^|]*\|\s*(\d+)/(\d+)")


def _high(extras: Mapping[str, Any]) -> bool:
    return extras.get("quality") == "high"


def _usable_frames(frames: int) -> int:
    """The engine reads a source down to its last frame on the 8k+1 grid."""
    return 8 * max((frames - 1) // 8, 1) + 1


def _check_source(mode: str, extras: Mapping[str, Any], source: VideoInfo) -> None:
    """`retake` and `extend` render at the size of their source."""
    multiple = 64 if mode == "extend" and not _high(extras) else 32
    size = f"{source.width}x{source.height}"
    if source.width % multiple or source.height % multiple:
        raise ValueError(
            f"{mode} renders at the source size, whose sides must be a multiple of "
            f"{multiple} (got {size}); scale or crop the source first"
        )
    if source.width * source.height > _CAPABILITIES.max_pixels:
        raise ValueError(
            f"the source {size} exceeds {_CAPABILITIES.max_pixels} pixels; scale it down first"
        )
    frames = source.frame_count()
    if frames is None:
        return
    # The whole clip is decoded (and, except for a fast extend, denoised), so
    # the frame limit of generation applies to source plus extension.
    total = frames
    if mode == "extend":
        total += 8 * math.ceil(extras["extend_seconds"] * (source.fps or 24.0) / 8)
    if total > _CAPABILITIES.max_frames:
        raise ValueError(
            f"{mode} would work on {total} frames; the limit is "
            f"{_CAPABILITIES.max_frames} frames"
        )
    if mode == "extend" and not _high(extras) and frames < _CARRIED_FRAMES:
        raise ValueError(f"a fast extend needs a source of at least {_CARRIED_FRAMES} frames")
    if mode == "retake" and source.fps:
        if math.floor(extras["start_seconds"] * source.fps) >= _usable_frames(frames):
            raise ValueError(
                f"start_seconds is past the last usable source frame "
                f"({(_usable_frames(frames) - 1) / source.fps:.2f}s)"
            )


def _topology(mode: str, control_type: str | None, extras: Mapping[str, Any]) -> str:
    # One full-resolution pass by default. Layout-To-Render follows its blocking video best
    # that way (the engine's second stage does not apply the control LoRA yet), and the
    # engine's ic-lora pipeline looks for spatial_upscaler_x2_v1_1, which the LTX-2.5 pack
    # does not ship (only v1_0): it then runs an untrained upsampler without a message.
    # An explicit two-stage topology is on the caller.
    return extras.get("topology", "single-stage")


class Ltx(JobBackend):
    name = "ltx"
    env = "ltx"
    packages = (
        f"ltx-core-mlx @ {_SOURCE}/ltx-core-mlx",
        f"ltx-pipelines-mlx @ {_SOURCE}/ltx-pipelines-mlx",
        # As locked by the pinned release.
        "mlx==0.32.2", "mlx-lm==0.31.1", "mlx-arsenal==0.2.4", "transformers==5.3.0",
    )
    families = frozenset({"ltx-2.5"})

    def capabilities(self, model: "ModelConfig") -> Capabilities:
        return _CAPABILITIES

    def validate(self, model: "ModelConfig") -> None:
        super().validate(model)
        for name, lora in model.video.loras.items():
            if lora.path is None:
                raise ValueError(f"LoRA {name!r}: LTX has one transformer, give a single `path`")

    def check_job(
        self,
        model: "ModelConfig",
        job: Mapping[str, Any],
        inputs: Set[str],
        videos: Mapping[str, VideoInfo],
    ) -> None:
        mode, extras = job["mode"], job["extra_params"]
        high = _high(extras)

        def only(key: str, *modes: str) -> None:
            if key in extras and mode not in modes:
                raise ValueError(f"extra_params.{key} applies only to {', '.join(modes)}")

        only("topology", *_IC_LORA)
        only("start_seconds", "retake")
        only("end_seconds", "retake")
        only("extend_seconds", "extend")
        only("direction", "extend")
        only("stage2_steps", *_GENERATE, *_IC_LORA)

        if mode in _IC_LORA and high:
            raise ValueError("quality=high is not available for control and video-to-video")
        if not high and any(job.get(f) is not None for f in _CFG_FIELDS):
            raise ValueError(
                "negative_prompt and guidance_scale need extra_params quality=high "
                "(the fast model runs without guidance)"
            )
        if mode == "v2v" and not job.get("loras"):
            raise ValueError(
                "LTX video-to-video is driven by an IC-LoRA: pass a lora (e.g. an editing "
                "or restyling IC-LoRA declared for this model)"
            )
        if mode == "retake":
            start, end = extras.get("start_seconds"), extras.get("end_seconds")
            if start is None or end is None or not 0 <= start < end:
                raise ValueError(
                    "retake needs extra_params start_seconds and end_seconds, "
                    "with 0 <= start_seconds < end_seconds"
                )
            source = videos.get("source_video")
            length = source.duration if source else None
            if length is not None and end > length + 0.05:
                raise ValueError(f"end_seconds is past the end of the source ({length:.2f}s)")
        if mode == "extend":
            if not extras.get("extend_seconds", 0) > 0:
                raise ValueError("extend needs extra_params extend_seconds > 0")
            if not high:
                if extras.get("direction") == "before":
                    raise ValueError("direction=before needs extra_params quality=high")
                if job.get("num_inference_steps") is not None:
                    raise ValueError("num_inference_steps is fixed for a fast extend")
        if mode in ("retake", "extend") and "source_video" in videos:
            _check_source(mode, extras, videos["source_video"])

    def downloads(self, model: "ModelConfig", request: "JobRequest") -> list[Download]:
        revision = PINNED.get(model.source)
        needed = [Download(model.source, revision, _BASE_FILES)]
        if _high(request.extra_params):
            needed.append(Download(model.source, revision, _DEV_FILES))
        return needed + loras.downloads(model, request, PINNED)

    def command(
        self,
        model: "ModelConfig",
        request: "JobRequest",
        job_dir: Path,
        output: Path,
        repos: Mapping[str, Path],
    ) -> list[str]:
        mode, inputs, extras = request.mode, request.inputs, request.extra_params
        high = _high(extras)
        subcommand = {"control": "ic-lora", "v2v": "ic-lora",
                      "retake": "retake", "extend": "extend"}.get(mode, "generate")

        def file(relative: str) -> str:
            return str(job_dir / relative)

        argv = [
            str(Path(self.python()).parent / "ltx-2-mlx"), subcommand,
            "--model", str(repos[model.source]),
            f"--prompt={request.prompt}",
            "--output", str(output),
            "--seed", str(request.seed),
        ]
        if extras.get("low_ram", True):
            argv.append("--low-ram")
        if request.negative_prompt is not None:
            argv.append(f"--negative-prompt={request.negative_prompt}")
        if request.guidance_scale is not None:
            argv += ["--cfg-scale", str(request.guidance_scale)]

        if subcommand in ("retake", "extend"):
            source = file(inputs.source_video)
            argv += ["--video", source]
            if not high:
                argv.append("--distilled")
            if request.num_inference_steps is not None:
                argv += ["--steps", str(request.num_inference_steps)]
            info = probe(Path(source))
            fps = info.fps or 24.0
            if mode == "retake":
                # Latent frame 0 is pixel frame 0; latent k covers 8k-7..8k.
                first = math.floor(extras["start_seconds"] * fps)
                end = max(math.ceil(extras["end_seconds"] * fps), first + 1)
                stop = (end + 6) // 8 + 1
                if frames := info.frame_count():
                    stop = min(stop, (_usable_frames(frames) - 1) // 8 + 1)
                argv += ["--start", str((first + 7) // 8), "--end", str(stop)]
            else:
                frames = max(math.ceil(extras["extend_seconds"] * fps / 8), 1)
                argv += ["--extend-frames", str(frames),
                         "--direction", extras.get("direction", "after")]
            return argv

        argv += [
            "-H", str(request.height), "-W", str(request.width),
            "-f", str(request.num_frames), "--frame-rate", str(request.fps),
        ]
        for lora in loras.selected(model, request):
            argv += ["--lora", str(loras.local_path(lora.spec.path, repos)), str(lora.scale)]
        if request.num_inference_steps is not None:
            argv += ["--stage1-steps", str(request.num_inference_steps)]
        if "stage2_steps" in extras:
            argv += ["--stage2-steps", str(extras["stage2_steps"])]

        anchors = [(inputs.first_frame, "0"), (inputs.last_frame, "last")]
        for image, position in anchors:
            if image is None:
                continue
            argv += ["--image", file(image), position, "1.0"]
            if high and mode == "flf2v":
                argv.append("guide")  # the dev pipeline interpolates between soft anchors

        if subcommand == "ic-lora":
            video = inputs.control_video or inputs.source_video
            strength = 1.0 if request.strength is None else request.strength
            argv += ["--video-conditioning", file(video), str(strength)]
            topology = _topology(mode, request.control_type, extras)
            if topology != "two-stage":
                argv.append(f"--{topology}")
        elif high:
            argv.append("--two-stage")
            if mode == "flf2v":
                argv.append("--refine-audio")
        else:
            argv.append("--distilled")
        return argv

    def progress_parser(self, request: "JobRequest") -> Callable[[str], float | None]:
        """The engine prints one tqdm bar per stage; spread them over 0-95 %."""
        two_stages = request.mode in _GENERATE or (
            request.mode in _IC_LORA
            and _topology(request.mode, request.control_type, request.extra_params) == "two-stage"
        ) or (request.mode == "extend" and not _high(request.extra_params))
        stages = 2 if two_stages else 1
        stage, previous = 0, -1.0

        def parse(line: str) -> float | None:
            nonlocal stage, previous
            match = _BAR.search(line)
            if not match or not int(match[2]):
                return None
            fraction = int(match[1]) / int(match[2])
            if fraction < previous:  # a new bar started
                stage = min(stage + 1, stages - 1)
            previous = fraction
            return 95 * (stage + fraction) / stages

        return parse
