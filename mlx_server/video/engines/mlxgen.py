"""mlx-gen (lpalbou/mlx-gen): Wan 2.2 A14B, Wan VACE 1.3B and Bernini-R 1.3B.

All three run through the `mlxgen-generate-wan` command. Flags and limits below
were read from the pinned release; check them again on a bump (the env test in
tests/video/test_video_engine_envs.py parses real command lines).
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Set
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...backend_base import JobBackend
from .. import loras
from ..capabilities import Capabilities, ModeSpec
from ..downloads import Download

if TYPE_CHECKING:
    from ...config import ModelConfig
    from ..schema import JobRequest

# Revisions the integration was written against. Other repos resolve to their
# default branch on first download and then stay cached.
PINNED = {
    "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit": "1a17fbea2649c576de844e08e79fe56296751efa",
    "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit": "39ee5f1f630789956f29f40b5c2c6d48c6e9a798",
    "Wan-AI/Wan2.1-VACE-1.3B-diffusers": "ec4d2cb062b548996b179d493fdd05340de702a1",
    "AbstractFramework/bernini-r-1.3B-diffusers-bf16": "09e82f824f708b43af142b398e1acd4068f12596",
    "lightx2v/Wan2.2-Lightning": "18bccf8884ec0a078eed79785eb4ef13ea16ce1e",
    "lightx2v/Wan2.2-Distill-Loras": "57adea585d1d21085e2dfc91ce3c7b646cdd9345",
}

_TUNABLES = {"seed", "negative_prompt", "guidance_scale", "num_inference_steps"}
_RESIZE = ("crop", "pad", "resize")
_A14B_EXTRAS = {"guidance_2": float, "flow_shift": float, "low_ram": bool, "resize_mode": _RESIZE}
_RANGES = {
    "guidance_2": (0, 30), "flow_shift": (0.01, 100), "conditioning_scale": (0, 10),
    "reference_guidance": (0, 30), "source_guidance": (0, 30),
}
# mlx-gen refuses shorter Bernini clips above this many steps, after loading.
_BERNINI_MIN_FRAMES = 25
_BERNINI_SHORT_STEPS = 12
_BERNINI_DEFAULT_STEPS = 40
_EXPERTS = ("high_noise_transformer", "low_noise_transformer")


def _wan(**kw) -> Capabilities:
    kw.setdefault("default_size", "832x480")
    kw.setdefault("default_seconds", 5)
    return Capabilities(
        default_fps=16, fps_range=(8, 30), integer_fps=True, size_multiple=16,
        max_pixels=1280 * 720, frame_step=4, frame_offset=1, max_frames=161,
        extra_ranges=_RANGES, **kw,
    )


_CAPABILITIES = {
    "wan-i2v": _wan(
        modes={
            "i2v": ModeSpec(required={"first_frame"}),
            "flf2v": ModeSpec(required={"first_frame", "last_frame"}),
        },
        fields=_TUNABLES | {"loras"},
        extra_params={**_A14B_EXTRAS, "solver": ("unipc", "euler")},
    ),
    "wan-t2v": _wan(
        modes={
            "t2v": ModeSpec(),
            "v2v": ModeSpec(required={"source_video"}, optional={"mask"}, fields={"strength"}),
        },
        fields=_TUNABLES | {"loras"},
        extra_params=_A14B_EXTRAS,
        covering_inputs={"source_video"},
        video_mask=False,
    ),
    "wan-vace": _wan(
        modes={
            "t2v": ModeSpec(),
            "ref2v": ModeSpec(required={"reference_images"}),
            "v2v": ModeSpec(required={"source_video"}, optional={"mask", "reference_images"}),
            "control": ModeSpec(required={"control_video"}, optional={"reference_images"}),
        },
        fields=_TUNABLES,
        control_types={"depth", "pose", "canny"},
        control_needs_lora=False,
        max_references=8,
        default_seconds=2,  # the 1.3B model takes hours for long clips
        extra_params={
            "conditioning_scale": float, "flow_shift": float, "low_ram": bool,
            "resize_mode": _RESIZE,
        },
        covering_inputs={"source_video", "control_video", "mask"},
    ),
    "bernini-1.3b": _wan(
        modes={
            "ref2v": ModeSpec(required={"reference_images"}),
            # The engine derives the picture size from the source (long edge at
            # most 848) and never renders more frames than the source covers.
            "v2v": ModeSpec(
                required={"source_video"}, optional={"reference_images"}, canvas=False
            ),
        },
        covering_inputs={"source_video"},
        default_size="848x480",
        fields=_TUNABLES,
        max_references=8,
        extra_params={
            "reference_guidance": float, "source_guidance": float, "flow_shift": float,
            "low_ram": bool,
        },
    ),
}

_EXTRA_FLAGS = {
    "guidance_2": "--guidance-2",
    "flow_shift": "--flow-shift",
    "solver": "--solver",
    "conditioning_scale": "--conditioning-scale",
    "reference_guidance": "--reference-guidance",
    "source_guidance": "--source-guidance",
}


class MlxGen(JobBackend):
    name = "mlxgen"
    env = "mlxgen"
    packages = ("mlx-gen==0.40.4",)
    families = frozenset(_CAPABILITIES)

    def capabilities(self, model: "ModelConfig") -> Capabilities:
        return _CAPABILITIES[model.video.family]

    def validate(self, model: "ModelConfig") -> None:
        super().validate(model)
        family = model.video.family
        if "loras" not in self.capabilities(model).fields:
            if model.video.loras:
                raise ValueError(f"family {family!r} does not support LoRAs in mlx-gen")
            return
        # Wan A14B has two expert transformers; an adapter belongs to one each.
        for name, lora in model.video.loras.items():
            if lora.high is None:
                raise ValueError(f"LoRA {name!r}: Wan A14B needs a `high` and a `low` file")

    def check_job(
        self,
        model: "ModelConfig",
        job: Mapping[str, Any],
        inputs: Set[str],
        videos: Mapping[str, Any],
    ) -> None:
        resizable = {"first_frame", "source_video", "control_video"}
        if "resize_mode" in job["extra_params"] and not inputs & resizable:
            raise ValueError("extra_params.resize_mode needs an image or video to resize")
        if model.video.family == "bernini-1.3b":
            steps = job.get("num_inference_steps") or _BERNINI_DEFAULT_STEPS
            if steps > _BERNINI_SHORT_STEPS and job["num_frames"] < _BERNINI_MIN_FRAMES:
                raise ValueError(
                    f"Bernini-R needs at least {_BERNINI_MIN_FRAMES} frames for more than "
                    f"{_BERNINI_SHORT_STEPS} steps (this request has {job['num_frames']}): "
                    "ask for a longer clip or use a longer source"
                )

    def downloads(self, model: "ModelConfig", request: "JobRequest") -> list[Download]:
        weights = Download(model.source, PINNED.get(model.source))
        return [weights, *loras.downloads(model, request, PINNED)]

    def command(
        self,
        model: "ModelConfig",
        request: "JobRequest",
        job_dir: Path,
        output: Path,
        repos: Mapping[str, Path],
    ) -> list[str]:
        family, inputs = model.video.family, request.inputs

        def file(relative: str) -> str:
            return str(job_dir / relative)

        argv = [
            str(Path(self.python()).parent / "mlxgen-generate-wan"),
            # The repo id, not the snapshot path: mlx-gen recognises the model
            # type by name and finds the cached snapshot itself.
            "--model", model.source,
            f"--prompt={request.prompt}",
            "--output", str(output),
            "--frames", str(request.num_frames),
            "--fps", str(int(request.fps)),
            "--seed", str(request.seed),
            "--json-events",
            "--no-prompt-cache",  # keep prompt data inside the job
        ]
        if request.width is not None:  # not for edits that keep the source size
            argv += ["--width", str(request.width), "--height", str(request.height)]
        if request.negative_prompt is not None:
            argv.append(f"--negative-prompt={request.negative_prompt}")
        for value, flag in (
            (request.guidance_scale, "--guidance"),
            (request.num_inference_steps, "--steps"),
            (request.strength, "--video-strength"),
        ):
            if value is not None:
                argv += [flag, str(value)]

        extras = dict(request.extra_params)
        resize = extras.pop("resize_mode", "crop")
        if extras.pop("low_ram", True):
            argv.append("--low-ram")
        for key, value in extras.items():
            argv += [_EXTRA_FLAGS[key], str(value)]

        if inputs.first_frame:
            # exact-resize honours the requested size (the default would derive
            # another one from the image); crop avoids distortion.
            argv += ["--image-path", file(inputs.first_frame),
                     "--canvas-policy", "exact-resize", "--resize-mode", resize]
        if inputs.last_frame:
            argv += ["--last-image", file(inputs.last_frame)]
        for reference in inputs.reference_images:
            argv += ["--reference-image", file(reference)]

        video = inputs.control_video or inputs.source_video
        if video:
            argv += ["--video-path", file(video)]
            if inputs.mask:
                argv += ["--video-mask-path", file(inputs.mask)]
            if family == "wan-t2v":
                argv += ["--solver", "unipc", "--resize-mode", resize]
            elif family == "wan-vace":
                # Without a mask the whole frame is conditioned on the video
                # ("repaint"): that is VACE's depth/pose/canny control, and a
                # restyle for plain video input. With a mask, the masked area is
                # generated anew.
                region = "generate" if inputs.mask else "repaint"
                argv += ["--vace-masked-region", region, "--resize-mode", resize]

        chosen = loras.selected(model, request)
        if chosen:
            paths, scales, roles = [], [], []
            for lora in chosen:
                for ref, role in zip((lora.spec.high, lora.spec.low), _EXPERTS):
                    paths.append(str(loras.local_path(ref, repos)))
                    scales.append(str(lora.scale))
                    roles.append(role)
            argv += ["--lora-paths", *paths, "--lora-scales", *scales,
                     "--lora-target-roles", *roles]
        return argv

    def parse_progress(self, line: str) -> float | None:
        if not line.startswith("{"):
            return None
        try:
            event = json.loads(line)
            if event["type"] != "runtime" or event["phase"] == "failed":
                return None
            fixed = {"generated": 95, "save": 97, "complete": 99}
            if event["phase"] in fixed:
                return fixed[event["phase"]]
            return 95 * float(event["progress"])  # denoising
        except (ValueError, KeyError, TypeError):
            return None
