"""Turn the fields of a video request into the fields of a job.

Pure validation, no HTTP and no files. Nothing is ignored silently: whatever a
model cannot honour is rejected with an explanation.
"""
from __future__ import annotations

import json
import math
import secrets
from collections.abc import Mapping, Set
from typing import TYPE_CHECKING, Any, get_args

from .config import parse_size
from .schema import Mode

if TYPE_CHECKING:
    from ..config import ModelConfig
    from .capabilities import Capabilities, ModeSpec
    from .media import VideoInfo

_SIZING = ("size", "width", "height", "seconds", "num_frames", "fps")
_TUNABLES = ("negative_prompt", "guidance_scale", "num_inference_steps", "strength", "seed")
SCALAR_FIELDS = frozenset(
    {"prompt", "mode", "control_type", "lora", "extra_params", *_SIZING, *_TUNABLES}
)
_MAX_TEXT = 20_000

# How callers supply each input.
_API_NAME = {
    "first_frame": "first_frame (input_reference, an image)",
    "last_frame": "last_frame",
    "source_video": "source_video (input_reference, a video)",
    "control_video": "control_video (control_reference)",
    "mask": "mask (mask_reference)",
    "reference_images": "reference_images (input_references)",
    "audio": "audio (input_audio)",
}


class InvalidRequest(ValueError):
    pass


def _names(inputs: Set[str]) -> str:
    return ", ".join(_API_NAME[i] for i in sorted(inputs)) or "none"


def _number(name: str, value: Any, kind: type, low: float, high: float) -> Any:
    try:
        if isinstance(value, bool):
            raise ValueError
        if kind is int:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            number: Any = int(value)
        else:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise InvalidRequest(f"{name} must be {'an integer' if kind is int else 'a number'}") from None
    if not low <= number <= high:
        raise InvalidRequest(f"{name} must be between {low:g} and {high:g}")
    return number


def _text(name: str, value: Any) -> str:
    if isinstance(value, str) and "\0" in value:
        raise InvalidRequest(f"{name} must not contain null bytes")
    if not isinstance(value, str) or len(value) > _MAX_TEXT:
        raise InvalidRequest(f"{name} must be text of at most {_MAX_TEXT} characters")
    return value


def _json(name: str, value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        raise InvalidRequest(f"{name} must be valid JSON") from None


def _mode(requested: Any, inputs: Set[str]) -> str:
    if requested is not None:
        if requested not in get_args(Mode):
            raise InvalidRequest(f"Unknown mode {requested!r}. Modes: {', '.join(get_args(Mode))}")
        return requested
    if "control_video" in inputs:
        return "control"
    if inputs & {"source_video", "mask"}:
        return "v2v"
    if "first_frame" in inputs:
        return "flf2v" if "last_frame" in inputs else "i2v"
    if "last_frame" in inputs:
        raise InvalidRequest("last_frame needs a first_frame (input_reference, an image)")
    return "ref2v" if "reference_images" in inputs else "t2v"


def _check_inputs(model: str, mode: str, spec: "ModeSpec", inputs: Set[str]) -> None:
    if missing := spec.required - inputs:
        raise InvalidRequest(
            f"Mode '{mode}' of model '{model}' needs {_names(missing)}; given: {_names(inputs)}"
        )
    if extra := inputs - spec.required - spec.optional:
        raise InvalidRequest(f"Mode '{mode}' of model '{model}' does not use {_names(extra)}")


def _picture(
    caps: "Capabilities", fields: Mapping[str, Any], default: str | None
) -> dict[str, int]:
    if "width" in fields:
        width = _number("width", fields["width"], int, 1, 8192)
        height = _number("height", fields["height"], int, 1, 8192)
    else:
        try:
            width, height = parse_size(str(fields.get("size") or default or caps.default_size))
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
    if width % caps.size_multiple or height % caps.size_multiple:
        raise InvalidRequest(
            f"size {width}x{height}: width and height must be multiples of {caps.size_multiple}"
        )
    if width * height > caps.max_pixels:
        raise InvalidRequest(f"size {width}x{height} exceeds {caps.max_pixels} pixels")
    return {"width": width, "height": height}


def _sizing(
    model: "ModelConfig",
    caps: "Capabilities",
    fields: Mapping[str, Any],
    videos: Mapping[str, "VideoInfo"],
    canvas: bool,
) -> dict:
    defaults = model.video.defaults
    picture: dict[str, int] = {}
    if not canvas:
        if given := [f for f in ("size", "width", "height") if f in fields]:
            raise InvalidRequest(
                f"This mode takes the picture size from the source video; remove {', '.join(given)}"
            )
    elif ("width" in fields) != ("height" in fields):
        raise InvalidRequest("width and height must be given together")
    elif "size" in fields and "width" in fields:
        raise InvalidRequest("Give either size or width/height, not both")
    else:
        picture = _picture(caps, fields, defaults.size)

    low, high = caps.fps_range or (caps.default_fps, caps.default_fps)
    requested_fps = fields.get("fps", defaults.fps if defaults.fps is not None else caps.default_fps)
    fps = _number("fps", requested_fps, float, low, high)
    if caps.integer_fps and not fps.is_integer():
        raise InvalidRequest("fps must be an integer for this model")

    if "num_frames" in fields and "seconds" in fields:
        raise InvalidRequest("Give either seconds or num_frames, not both")
    if "num_frames" in fields:
        frames = _number("num_frames", fields["num_frames"], int, 1, 100_000)
        if not caps.is_valid_frame_count(frames):
            raise InvalidRequest(
                f"num_frames must be {caps.frame_offset} + n*{caps.frame_step}, "
                f"at most {caps.max_frames} (closest: "
                f"{min(caps.nearest_frames(frames), caps.max_frames)})"
            )
    else:
        wanted = fields.get("seconds", defaults.seconds or caps.default_seconds)
        seconds = _number("seconds", wanted, float, 0.01, 3600)
        frames = caps.nearest_frames(seconds * fps)
        if frames > caps.max_frames:
            raise InvalidRequest(
                f"seconds={seconds:g} exceeds the limit of {caps.max_frames} frames "
                f"({caps.max_frames / fps:.1f}s at {fps:g} fps)"
            )
    explicit = "num_frames" in fields or "seconds" in fields
    known = {name for name, info in videos.items() if info.duration is not None}
    for name in sorted(caps.covering_inputs & known):
        length = videos[name].duration
        available = math.floor(length * fps + 0.5)
        if frames <= available:
            continue
        shorter = caps.nearest_frames(available)
        if shorter > available:
            shorter -= caps.frame_step
        if shorter < caps.frame_offset or available < 1:
            raise InvalidRequest(f"{_API_NAME[name]} is too short ({length:.2f}s)")
        if explicit:
            raise InvalidRequest(
                f"{_API_NAME[name]} is {length:.2f}s long, but {frames} frames at "
                f"{fps:g} fps need {frames / fps:.2f}s (at most {shorter} frames)"
            )
        frames = shorter  # nothing was asked for: follow the source
    return {**picture, "fps": fps, "num_frames": frames, "seconds": frames / fps}


def _loras(model: "ModelConfig", value: Any) -> list[dict]:
    selected = {name: None for name in model.video.default_loras}
    if value is None:
        return [{"name": n, "scale": s} for n, s in selected.items()]
    entries = _json("lora", value)
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, list):
        raise InvalidRequest('lora must be {"name": ..., "scale": ...} or a list of those')
    requested: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or "name" not in entry or set(entry) - {"name", "scale"}:
            raise InvalidRequest('Each lora needs "name" and optionally "scale", nothing else')
        name = entry["name"]
        if not isinstance(name, str) or name not in model.video.loras:
            raise InvalidRequest(
                f"Unknown lora {name!r}. Declared for this model: "
                f"{sorted(model.video.loras) or 'none'}"
            )
        if name in requested:
            raise InvalidRequest(f"lora {name!r} is listed twice")
        requested.add(name)
        scale = entry.get("scale")
        selected[name] = None if scale is None else _number("lora scale", scale, float, -10, 10)
    return [{"name": n, "scale": s} for n, s in selected.items()]


def check_extra_params(caps: "Capabilities", params: Mapping[str, Any]) -> None:
    for key, item in params.items():
        kind = caps.extra_params.get(key)
        if kind is None:
            raise InvalidRequest(
                f"Unknown extra_params key {key!r}. Supported: {sorted(caps.extra_params) or 'none'}"
            )
        if isinstance(kind, tuple):
            if item not in kind:
                raise InvalidRequest(f"extra_params.{key} must be one of {', '.join(kind)}")
            continue
        accepted = (int, float) if kind is float else kind
        if not isinstance(item, accepted) or (isinstance(item, bool) and kind is not bool):
            raise InvalidRequest(f"extra_params.{key} must be of type {kind.__name__}")
        if kind is float:
            try:
                finite = math.isfinite(float(item))
            except OverflowError:
                finite = False
            if not finite:
                raise InvalidRequest(f"extra_params.{key} must be a finite number")
        if bounds := caps.extra_ranges.get(key):
            low, high = bounds
            if not low <= item <= high:
                raise InvalidRequest(
                    f"extra_params.{key} must be between {low:g} and {high:g}"
                )


def _extra_params(caps: "Capabilities", value: Any, defaults: Mapping[str, Any]) -> dict:
    params = {} if value is None else _json("extra_params", value)
    if not isinstance(params, dict):
        raise InvalidRequest("extra_params must be a JSON object")
    merged = {**defaults, **params}
    check_extra_params(caps, merged)
    return merged


def build_job_fields(
    model: "ModelConfig",
    fields: Mapping[str, Any],
    inputs: Set[str],
    reference_count: int = 0,
    videos: Mapping[str, "VideoInfo"] | None = None,
) -> dict[str, Any]:
    """`fields`: the scalar request fields; `inputs`: which media were supplied;
    `videos`: what is known about every supplied input that is a video, plus
    the `AudioInfo` of an audio input under "audio"."""
    videos = videos or {}
    if unknown := set(fields) - SCALAR_FIELDS:
        raise InvalidRequest(
            f"Unknown field(s): {', '.join(sorted(unknown))}. "
            f"Supported: {', '.join(sorted(SCALAR_FIELDS))}"
        )
    prompt = _text("prompt", fields.get("prompt"))
    if not prompt.strip():
        raise InvalidRequest("prompt must not be empty")

    caps = model.resolve_backend().capabilities(model)
    mode = _mode(fields.get("mode"), inputs)
    spec = caps.modes.get(mode)
    if spec is None:
        raise InvalidRequest(
            f"Model '{model.name}' does not support mode '{mode}' (inputs: {_names(inputs)}). "
            f"Supported modes: {', '.join(caps.modes)}"
        )
    _check_inputs(model.name, mode, spec, inputs)
    if reference_count > caps.max_references:
        raise InvalidRequest(
            f"Model '{model.name}' takes at most {caps.max_references} reference images"
        )
    if "mask" in videos and not caps.video_mask:
        raise InvalidRequest(f"Model '{model.name}' takes a still image as mask, not a video")
    job: dict[str, Any] = {"mode": mode, "prompt": prompt}

    if spec.sized:
        job.update(_sizing(model, caps, fields, videos, spec.canvas))
    elif given := [f for f in _SIZING if f in fields]:
        raise InvalidRequest(
            f"Mode '{mode}' takes size and length from the source video; remove {', '.join(given)}"
        )

    allowed = caps.fields | spec.fields
    given = {f for f in _TUNABLES if f in fields} | ({"lora"} if "lora" in fields else set())
    if unsupported := {f for f in given if ("loras" if f == "lora" else f) not in allowed}:
        raise InvalidRequest(
            f"Model '{model.name}' in mode '{mode}' does not support: "
            f"{', '.join(sorted(unsupported))}"
        )
    values = {
        name: fields.get(name, getattr(model.video.defaults, name, None))
        for name in _TUNABLES if name in allowed
    }
    if (v := values.get("negative_prompt")) is not None:
        job["negative_prompt"] = _text("negative_prompt", v)
    if (v := values.get("guidance_scale")) is not None:
        job["guidance_scale"] = _number("guidance_scale", v, float, 0, 30)
    if (v := values.get("num_inference_steps")) is not None:
        job["num_inference_steps"] = _number("num_inference_steps", v, int, 1, 200)
    if (v := values.get("strength")) is not None:
        job["strength"] = _number("strength", v, float, 0.01, 1)
    if "seed" in allowed:
        seed = values.get("seed")
        job["seed"] = (
            secrets.randbelow(2**31) if seed is None else _number("seed", seed, int, 0, 2**32 - 1)
        )

    control_type = fields.get("control_type")
    if "control_video" in inputs:
        usable = sorted(
            t for t in caps.control_types
            if not caps.control_needs_lora or t in model.video.control_loras
        )
        if control_type not in usable:
            raise InvalidRequest(
                f"control_type {control_type!r} is not available for model '{model.name}'. "
                f"Available: {usable or 'none'}"
            )
        job["control_type"] = control_type
    elif control_type is not None:
        raise InvalidRequest("control_type is only valid together with control_reference")

    if "loras" in allowed:
        job["loras"] = _loras(model, fields.get("lora"))
    elif model.video.default_loras:
        raise InvalidRequest(
            f"Model '{model.name}' declares default_loras, but mode '{mode}' cannot apply them"
        )
    job["extra_params"] = _extra_params(
        caps, fields.get("extra_params"), model.video.defaults.extra_params
    )
    try:
        model.resolve_backend().check_job(model, job, inputs, videos)
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from None
    return job
