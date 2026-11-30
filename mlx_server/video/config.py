"""The `video:` block of a model entry in models.yaml.

Strict on purpose: a misspelled key silently ignored would only show up after a
generation that took an hour.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ControlType = Literal["layout", "depth", "pose", "canny"]

_SIZE = re.compile(r"[1-9]\d*x[1-9]\d*")


def parse_size(value: str) -> tuple[int, int]:
    """'768x448' → (768, 448)."""
    if not _SIZE.fullmatch(value):
        raise ValueError(f"size must look like WIDTHxHEIGHT, got {value!r}")
    width, height = value.split("x")
    return int(width), int(height)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VideoLora(_Strict):
    """A LoRA addressable by name. Each file is a local path or `org/repo:file`.

    Dual-expert models (Wan A14B) take one adapter per expert: `high` + `low`.
    """

    path: str | None = None
    high: str | None = None
    low: str | None = None
    scale: float = 1.0

    @model_validator(mode="after")
    def _one_shape(self) -> "VideoLora":
        single = self.path is not None and self.high is None and self.low is None
        pair = self.path is None and self.high is not None and self.low is not None
        if not (single or pair):
            raise ValueError("a LoRA needs either `path`, or both `high` and `low`")
        return self

    def files(self) -> list[str]:
        return [f for f in (self.path, self.high, self.low) if f is not None]


class VideoDefaults(_Strict):
    """Request values used when the caller does not send them."""

    seconds: float | None = Field(None, gt=0)
    size: str | None = None
    fps: float | None = Field(None, gt=0)
    num_inference_steps: int | None = Field(None, gt=0)
    guidance_scale: float | None = None
    negative_prompt: str | None = None
    strength: float | None = Field(None, gt=0, le=1)
    extra_params: dict[str, Any] = {}

    @field_validator("size")
    @classmethod
    def _check_size(cls, v: str | None) -> str | None:
        if v is not None:
            parse_size(v)
        return v


class VideoConfig(_Strict):
    # Selects the capability set within the backend, e.g. "wan-i2v".
    family: str
    defaults: VideoDefaults = VideoDefaults()
    loras: dict[str, VideoLora] = {}
    # Applied to every job of this model (e.g. a step-distillation LoRA).
    default_loras: list[str] = []
    # Control video type → LoRA that implements it.
    control_loras: dict[ControlType, str] = {}
    # A job that prints nothing for this long is considered stuck.
    stall_timeout_minutes: float = Field(60, gt=0)
    max_runtime_minutes: float = Field(720, gt=0)

    @model_validator(mode="after")
    def _references_exist(self) -> "VideoConfig":
        used = [*self.default_loras, *self.control_loras.values()]
        missing = sorted(set(used) - set(self.loras))
        if missing:
            raise ValueError(f"LoRA(s) referenced but not declared in `loras`: {missing}")
        return self
