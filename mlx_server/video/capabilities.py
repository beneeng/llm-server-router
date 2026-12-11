"""What an engine can do with a model: the basis for rejecting a request at
submit time instead of an hour into a generation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

# Media a job can be given. API field names differ (see request.py).
INPUTS = (
    "first_frame", "last_frame", "source_video", "control_video", "mask", "reference_images",
    "audio",
)


@dataclass(frozen=True)
class ModeSpec:
    required: frozenset[str] = frozenset()
    optional: frozenset[str] = frozenset()
    # Tunables supported in this mode on top of Capabilities.fields.
    fields: frozenset[str] = frozenset()
    # False: size and length come from the source video and cannot be chosen.
    sized: bool = True
    # False: only the picture size comes from the source; the length can be chosen.
    canvas: bool = True

    def __post_init__(self) -> None:
        for name in ("required", "optional", "fields"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))


@dataclass(frozen=True)
class Capabilities:
    modes: Mapping[str, ModeSpec]
    default_size: str
    default_seconds: float
    default_fps: float
    # Tunables: seed, negative_prompt, guidance_scale, num_inference_steps,
    # strength, loras.
    fields: frozenset[str] = frozenset({"seed"})
    control_types: frozenset[str] = frozenset()
    # True if each control type is implemented by a LoRA from models.yaml.
    control_needs_lora: bool = True
    size_multiple: int = 32
    max_pixels: int = 1280 * 720
    fps_range: tuple[float, float] | None = None  # None: only default_fps
    # Valid frame counts are frame_offset + n * frame_step.
    frame_step: int = 1
    frame_offset: int = 1
    max_frames: int = 241
    # Engine-specific options: a type, or the tuple of allowed strings.
    extra_params: Mapping[str, type | tuple[str, ...]] = field(default_factory=dict)
    # Allowed (lowest, highest) value of numeric extra_params.
    extra_ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    integer_fps: bool = False
    max_references: int = 8
    # Video inputs that must be at least as long as the requested clip.
    covering_inputs: frozenset[str] = frozenset()
    video_mask: bool = True  # False: the mask must be a still image

    def __post_init__(self) -> None:
        for name in ("fields", "control_types", "covering_inputs"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))

    def nearest_frames(self, wanted: float) -> int:
        """The valid frame count closest to `wanted` (may exceed max_frames)."""
        steps = max(round((wanted - self.frame_offset) / self.frame_step), 0)
        return self.frame_offset + steps * self.frame_step

    def is_valid_frame_count(self, frames: int) -> bool:
        return (
            self.frame_offset <= frames <= self.max_frames
            and (frames - self.frame_offset) % self.frame_step == 0
        )
