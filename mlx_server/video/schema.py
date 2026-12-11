"""Job records as stored on disk: what was asked for and how far it got."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from .config import ControlType

if TYPE_CHECKING:
    from ..config import ModelConfig

Mode = Literal["t2v", "i2v", "flf2v", "v2v", "ref2v", "control", "retake", "extend", "a2v"]
# The four states of the OpenAI Videos API.
Status = Literal["queued", "in_progress", "completed", "failed"]
# What an in_progress job is doing right now (our extension).
Stage = Literal["provisioning", "downloading", "waiting_memory", "generating", "postprocessing"]

TERMINAL: frozenset[str] = frozenset({"completed", "failed"})


class JobInputs(BaseModel):
    """Uploaded media, as paths relative to the job directory."""

    first_frame: str | None = None
    last_frame: str | None = None
    source_video: str | None = None
    control_video: str | None = None
    mask: str | None = None
    reference_images: list[str] = []
    audio: str | None = None


class JobLora(BaseModel):
    name: str
    scale: float | None = None  # None → the scale declared in models.yaml


class JobRequest(BaseModel):
    """Immutable after creation."""

    id: str
    created_at: float
    model: str
    mode: Mode
    prompt: str
    # The model entry at submit time, so a config edit cannot change a queued job.
    snapshot: dict[str, Any]
    seconds: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    num_frames: int | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    strength: float | None = None
    control_type: ControlType | None = None
    loras: list[JobLora] = []
    inputs: JobInputs = JobInputs()
    extra_params: dict[str, Any] = {}
    memory_wait_timeout_s: float = 3600

    def model_entry(self) -> "ModelConfig":
        from ..config import ModelConfig

        return ModelConfig(**self.snapshot)


class JobError(BaseModel):
    code: str
    message: str


class JobOutput(BaseModel):
    """What the finished video actually is."""

    width: int
    height: int
    fps: float | None = None
    frames: int | None = None
    duration: float | None = None


class JobState(BaseModel):
    status: Status = "queued"
    stage: Stage | None = None
    progress: int = 0
    error: JobError | None = None
    started_at: float | None = None
    completed_at: float | None = None
    peak_memory_gb: float | None = None
    output: JobOutput | None = None
