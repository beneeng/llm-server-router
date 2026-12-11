from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from .audio_families import FAMILIES
from .backends import BACKENDS
from .video.config import VideoConfig

if TYPE_CHECKING:
    from .backends import Backend

CONFIG_PATH = Path(os.environ.get("MLX_CONFIG", "~/.config/mlx/models.yaml")).expanduser()
# Overlays given to the last `mlx start`; read by the router and the other commands.
OVERLAY_STATE = Path("~/.local/share/mlx/overlays.json").expanduser()
_OVERLAY_KEYS = frozenset({"server", "sliders", "toggles", "models"})
_SLIDER_ID =re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ModelDefaults(BaseModel):
    # LLM generation
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    min_p: float | None = None
    max_tokens: int | None = None
    thinking_token_budget: int | None = None
    # Image generation
    steps: int | None = None
    guidance_scale: float | None = None
    width: int | None = None
    height: int | None = None
    seed: int | None = None

    def as_request_fields(self) -> dict[str, Any]:
        """Return only the fields that have non-None values."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class _AdapterFile(BaseModel):
    """What sliders and toggles share: a local LoRA file, an optional trigger and a description."""

    model_config = ConfigDict(extra="forbid")

    path: str
    # Phrase appended to the prompt while the adapter is active.
    trigger: str | None = None
    # Short name clients show next to the control; the file names are meaningless.
    label: str | None = None
    description: str | None = None

    @field_validator("path")
    @classmethod
    def _local_file(cls, v: str) -> str:
        # Only local files: the server must never download one named in a config
        # typo, and it does not run in the user's directory. Existence is checked
        # by the model server, so a missing file does not break the whole CLI.
        path = os.path.expanduser(v)
        if not os.path.isabs(path) or not path.endswith(".safetensors"):
            raise ValueError(f"must be an absolute path (or ~/...) to a .safetensors file, got {v!r}")
        return path

    @field_validator("trigger", "label")
    @classmethod
    def _non_blank(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("must not be blank")
        return v.strip() if v is not None else None


class SliderDef(_AdapterFile):
    """A slider LoRA: each image request picks its strength."""

    # Allowed strength range. 0 means off, so it is always inside.
    min: float = Field(allow_inf_nan=False)
    max: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_range(self) -> "SliderDef":
        if not (self.min <= 0 <= self.max and self.min < self.max):
            raise ValueError(f"need min <= 0 <= max and min < max, got min={self.min}, max={self.max}")
        return self


class EditDef(BaseModel):
    """Marks a toggle as an in-context edit LoRA (needs the source image as reference tokens)."""

    model_config = ConfigDict(extra="forbid")

    # Extra attention weight on the source tokens when this toggle is on (1 = none).
    ref_boost: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    # Longest side of the source image as the vision encoder sees it (0 = native size).
    grounding_px: int = Field(default=768, ge=0)


class ToggleDef(_AdapterFile):
    """An optional LoRA: each image request turns it on or off, at this fixed strength."""

    scale: float = Field(default=1.0, allow_inf_nan=False)
    # Toggles of one group that are on together use `scale_shared` instead of `scale`
    # (LoRAs trained on the same lineage add up to noise at full strength).
    group: str | None = None
    scale_shared: float | None = Field(default=None, allow_inf_nan=False)
    edit: EditDef | None = None

    @field_validator("scale", "scale_shared")
    @classmethod
    def _not_zero(cls, v: float | None) -> float | None:
        if v == 0:
            raise ValueError("must not be 0 (that would be a toggle that does nothing)")
        return v

    @field_validator("group")
    @classmethod
    def _group_not_blank(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("must not be blank")
        return v.strip() if v is not None else None

    @model_validator(mode="after")
    def _shared_needs_group(self) -> "ToggleDef":
        if self.scale_shared is not None and self.group is None:
            raise ValueError("scale_shared needs a group")
        return self


class AudioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A key of audio_families.FAMILIES.
    family: str

    @field_validator("family")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in FAMILIES:
            raise ValueError(f"Unknown audio family {v!r}. Valid: {sorted(FAMILIES)}")
        return v


class ModelConfig(BaseModel):
    name: str
    source: str
    # Arbitrary extra flags forwarded verbatim to the backend subprocess, e.g.:
    #   ["--chat-template-args", '{"enable_thinking": false}']
    #   ["--decode-concurrency", "16"]
    #   ["--quantize", "8"]  (for mflux image models)
    extra_args: list[str] = []
    # Environment variables of the backend process, on top of the backend's own
    # (these win). For engine switches that have no command-line flag.
    env: dict[str, str] = {}
    # oMLX only: per-model settings written into the model's model_settings.json
    # (e.g. trust_remote_code, mtp_enabled, qwen4_ple_ssd_offload). oMLX has no
    # command-line flag for them.
    omlx_settings: dict[str, Any] = {}
    defaults: ModelDefaults = ModelDefaults()
    protected: bool = False
    # False → requests for this model never evict another model. If it does not
    # fit under max_total_memory_gb / min_free_memory_gb it is not started (503);
    # once running it is served regardless of memory pressure. Others can still
    # evict it. For small side models that must not displace the main one.
    may_evict: bool = True
    # Which serving engine runs this model. Must be a key in backends.BACKENDS
    # (e.g. "mlx-lm", "mlx-vlm", "mlx-audio", "mflux"). The backend determines the
    # wrapper, the Python env, capabilities, and request transforms.
    backend: str = "mlx-lm"
    # Override for image-url input support. None → use the backend's default
    # (e.g. a model on the mlx-lm backend that should still accept image content).
    multimodal: bool | None = None
    # True → MTP speculative decoding is active; thinking_token_budget is incompatible
    # and is stripped by the router rather than forwarded as thinking_budget.
    mtp: bool = False
    # True → pass --enable-thinking to mlx_vlm.server, allowing per-request thinking
    # control. Set only for models that support thinking mode (Qwen3). Gemma4 emits
    # <|channel>thought tokens by default when this flag is present.
    thinking: bool = False
    # Rewrites the request's `reasoning_effort` per model, e.g. {high: xhigh}.
    # For chat templates that accept only a fixed set of effort names (Qwen3.8
    # takes xhigh/medium/low and raises on the OpenAI-style "high" that clients
    # such as opencode send). Values not in the map pass through unchanged.
    reasoning_effort_map: dict[str, str] = {}
    # When True, mlx start skips this model; it is started on the first request
    # via MemoryManager.ensure_model_ready().  mlx start --model NAME ignores
    # this flag and starts the model explicitly regardless.
    lazy: bool = True
    # Expected total footprint (weights + KV cache) in GB. Used for pre-eviction
    # budgeting: we clear this much room BEFORE starting the model. Set conservatively
    # (i.e. larger than actual weights) to account for KV-cache pre-allocation.
    memory_gb: float | None = None
    # Settings of a video (job backend) model. Required for those, forbidden for
    # server models.
    video: VideoConfig | None = None
    # What an mlx-audio model can do (voice cloning, word timestamps, separation).
    # Optional: without it the model does plain speech or transcription.
    audio: AudioConfig | None = None
    # Ids from the top-level `sliders:` registry that requests to this image model
    # may use. Their order is the order of application and of appended triggers.
    sliders: list[str] = []
    # Ids from the top-level `toggles:` registry; applied after the sliders.
    toggles: list[str] = []
    # Assigned at load time by ServerConfig; stays 0 for job models.
    port: int = 0
    # The definitions behind `sliders` and `toggles`, filled in by ServerConfig.
    _slider_defs: dict[str, SliderDef] = PrivateAttr(default_factory=dict)
    _toggle_defs: dict[str, ToggleDef] = PrivateAttr(default_factory=dict)

    @field_validator("source")
    @classmethod
    def _expand_source(cls, v: str) -> str:
        # Local checkpoints may be written as ~/...; HF repo ids never start with ~.
        return os.path.expanduser(v) if v.startswith("~") else v

    def process_env(self) -> dict[str, str]:
        """What the backend process gets on top of the inherited environment."""
        return self.resolve_backend().env_vars(self) | self.env

    @model_validator(mode="after")
    def _check_backend(self) -> "ModelConfig":
        if self.backend not in BACKENDS:
            raise ValueError(
                f"Unknown backend {self.backend!r} for model {self.name!r}. "
                f"Valid backends: {sorted(BACKENDS)}"
            )
        return self

    @model_validator(mode="after")
    def _check_audio(self) -> "ModelConfig":
        backend = BACKENDS[self.backend]
        if self.audio is None:
            if backend.needs_audio_family:
                raise ValueError(
                    f"Model {self.name!r}: backend {self.backend!r} needs `audio: {{family: ...}}`, "
                    f"one of {sorted(backend.audio_families)}"
                )
            return self
        if self.audio.family not in backend.audio_families:
            valid = sorted(backend.audio_families) or "none: this is not an audio backend"
            raise ValueError(
                f"Model {self.name!r}: backend {self.backend!r} does not serve the audio family "
                f"{self.audio.family!r}. Valid: {valid}"
            )
        return self

    @model_validator(mode="after")
    def _check_video(self) -> "ModelConfig":
        backend = BACKENDS[self.backend]
        if backend.kind != "job":
            if self.video is not None:
                raise ValueError(
                    f"Model {self.name!r}: a `video:` block is only valid for video backends"
                )
            return self
        if self.video is None:
            raise ValueError(f"Model {self.name!r}: backend {self.backend!r} needs a `video:` block")
        if self.memory_gb is None:
            raise ValueError(
                f"Model {self.name!r}: video models need `memory_gb` to reserve memory for a job"
            )
        if self.video.family not in backend.families:
            raise ValueError(
                f"Model {self.name!r}: unknown family {self.video.family!r} for backend "
                f"{self.backend!r}. Valid: {sorted(backend.families)}"
            )
        if self.extra_args or self.defaults.as_request_fields():
            raise ValueError(
                f"Model {self.name!r}: `extra_args` and `defaults` apply to servers; "
                "configure video models in the `video:` block"
            )
        try:
            backend.validate(self)
        except ValueError as exc:
            raise ValueError(f"Model {self.name!r}: {exc}") from exc
        return self

    @model_validator(mode="after")
    def _check_sliders(self) -> "ModelConfig":
        if not self.sliders and not self.toggles:
            return self
        if not BACKENDS[self.backend].supports_sliders:
            raise ValueError(
                f"Model {self.name!r}: backend {self.backend!r} does not support sliders or toggles"
            )
        if len(set(self.sliders)) != len(self.sliders):
            raise ValueError(f"Model {self.name!r}: a slider is listed more than once")
        if len(set(self.toggles)) != len(self.toggles):
            raise ValueError(f"Model {self.name!r}: a toggle is listed more than once")
        return self

    def slider_defs(self) -> list[tuple[str, SliderDef]]:
        """(id, definition) of this model's sliders, in `sliders` order."""
        missing = [i for i in self.sliders if i not in self._slider_defs]
        if missing:
            raise ValueError(
                f"Model {self.name!r}: sliders {missing} are only resolved by ServerConfig"
            )
        return [(i, self._slider_defs[i]) for i in self.sliders]

    def toggle_defs(self) -> list[tuple[str, ToggleDef]]:
        """(id, definition) of this model's toggles, in `toggles` order."""
        missing = [i for i in self.toggles if i not in self._toggle_defs]
        if missing:
            raise ValueError(
                f"Model {self.name!r}: toggles {missing} are only resolved by ServerConfig"
            )
        return [(i, self._toggle_defs[i]) for i in self.toggles]

    @property
    def is_job(self) -> bool:
        return self.resolve_backend().kind == "job"

    def resolve_backend(self) -> "Backend":
        return BACKENDS[self.backend]

    @property
    def modality(self) -> str:
        """Output modality, derived from the backend (for display/routing)."""
        return self.resolve_backend().primary_modality()

    @property
    def accepts_image_input(self) -> bool:
        if self.multimodal is not None:
            return self.multimodal
        return self.resolve_backend().accepts_image_input

    def backend_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def server_args(self) -> list[str]:
        return self.resolve_backend().build_args(self, self.port)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 6300
    base_port: int = 6301
    max_total_memory_gb: float | None = None
    # Hard floor: refuse to start a model (503) when free system RAM would drop
    # below this after loading. Backstop against swap/OOM when cap alone is not
    # enough (e.g. KV-cache spikes during the first inference pass).
    min_free_memory_gb: float = 8.0
    # Before force-killing an in-flight (busy) LRU victim during eviction, wait
    # up to this long for it to finish its current request(s). If it doesn't
    # finish in time, it is force-stopped anyway so memory pressure can't
    # deadlock the system indefinitely.
    evict_wait_timeout_seconds: float = 300.0
    # Opt-in (default off). Read-only technical dashboard at /_dashboard/ (numbers only, never prompts
    # or responses). Per-request metrics are kept in a SQLite file under
    # ~/.local/share/mlx/ and survive restarts; the newest N rows are retained.
    dashboard_enabled: bool = False
    metrics_retention_rows: int = 50_000
    # Video jobs (/v1/videos). Finished jobs and their files are deleted this
    # long after they ended.
    video_ttl_hours: float = 168
    # Submissions are refused (429) while this many jobs are queued or running.
    video_max_queued: int = 20
    # A job that cannot reserve its memory within this time fails.
    video_memory_wait_minutes: float = 60
    # Largest accepted request body of POST /v1/videos, uploads included.
    video_upload_limit_mb: int = 1024
    # Registries of slider and toggle LoRAs; image models pick from them with their
    # `sliders:` and `toggles:` lists. One id space: the wrapper caches files per id.
    sliders: dict[str, SliderDef] = {}
    toggles: dict[str, ToggleDef] = {}
    models: list[ModelConfig] = []

    @model_validator(mode="after")
    def resolve_adapters(self) -> "ServerConfig":
        for kind, registry in (("slider", self.sliders), ("toggle", self.toggles)):
            for adapter_id in registry:
                if not _SLIDER_ID.fullmatch(adapter_id):
                    raise ValueError(
                        f"Invalid {kind} id {adapter_id!r}: use letters, digits, '.', '_' and '-', "
                        "starting with a letter or digit"
                    )
        both = sorted(set(self.sliders) & set(self.toggles))
        if both:
            raise ValueError(f"Ids must be unique, but an id is both a slider and a toggle: {both}")
        for model in self.models:
            for kind, wanted, registry in (("slider", model.sliders, self.sliders),
                                           ("toggle", model.toggles, self.toggles)):
                unknown = [i for i in wanted if i not in registry]
                if unknown:
                    raise ValueError(
                        f"Model {model.name!r}: unknown {kind}(s) {unknown}. "
                        f"Defined: {sorted(registry)}"
                    )
            model._slider_defs = {i: self.sliders[i] for i in model.sliders}
            model._toggle_defs = {i: self.toggles[i] for i in model.toggles}
        return self

    @model_validator(mode="after")
    def assign_ports(self) -> "ServerConfig":
        # Job models have no server; skipping them keeps adding one from shifting
        # the ports of the server models listed after it.
        for i, model in enumerate(m for m in self.models if not m.is_job):
            if model.port == 0:
                model.port = self.base_port + i
        return self

    def model_by_name(self, name: str) -> ModelConfig | None:
        return next((m for m in self.models if m.name == name), None)


def parse_listen_address(address: str) -> tuple[str, int | None]:
    """Parse 'host:port' or 'host' into (host, optional_port).

    Examples:
        "0.0.0.0:6300"  → ("0.0.0.0", 6300)
        "0.0.0.0"       → ("0.0.0.0", None)
        "127.0.0.1"     → ("127.0.0.1", None)
    """
    if ":" in address:
        parts = address.rsplit(":", 1)
        if parts[1].isdigit():
            return parts[0], int(parts[1])
    return address, None


class OverlayError(ValueError):
    """A config overlay is missing, malformed or produces an invalid config."""


def _read_overlay(path: Path) -> dict[str, Any]:
    """Read one overlay file and check its shape; every problem names the file."""
    if not path.is_file():
        raise OverlayError(f"Config overlay not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise OverlayError(f"Config overlay {path} is not valid YAML: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise OverlayError(f"Config overlay {path}: top level must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - _OVERLAY_KEYS)
    if unknown:
        raise OverlayError(
            f"Config overlay {path}: unknown top-level key(s) {unknown}. Allowed: {sorted(_OVERLAY_KEYS)}"
        )
    for key in ("server", "sliders", "toggles"):
        if raw.get(key) is not None and not isinstance(raw[key], dict):
            raise OverlayError(f"Config overlay {path}: `{key}` must be a mapping")
    models = raw.get("models")
    if models is not None and not isinstance(models, list):
        raise OverlayError(f"Config overlay {path}: `models` must be a list")
    seen: set[str] = set()
    for entry in models or []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name:
            raise OverlayError(f"Config overlay {path}: every model needs a `name`, got {entry!r}")
        if name in seen:
            raise OverlayError(f"Config overlay {path}: model {name!r} is defined twice")
        seen.add(name)
    return raw


def merge_overlays(base: dict[str, Any], overlays: Sequence[Path]) -> dict[str, Any]:
    """Apply overlay files over the raw base config, in order; later ones win.

    `server` is merged key by key. A slider, toggle or model with the same id/name
    as an existing one replaces it completely (a model keeps its list position so
    the auto-assigned ports of the others do not move); new ones are appended.
    """
    merged: dict[str, Any] = {
        "server": dict(base.get("server") or {}),
        "sliders": dict(base.get("sliders") or {}),
        "toggles": dict(base.get("toggles") or {}),
        "models": list(base.get("models") or []),
    }
    for path in overlays:
        raw = _read_overlay(path)
        merged["server"].update(raw.get("server") or {})
        merged["sliders"].update(raw.get("sliders") or {})
        merged["toggles"].update(raw.get("toggles") or {})
        index = {m["name"]: i for i, m in enumerate(merged["models"])}
        for entry in raw.get("models") or []:
            if entry["name"] in index:
                merged["models"][index[entry["name"]]] = entry
            else:
                index[entry["name"]] = len(merged["models"])
                merged["models"].append(entry)
    return merged


def saved_overlays() -> list[Path]:
    """Overlays the last `mlx start` was given (empty if none)."""
    try:
        return [Path(p) for p in json.loads(OVERLAY_STATE.read_text())]
    except FileNotFoundError:
        return []


def save_overlays(paths: Sequence[Path]) -> None:
    """Remember the overlays so the router and the other commands load the same config."""
    OVERLAY_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OVERLAY_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps([str(p) for p in paths]))
    os.replace(tmp, OVERLAY_STATE)


def clear_overlays() -> None:
    OVERLAY_STATE.unlink(missing_ok=True)


def load_config(path: Path = CONFIG_PATH, overlays: Sequence[Path] | None = None) -> ServerConfig:
    """Load the base config and apply overlays over it.

    `overlays=None` uses the ones remembered by the last `mlx start`, but only for
    the default config path; an explicit list (even empty) is used as given.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Config not found at {path}. "
            "Run: mkdir -p ~/.config/mlx && cp config/models.example.yaml ~/.config/mlx/models.yaml"
        )
    if overlays is None:
        overlays = saved_overlays() if path == CONFIG_PATH else []
    raw = merge_overlays(yaml.safe_load(path.read_text()) or {}, overlays)
    try:
        return ServerConfig(
            **raw["server"],
            sliders=raw["sliders"],
            toggles=raw["toggles"],
            models=[ModelConfig(**m) for m in raw["models"]],
        )
    except ValueError as exc:
        if not overlays:
            raise
        listed = ", ".join(str(p) for p in overlays)
        raise OverlayError(f"Invalid config (base {path} + overlays {listed}): {exc}") from exc
