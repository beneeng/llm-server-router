"""Base classes of the backend registry (see backends.py).

Kept apart from the registry so that engine modules can subclass them without an
import cycle. `manager` is imported lazily inside methods for the same reason
(config → backends → manager → config).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Set

    from .config import ModelConfig
    from .video.capabilities import Capabilities
    from .video.downloads import Download
    from .video.media import VideoInfo
    from .video.schema import JobRequest


class Backend:
    """Base serving engine. Subclasses set the class attrs and override hooks."""

    name: str = ""
    # "server" → a persistent HTTP process per model behind the proxy.
    # "job" → no server; each request runs one engine process (see JobBackend).
    kind: str = "server"
    # "main" → the tool venv (installed by `uv tool install`). Otherwise the name
    # of an isolated venv under ~/.local/share/mlx/venvs/<env>/, created on demand
    # or via `mlx install <env>`. The same string is the `mlx install` target.
    env: str = "main"
    # pip packages installed into the isolated env. Empty when env == "main".
    packages: tuple[str, ...] = ()
    # Extra environment for the pip install of `packages` (e.g. a build-time flag).
    build_env: dict[str, str] = {}
    # Wrapper script filename, resolved relative to this package directory.
    wrapper: str = ""
    # Output modalities this engine produces.
    modalities: frozenset[str] = frozenset()
    # True if the engine accepts image_url content blocks as input.
    accepts_image_input: bool = False
    # True if the engine takes slider LoRAs per request (ModelConfig.sliders).
    supports_sliders: bool = False
    # The `audio.family` values (audio_families.FAMILIES) this engine serves,
    # and whether a model must name one.
    audio_families: frozenset[str] = frozenset()
    needs_audio_family: bool = False
    # Path of the backend's own per-request metrics endpoint (polled by
    # metrics_poller), or None when it has none.
    metrics_path: str | None = None

    def metrics_envelope(self, raw: dict) -> dict:
        """Translate one raw metrics record into the store's envelope keys."""
        return raw

    def is_provisioned(self) -> bool:
        """True when the env is ready to run this backend."""
        from . import manager

        return (manager.VENV_DIR / self.env / "bin" / "python3").exists()

    def provision(self, log_fh: IO[str] | None = None) -> None:
        """Create or update this backend's isolated env."""
        from . import manager

        manager.provision_env(self.env, self.packages, log_fh=log_fh)

    def python(self) -> str:
        """The interpreter that runs this backend's wrapper."""
        from .manager import _backend_python, _bin

        if self.env == "main":
            return _bin("python3")
        return _backend_python(self.env)

    def extra_flags(self, model: "ModelConfig") -> list[str]:
        """Per-model CLI flags appended after --host (before model.extra_args)."""
        return []

    def env_vars(self, model: "ModelConfig") -> dict[str, str]:
        """Per-model env vars merged into the subprocess environment."""
        return {}

    def build_args(self, model: "ModelConfig", port: int) -> list[str]:
        wrapper = str(Path(__file__).parent / self.wrapper)
        return [
            self.python(), wrapper,
            "--model", model.source,
            "--port", str(port),
            "--host", "127.0.0.1",
            *self.extra_flags(model),
            *model.extra_args,
        ]

    def transform_request(self, body: dict, model: "ModelConfig") -> None:
        """Rewrite the request body in place for backend-specific quirks.

        Default: no-op. Generic default-injection and alias rewriting happen in
        the router before this is called.
        """
        return None

    def primary_modality(self) -> str:
        """A stable single label for display (e.g. the `mlx models` table)."""
        return sorted(self.modalities)[0] if self.modalities else "text"


class PinnedBackend(Backend):
    """An engine whose env counts as ready only once a stamp matching the current
    pins has been written, so a half-finished install or an outdated pin is
    never used."""

    STAMP = ".mlx-pins"

    def pins(self) -> tuple[str, ...]:
        """Everything that defines the env's content. A change reinstalls it."""
        return (*self.packages, *(f"{k}={v}" for k, v in sorted(self.build_env.items())))

    def _stamp_path(self) -> Path:
        from . import manager

        return manager.VENV_DIR / self.env / self.STAMP

    def _pin_hash(self) -> str:
        return hashlib.sha256("\n".join(self.pins()).encode()).hexdigest()

    def installed(self) -> bool:
        """Is the env's content there at all? Override for non-Python engines."""
        return super().is_provisioned()

    def is_provisioned(self) -> bool:
        if not self.installed():
            return False
        try:
            return self._stamp_path().read_text() == self._pin_hash()
        except OSError:
            return False

    def install(self, log_fh: IO[str] | None = None) -> None:
        """Fill the env. Override for engines that need more than pip."""
        super().provision(log_fh)

    def provision(self, log_fh: IO[str] | None = None) -> None:
        self._stamp_path().unlink(missing_ok=True)
        self.install(log_fh)
        self._stamp_path().write_text(self._pin_hash())


class JobBackend(PinnedBackend):
    """An engine that runs one process per request instead of serving HTTP.

    Used for video: a generation takes minutes to hours, so it is a job with its
    own lifetime (see mlx_server/video/), not a proxied request.
    """

    kind = "job"
    modalities = frozenset({"video"})
    # Model families this engine serves; a model names one in `video.family`.
    families: frozenset[str] = frozenset()
    # Further envs some jobs of this engine need, for a helper whose pins clash
    # with the engine's. They serve no model, so they are not in BACKENDS.
    companions: tuple["JobBackend", ...] = ()

    # ── engine hooks (every engine implements capabilities and command) ────

    def capabilities(self, model: "ModelConfig") -> "Capabilities":
        """Modes, inputs and limits of this model."""
        raise NotImplementedError

    def validate(self, model: "ModelConfig") -> None:
        """Reject a `video:` block this engine cannot honour, at config load.
        Raises ValueError. Engines extend it with their own rules."""
        from .video import loras
        from .video.request import check_extra_params

        caps = self.capabilities(model)
        video = model.video
        for lora in video.loras.values():
            for ref in lora.files():
                loras.parse_ref(ref)
        supported = caps.fields.union(*(mode.fields for mode in caps.modes.values()))
        for name in ("negative_prompt", "guidance_scale", "num_inference_steps", "strength"):
            if getattr(video.defaults, name) is not None and name not in supported:
                raise ValueError(f"default {name!r} is not supported by this model")
        check_extra_params(caps, video.defaults.extra_params)
        if (video.default_loras or video.control_loras) and "loras" not in supported:
            raise ValueError("this model does not support LoRAs")

    def check_job(
        self,
        model: "ModelConfig",
        job: "Mapping[str, Any]",
        inputs: "Set[str]",
        videos: "Mapping[str, VideoInfo]",
    ) -> None:
        """Rules that span several request fields or concern the source media,
        checked at submit. `job` holds the validated fields. Raise ValueError to
        refuse."""

    def companions_for(self, request: "JobRequest") -> "tuple[JobBackend, ...]":
        """The companion envs this job needs."""
        return ()

    def downloads(self, model: "ModelConfig", request: "JobRequest") -> "list[Download]":
        """Everything that must be on disk before this job can run."""
        return []

    def working_dir(self, job_dir: Path) -> Path:
        """The directory the engine process runs in."""
        return job_dir

    def command(
        self,
        model: "ModelConfig",
        request: "JobRequest",
        job_dir: Path,
        output: Path,
        repos: "Mapping[str, Path]",
    ) -> list[str]:
        """The engine argv. `repos` maps each downloaded repo to its snapshot
        directory; `output` is the mp4 the engine must write."""
        raise NotImplementedError

    def parse_progress(self, line: str) -> float | None:
        """Overall percentage reported by one line of engine output, if any."""
        return None

    def progress_parser(self, request: "JobRequest") -> "Callable[[str], float | None]":
        """The line parser for one run. Override if progress needs state, e.g.
        several stages that each count from zero."""
        return self.parse_progress

    def build_args(self, model: "ModelConfig", port: int) -> list[str]:
        raise RuntimeError(
            f"'{model.name}' is a video model without a server process; "
            "submit jobs to POST /v1/videos."
        )
