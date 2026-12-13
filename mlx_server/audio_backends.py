"""The audio engines that need their own env: music, voice conversion, editing.

Each is a server backend like mlx-audio, running a wrapper that serves one model
with `_audio_app.py`. Their envs are pinned (and reinstalled when a pin changes);
engines that are no Python package get a checkout of a pinned commit in `src/`.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import IO, TYPE_CHECKING

from .backend_base import PinnedBackend

if TYPE_CHECKING:
    from .config import ModelConfig

_SERVER_PACKAGES = ("fastapi", "uvicorn[standard]", "pydantic", "python-multipart")


class AudioEngine(PinnedBackend):
    modalities = frozenset({"audio"})
    needs_audio_family = True
    # (git URL, commit) of an engine that is not installable with pip.
    checkout: tuple[str, str] | None = None

    def pins(self) -> tuple[str, ...]:
        return (*super().pins(), *(self.checkout or ()))

    def source_dir(self) -> Path:
        from . import manager

        return manager.VENV_DIR / self.env / "src"

    def install(self, log_fh: IO[str] | None = None) -> None:
        super().install(log_fh)
        if self.checkout is None:
            return
        url, commit = self.checkout
        target = self.source_dir()
        redirect = {"stdout": log_fh, "stderr": subprocess.STDOUT} if log_fh else {}

        def git(*args: str) -> None:
            subprocess.run(["git", "-C", str(target), *args], check=True, **redirect)

        target.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", url, commit)
        git("checkout", "-q", "--force", commit)

    def extra_flags(self, model: "ModelConfig") -> list[str]:
        flags = ["--family", model.audio.family]
        if self.checkout is not None:
            flags += ["--source", str(self.source_dir())]
        return flags


class MlxAudioHiggs(AudioEngine):
    """Higgs TTS 3 (Boson license). Needs mlx-audio 0.6, whose other models are not
    checked against `audio_families.py`, so it does not share the `audio` env; its
    codec loader reads the checkpoint with torch."""

    name = "mlx-audio-higgs"
    env = "audio-higgs"
    wrapper = "mlx_audio_wrapper.py"
    audio_families = frozenset({"higgs-tts-3"})
    packages = (
        "mlx-audio==0.6.10", "mlx==0.32.5", "torch==2.15.0", "sentencepiece==0.2.3",
        "numpy==2.5.5", "transformers==5.27.1",
        *_SERVER_PACKAGES,
    )


class SeedVc(AudioEngine):
    """Singing voice conversion (Seed-VC, GPL-3.0)."""

    name = "seed-vc"
    env = "seedvc"
    wrapper = "seedvc_wrapper.py"
    audio_families = frozenset({"seed-vc"})
    checkout = ("https://github.com/Plachtaa/seed-vc.git", "51383efd921027683c89e5348211d93ff12ac2a8")
    packages = (
        "torch==2.6.0", "torchaudio==2.6.0", "numpy==1.26.4", "scipy==1.13.1",
        "librosa==0.10.2.post1", "soundfile==0.13.1",
        # BigVGAN's loader needs the 0.x hub API.
        "transformers==4.46.3", "huggingface_hub==0.36.0",
        "munch==4.0.0", "einops==0.8.0", "pyyaml==6.0.2", "tqdm", "matplotlib",
        *_SERVER_PACKAGES,
    )


class AceStep(AudioEngine):
    """Music generation and covers (ACE-Step 1.5 XL, MIT)."""

    name = "ace-step"
    env = "acestep"
    wrapper = "acestep_wrapper.py"
    audio_families = frozenset({"ace-step", "ace-step-base"})
    packages = (
        "ace-step @ git+https://github.com/ace-step/ACE-Step-1.5.git@ca1e85fe9430179831e6bc6be790c332190a3866",
        # The versions of upstream's lock file. A newer mlx may break the
        # diffusion thread, which the library hides behind a PyTorch fallback.
        "torch==2.10.0", "torchaudio==2.10.0", "torchvision==0.25.0", "torchcodec==0.10.0",
        "mlx==0.30.6", "mlx-lm==0.29.1", "transformers==4.57.6", "diffusers==0.37.1",
        "vector-quantize-pytorch==1.27.20", "numpy==2.3.5", "huggingface-hub==0.36.0",
        "accelerate==1.12.0",
        *_SERVER_PACKAGES,
    )


class Yue2(AudioEngine):
    """Songs, melody-faithful covers and melody transcription (YuE2, CC BY-NC 4.0)."""

    name = "yue2"
    env = "yue2"
    wrapper = "yue2_wrapper.py"
    audio_families = frozenset({"yue2"})
    packages = (
        "mlx-yue[transcription] @ git+https://github.com/vanch007/mlx-Yue@c5b5a8190f78c74aa671a4caa19dae8b8e04b3d8",
        *_SERVER_PACKAGES,
    )


class Auk(AudioEngine):
    """Instruction editing of a voice recording (AuK, MIT)."""

    name = "auk"
    env = "auk"
    wrapper = "auk_wrapper.py"
    audio_families = frozenset({"auk"})
    packages = (
        "auk[mlx] @ git+https://github.com/Tencent-Hunyuan/AuK@f731542412606dd9bd4c5d0973b48a9be012d990",
        "mlx==0.32.2", "transformers==4.57.6",
        *_SERVER_PACKAGES,
    )
