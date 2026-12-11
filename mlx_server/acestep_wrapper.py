"""ACE-Step 1.5 XL: music from a description, covers and (base model) adding
instruments to a recording. Served by `_audio_app.py` as POST /v1/audio/music.

The diffusion and the VAE run on MLX, the text encoder on PyTorch/MPS. The
library falls back to PyTorch with only a log line when MLX fails; here that is
an error instead.

Not offered because the library ignores them on this path or without its 5 Hz
language model (which is not loaded): `cover_noise_strength`, `use_adg`,
`thinking`.

Runs in the isolated `acestep` env. Weights live in `--checkpoints` (a writable
directory in the library's own layout, not the Hugging Face cache) and are
downloaded on first start; ~30 GB for one model, so download beforehand.
"""
from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from _audio_app import Loaded, Music, create_app
from _wrapper_base import base_parser, serve

STATE = Path.home() / ".local/share/mlx/acestep"
# The shared parts (VAE, text encoder) and the two models, pinned.
SHARED = ("ACE-Step/Ace-Step1.5", "19671f406d603126926c1b7e2adc169acbcade22")
REVISIONS = {
    "acestep-v15-xl-sft": "d06de46b4622f781cf07f4a013a67d591ca52819",
    "acestep-v15-xl-base": "220c1166efbdd9583eafcb12eb160594bbfcb241",
}
_TASKS = {"generate": "text2music", "cover": "cover", "complete": "complete"}


def ensure_weights(source: str, checkpoints: Path) -> str:
    """Download what is missing; returns the model's directory name."""
    from huggingface_hub import snapshot_download

    name = source.rsplit("/", 1)[-1]
    if name not in REVISIONS:
        raise SystemExit(f"unknown ACE-Step model {source!r}; known: {sorted(REVISIONS)}")
    for repo, revision, target in (
        (SHARED[0], SHARED[1], checkpoints),
        (source, REVISIONS[name], checkpoints / name),
    ):
        # A marker, because the library takes an existing folder for a complete one.
        marker = target / f".complete-{revision}"
        if not marker.exists():
            snapshot_download(repo, revision=revision, local_dir=target)
            marker.touch()
    return name


class AceStep:
    def __init__(self, source: str, checkpoints: Path):
        name = ensure_weights(source, checkpoints)
        os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(checkpoints)
        os.environ["ACESTEP_PROJECT_ROOT"] = str(STATE)
        from acestep.handler import AceStepHandler

        self.dit = AceStepHandler()
        status, ok = self.dit.initialize_service(
            project_root=str(STATE), config_path=name, device="mps", use_mlx_dit=True,
            prefer_source="huggingface")
        if not ok or not self.dit.use_mlx_dit or not self.dit.use_mlx_vae:
            raise RuntimeError(f"ACE-Step did not start on MLX: {status}")

        def no_fallback(*_, **__):
            raise RuntimeError("MLX diffusion failed (see the model log); not falling back to PyTorch")

        self.dit.model.generate_audio = no_fallback

    def music(self, request: Music, source: Path | None, progress: Callable[[int, int], None]):
        from acestep.constants import TASK_INSTRUCTIONS
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        options: dict = {}
        if request.task == "cover":
            options = {
                "instruction": TASK_INSTRUCTIONS["cover"],
                "audio_cover_strength": request.params["audio_cover_strength"],
            }
        elif request.task == "complete":
            options = {"instruction": self.dit.generate_instruction(
                "complete", complete_track_classes=list(request.tracks) or None)}
        if source is not None:
            options["src_audio"] = str(source)
        if request.duration:
            options["duration"] = float(request.duration)
        params = GenerationParams(
            task_type=_TASKS[request.task],
            caption=request.prompt,
            # The library has an `instrumental` flag, but only the lyrics decide.
            lyrics=request.lyrics or "[Instrumental]",
            vocal_language=request.language or "unknown",
            inference_steps=request.params["steps"],
            guidance_scale=request.params["guidance"],
            shift=request.params["shift"],
            seed=request.seed,
            thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
            **options,
        )
        # The defaults would make a batch of two with a random seed.
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[request.seed])

        def report(value, desc=None, **_):
            progress(max(1, int(value * 100)), 100)

        progress(1, 100)
        result = generate_music(self.dit, None, params, config, save_dir=None, progress=report)
        progress(99, 100)  # raises if the client is gone (the library swallows that in `report`)
        if not result.success:
            raise RuntimeError(result.error or result.status_message)
        audio = result.audios[0]
        samples = np.asarray(audio["tensor"].float().cpu().numpy(), dtype=np.float32)
        return samples, int(audio["sample_rate"]), {}


def main():
    parser = base_parser("ACE-Step music server")
    parser.add_argument("--family", choices=["ace-step", "ace-step-base"], required=True)
    parser.add_argument("--checkpoints", type=Path, default=STATE / "checkpoints")
    args = parser.parse_args()
    # The library logs every prompt and full lyrics at INFO.
    os.environ.setdefault("LOGURU_LEVEL", "WARNING")
    os.environ.setdefault("ACESTEP_GENERATION_TIMEOUT", "7200")

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    print(f"Loading ACE-Step: {args.model}", flush=True)
    engine = executor.submit(AceStep, args.model, args.checkpoints.expanduser()).result()
    loaded = Loaded(args.model, "music", args.family, engine)
    print(f"Model loaded. Starting server on {args.host}:{args.port}", flush=True)
    serve(create_app(loaded, executor), args.host, args.port)


if __name__ == "__main__":
    main()
