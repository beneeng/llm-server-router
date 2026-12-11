"""AuK (Tencent Hunyuan): instruction-based editing of a voice recording, served
by `_audio_app.py` as POST /v1/audio/edits.

AuK renders the whole clip again from an instruction ("Change X to Y in the vocal
recording", "Adjust the speech speed to 0.5x", ...), so the voice is the input's
but the result is not the input with a patch: expect small differences
everywhere. Upstream's own demo fails at replacing lyric words; speech works
better. Languages other than English and Mandarin are not claimed.

The engine is the MLX port inside the AuK repository (`auk_mlx`). Its converter
needs torch, so the env holds torch too; conversion happens once, on first start.

Runs in the isolated `auk` env.
"""
from __future__ import annotations

import concurrent.futures
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from _audio_app import Edit, Loaded, create_app
from _wrapper_base import base_parser, serve

STATE = Path.home() / ".local/share/mlx/auk"
AUK = ("tencent/AuK", "790742b71a4430120daf2b2099192abae449eb9f")
QWEN = ("Qwen/Qwen2.5-Omni-3B", "f75b40e3da2003cdd6e1829b1f420ca70797c34e")
RATE = 24000
HOP = 480  # samples per latent frame


def frames_for(seconds: float) -> int:
    return max(1, math.ceil(seconds * RATE / HOP))


def gen_seconds(seconds: float) -> float:
    """What to ask the engine for so that it makes exactly `frames_for(seconds)`
    frames: it rounds up, and a float product like 0.1 * 50 lands on the wrong side."""
    return (frames_for(seconds) - 0.5) * HOP / RATE


def ensure_weights(state: Path = STATE) -> tuple[Path, Path, Path]:
    """Download and convert what is missing. Returns (MLX dir, config, Qwen dir)."""
    from huggingface_hub import snapshot_download

    auk = Path(snapshot_download(AUK[0], revision=AUK[1], allow_patterns=[
        "auk_base.safetensors", "vae.safetensors", "config.yaml"]))
    qwen = Path(snapshot_download(QWEN[0], revision=QWEN[1], allow_patterns=[
        "*.json", "*.txt", "model-*.safetensors"]))
    mlx_dir = state / "mlx"
    marker = mlx_dir / f".complete-{AUK[1]}"
    if not marker.exists():
        mlx_dir.mkdir(parents=True, exist_ok=True)
        for kind, source, target in (
            ("vae", auk / "vae.safetensors", mlx_dir / "vae.safetensors"),
            ("dit", auk / "auk_base.safetensors", mlx_dir / "dit_base.safetensors"),
            ("thinker", qwen, mlx_dir / "thinker"),
        ):
            subprocess.run([sys.executable, "-m", "auk_mlx.convert", kind, str(source), str(target)],
                           check=True)
        marker.touch()
    return mlx_dir, auk / "config.yaml", qwen


class Auk:
    def __init__(self, bits: int | None):
        from auk_mlx.infer import AukMLX

        mlx_dir, config, qwen = ensure_weights()
        os.environ["HF_HUB_OFFLINE"] = "1"  # nothing else is fetched
        self.engine = AukMLX(str(mlx_dir), str(config), str(qwen), bits=bits)

    def edit(self, source: Path, request: Edit, seconds: float, progress: Callable[[int, int], None]):
        from auk_mlx.infer import GenerateOptions

        # The engine has no step callback; the check at the start is what we can offer.
        progress(1, 100)
        options = GenerateOptions(
            gen_seconds=gen_seconds(seconds), nfe=request.params["steps"],
            cfg_strength=request.params["guidance"], seed=request.seed)
        samples, rate = self.engine.generate(request.instruction, audio_path=str(source), opts=options)
        progress(99, 100)
        return np.asarray(samples, dtype=np.float32)[None], rate


def main():
    parser = base_parser("AuK editing server")
    parser.add_argument("--family", choices=["auk"], default="auk")
    parser.add_argument("--bits", type=int, choices=[4, 8, 32], default=8,
                        help="8 matches fp32 in upstream's checks at 9 GB instead of 24; 4 degrades; 32 = fp32")
    args = parser.parse_args()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    print("Loading AuK", flush=True)
    engine = executor.submit(Auk, None if args.bits == 32 else args.bits).result()
    loaded = Loaded(args.model, "edit", args.family, engine)
    print(f"Model loaded. Starting server on {args.host}:{args.port}", flush=True)
    serve(create_app(loaded, executor), args.host, args.port)


if __name__ == "__main__":
    main()
