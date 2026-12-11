"""Mel-Band-RoFormer vocal separation, shared by the audio server
(`_audio_app.py`) and the LTX voice step (`video/engines/ltx_vocals_main.py`).

Both run in isolated envs: numpy at import time, the model only inside functions.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

RATE = 44100  # of the separator
CHUNK = 8 * RATE  # the length it was trained on


def overlap_add(
    mix: np.ndarray,
    separate: Callable[[np.ndarray], np.ndarray],
    chunk: int = CHUNK,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Run `separate` over half-overlapping chunks of [channels, samples] and
    cross-fade the results. Periodic Hann windows at 50 % overlap add up to
    exactly one. `progress(done, total)` is called after every chunk; raising in
    it stops the work."""
    hop = chunk // 2
    length = mix.shape[1]
    count = math.ceil(length / hop) + 1
    padded = np.zeros((mix.shape[0], (count + 1) * hop), dtype=np.float32)
    # Half a chunk of silence in front, so the first samples are covered twice too.
    padded[:, hop:hop + length] = mix
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(chunk) / chunk)).astype(np.float32)
    out = np.zeros_like(padded)
    for index in range(count):
        at = index * hop
        out[:, at:at + chunk] += separate(padded[:, at:at + chunk]) * window
        if progress is not None:
            progress(index + 1, count)
    return out[:, hop:hop + length]


def load_separator(directory: Path) -> Callable[[np.ndarray], np.ndarray]:
    """`separate(chunk)`: the vocals of a [2, CHUNK] piece at RATE."""
    import mlx.core as mx
    from mlx_audio.sts.models.mel_roformer import MelRoFormer, MelRoFormerConfig

    model = MelRoFormer(MelRoFormerConfig.kim_vocal_2())
    weights = dict(mx.load(str(directory / "model.safetensors")))
    # Not from_pretrained: it ignores missing weights and would return noise.
    model.load_weights(list(model.sanitize(weights).items()), strict=True)
    model.eval()

    def separate(chunk: np.ndarray) -> np.ndarray:
        vocals = model(mx.array(chunk[None]))
        mx.eval(vocals)
        return np.array(vocals[0].astype(mx.float32))

    return separate
