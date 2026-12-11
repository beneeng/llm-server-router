"""LTX audio-to-video driven by the vocals of a song.

Runs inside the `vocals` env, so it imports nothing from mlx_server and imports
the model only inside functions. In order:

1. cut the requested slice, plus context, out of the audio;
2. isolate the vocals with Mel-Band-RoFormer and write them as wav;
3. run the LTX engine command given after `--`, which reads that wav;
4. put the original slice back onto the engine's video.
"""
from __future__ import annotations

import argparse
import gc
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

RATE = 44100  # of the separator
CHUNK = 8 * RATE  # the length it was trained on
CONTEXT_SECONDS = 4.0  # decoded around the slice so its edges separate well
MARGIN_SECONDS = 0.1  # the engine refuses audio shorter than the clip


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LTX audio-to-video with separated vocals")
    p.add_argument("--model", type=Path, required=True, help="Mel-Band-RoFormer directory")
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--seconds", type=float, required=True, help="length of the clip")
    p.add_argument("--vocals", type=Path, required=True, help="wav the engine will read")
    p.add_argument("--rendered", type=Path, required=True, help="video the engine writes")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("engine", nargs="+", help="the engine command, after --")
    return p


def _ffmpeg(*args: str, data: bytes | None = None) -> bytes:
    tool = shutil.which("ffmpeg")
    if not tool:
        sys.exit("ffmpeg not found on PATH")
    result = subprocess.run(
        [tool, "-loglevel", "error", "-y", *args], input=data, capture_output=True, timeout=600,
    )
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed: {result.stderr.decode(errors='replace')[-500:]}")
    return result.stdout


def decode(source: Path, start: float, seconds: float) -> np.ndarray:
    """[2, samples] at the separator's rate; shorter if the source ends."""
    raw = _ffmpeg(
        "-protocol_whitelist", "file", "-ss", str(start), "-t", str(seconds),
        "-i", f"file:{source}", "-vn", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "pipe:1",
    )
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T


def overlap_add(
    mix: np.ndarray, separate: Callable[[np.ndarray], np.ndarray], chunk: int = CHUNK
) -> np.ndarray:
    """Run `separate` over half-overlapping chunks and cross-fade the results.
    Periodic Hann windows at 50 % overlap add up to exactly one."""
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
        print(f"[vocals] chunk {index + 1} of {count}", flush=True)
    return out[:, hop:hop + length]


def load_separator(directory: Path) -> Callable[[np.ndarray], np.ndarray]:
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


def isolate_vocals(model: Path, source: Path, start: float, seconds: float, target: Path) -> None:
    """Write the vocals of the slice, with a little silence or audio to spare."""
    lead = min(start, CONTEXT_SECONDS)
    mix = decode(source, start - lead, lead + seconds + CONTEXT_SECONDS)
    skip = round(lead * RATE)
    if mix.shape[1] <= skip:
        sys.exit("the audio ends before the requested slice")
    print(f"[vocals] separating {mix.shape[1] / RATE:.1f}s of audio", flush=True)
    vocals = overlap_add(mix, load_separator(model))
    wanted = round((seconds + MARGIN_SECONDS) * RATE)
    piece = vocals[:, skip:skip + wanted]
    piece = np.pad(piece, ((0, 0), (0, wanted - piece.shape[1])))
    _ffmpeg(
        "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
        "-c:a", "pcm_s16le", f"file:{target}",
        data=np.clip(piece, -1.0, 1.0).T.astype(np.float32).tobytes(),
    )


def restore_mix(rendered: Path, source: Path, start: float, seconds: float, output: Path) -> None:
    """The engine's video with the original slice as its soundtrack."""
    # No -shortest: it can drop the last frames.
    _ffmpeg(
        "-protocol_whitelist", "file", "-i", f"file:{rendered}",
        "-protocol_whitelist", "file", "-ss", str(start), "-t", str(seconds),
        "-i", f"file:{source}",
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", f"file:{output}",
    )


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    isolate_vocals(args.model, args.audio, args.start, args.seconds, args.vocals)

    # The separator's memory must be free before the video model loads.
    gc.collect()
    import mlx.core as mx

    mx.clear_cache()
    print("[vocals] done, starting the video engine", flush=True)
    code = subprocess.run(args.engine).returncode
    if code != 0:
        return code
    restore_mix(args.rendered, args.audio, args.start, args.seconds, args.output)
    args.rendered.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
