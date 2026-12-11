"""Reading and writing audio for the audio server, through ffmpeg.

Samples are float32 arrays of shape [channels, samples].
Runs in the isolated backend env: stdlib and numpy.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Containers accepted as input. An allow-list, because ffmpeg also "reads"
# playlists that point at other files.
_FORMATS = {"wav", "mp3", "flac", "ogg", "aac", "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"}
_TIMEOUT = 600

# response_format -> (ffmpeg arguments, media type)
OUTPUT_FORMATS = {
    "wav": (["-c:a", "pcm_s16le", "-f", "wav"], "audio/wav"),
    "flac": (["-c:a", "flac", "-f", "flac"], "audio/flac"),
    "mp3": (["-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3"], "audio/mpeg"),
    "opus": (["-c:a", "libopus", "-f", "ogg"], "audio/ogg"),
    "pcm": (["-c:a", "pcm_s16le", "-f", "s16le"], "audio/pcm"),  # headerless, mono
}


class InputError(ValueError):
    """The caller's fault: answered with a 400."""


@dataclass(frozen=True)
class AudioInfo:
    seconds: float
    sample_rate: int


def _run(tool: str, args: list[str], data: bytes | None = None) -> subprocess.CompletedProcess:
    path = shutil.which(tool)
    if not path:
        raise RuntimeError(f"{tool} not found on PATH (brew install ffmpeg)")
    return subprocess.run([path, *args], input=data, capture_output=True, timeout=_TIMEOUT)


def probe(path: Path, field: str, max_seconds: float | None = None) -> AudioInfo:
    """Check that `path` is audio we accept; `field` names it in error messages."""
    result = _run("ffprobe", [
        "-v", "error", "-protocol_whitelist", "file",
        "-show_entries", "stream=codec_type,sample_rate,duration:format=duration,format_name",
        "-of", "json", f"file:{path}",
    ])
    try:
        data = json.loads(result.stdout)
        container = data["format"]
        stream = next(s for s in data["streams"] if s.get("codec_type") == "audio")
        rate = int(stream["sample_rate"])
    except (ValueError, KeyError, StopIteration):
        raise InputError(f"{field} is not a readable audio file") from None
    if result.returncode != 0 or container.get("format_name") not in _FORMATS:
        raise InputError(f"{field}: expected wav, mp3, flac, ogg, aac, m4a or webm audio")
    # Matroska/WebM only report the duration of the container.
    for value in (stream.get("duration"), container.get("duration")):
        if value not in (None, "N/A") and float(value) > 0:
            seconds = float(value)
            break
    else:
        raise InputError(f"{field} does not say how long its audio is; convert it to wav")
    if max_seconds is not None and seconds > max_seconds:
        raise InputError(f"{field} is {seconds:.0f}s long, the limit of this model is {max_seconds:g}s")
    return AudioInfo(seconds, rate)


def decode(path: Path, rate: int, channels: int) -> np.ndarray:
    result = _run("ffmpeg", [
        "-loglevel", "error", "-protocol_whitelist", "file", "-i", f"file:{path}",
        "-vn", "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "pipe:1",
    ])
    if result.returncode != 0:
        raise InputError(f"decoding the audio failed: {result.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(result.stdout, dtype=np.float32).reshape(-1, channels).T


def _raw(samples: np.ndarray) -> bytes:
    return np.ascontiguousarray(samples.T, dtype=np.float32).tobytes()


def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples
    channels = str(samples.shape[0])
    result = _run("ffmpeg", [
        "-loglevel", "error", "-f", "f32le", "-ar", str(source_rate), "-ac", channels, "-i", "pipe:0",
        "-ar", str(target_rate), "-f", "f32le", "pipe:1",
    ], _raw(samples))
    if result.returncode != 0:
        raise RuntimeError(f"resampling failed: {result.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(result.stdout, dtype=np.float32).reshape(-1, samples.shape[0]).T


def encode(samples: np.ndarray, rate: int, response_format: str) -> bytes:
    """An audio file; samples outside [-1, 1] are clipped."""
    args, _ = OUTPUT_FORMATS[response_format]
    # A WAV written to a pipe has no sizes in its header, so write a real file.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "out"
        result = _run("ffmpeg", [
            "-loglevel", "error", "-f", "f32le", "-ar", str(rate), "-ac", str(samples.shape[0]),
            "-i", "pipe:0", *args, f"file:{target}",
        ], _raw(np.clip(samples, -1.0, 1.0)))
        if result.returncode != 0:
            raise RuntimeError(f"encoding failed: {result.stderr.decode(errors='replace')[-300:]}")
        return target.read_bytes()
