"""ffmpeg/ffprobe helpers. Inputs are always read through the `file` protocol
only, so a crafted media file cannot make ffmpeg fetch anything else."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_TIMEOUT = 120


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float | None
    frames: int | None
    duration: float | None
    format_name: str = ""
    has_audio: bool = False

    def frame_count(self) -> int | None:
        """Frames in the video; estimated for containers that do not say."""
        if self.frames:
            return self.frames
        if self.duration is not None and self.fps:
            return round(self.duration * self.fps)
        return None


# A launchd-started router has a minimal PATH without Homebrew.
_HOMEBREW = "/opt/homebrew/bin"


def engine_path(path: str) -> str:
    """The PATH for engine processes, which call ffmpeg themselves."""
    entries = path.split(os.pathsep)
    return path if _HOMEBREW in entries else os.pathsep.join([*entries, _HOMEBREW])


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    homebrew = Path(_HOMEBREW) / name
    if homebrew.exists():
        return str(homebrew)
    raise MediaError(f"{name} not found; install it with `brew install ffmpeg`")


def _rate(value: str) -> float | None:
    try:
        num, den = value.split("/")
        return float(num) / float(den) if float(den) else None
    except ValueError:
        return None


def probe(path: Path) -> VideoInfo:
    """Describe the first video stream (images count: one frame)."""
    result = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-protocol_whitelist", "file",
         "-show_entries",
         "stream=codec_type,width,height,avg_frame_rate,nb_frames:format=duration,format_name",
         "-of", "json", f"file:{path}"],
        capture_output=True, text=True, timeout=_TIMEOUT,
    )
    try:
        data = json.loads(result.stdout)
        stream = next(s for s in data["streams"] if s.get("codec_type") == "video")
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, StopIteration):
        raise MediaError(f"{path.name} is not a readable video or image") from None
    if result.returncode != 0 or width <= 0 or height <= 0:
        raise MediaError(f"{path.name} is not a readable video or image")
    frames = stream.get("nb_frames")
    container = data.get("format", {})
    duration = container.get("duration")
    return VideoInfo(
        width=width,
        height=height,
        fps=_rate(stream.get("avg_frame_rate", "")),
        frames=int(frames) if str(frames).isdigit() else None,
        duration=float(duration) if duration not in (None, "N/A") else None,
        format_name=container.get("format_name", ""),
        has_audio=any(s.get("codec_type") == "audio" for s in data["streams"]),
    )


def thumbnail(video: Path, out: Path) -> bool:
    """Write the first frame as JPEG. Returns False if that did not work."""
    try:
        result = subprocess.run(
            [_tool("ffmpeg"), "-loglevel", "error", "-y", "-protocol_whitelist", "file",
             "-i", f"file:{video}", "-frames:v", "1", "-q:v", "4", f"file:{out}"],
            capture_output=True, timeout=_TIMEOUT,
        )
    except (MediaError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and out.exists()
