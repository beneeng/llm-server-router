"""LoRAs declared in models.yaml: parsing references and selecting a job's set.

A reference is a local path (starting with /, ~ or .) or `org/repo:file`.
Callers of the API only ever name a LoRA; paths come from the config alone.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .downloads import Download

if TYPE_CHECKING:
    from .config import VideoLora
    from .schema import JobRequest

_HUB = re.compile(r"(?P<repo>[\w.-]+/[\w.-]+):(?P<file>[^:]+\.safetensors)")


@dataclass(frozen=True)
class HubFile:
    repo: str
    filename: str


@dataclass(frozen=True)
class SelectedLora:
    name: str
    scale: float
    spec: "VideoLora"


def parse_ref(ref: str) -> HubFile | Path:
    if ref.startswith(("/", "~", ".")):
        return Path(ref).expanduser()
    match = _HUB.fullmatch(ref)
    if match:
        filename = match["file"]
        if not filename.startswith("/") and ".." not in filename.split("/"):
            return HubFile(match["repo"], filename)
    raise ValueError(
        f"Invalid LoRA reference {ref!r}: use a local path (/, ~, .) "
        "or org/repo:file.safetensors"
    )


def selected(model, request: "JobRequest") -> list[SelectedLora]:
    """The job's LoRAs, including the one that implements its control type."""
    chosen = [(entry.name, entry.scale) for entry in request.loras]
    if request.control_type is not None:
        control = model.video.control_loras.get(request.control_type)
        if control is not None and control not in {name for name, _ in chosen}:
            chosen.append((control, None))
    result = []
    for name, scale in chosen:
        spec = model.video.loras.get(name)
        if spec is None:
            raise ValueError(f"LoRA {name!r} is no longer declared for this model")
        result.append(SelectedLora(name, spec.scale if scale is None else scale, spec))
    return result


def downloads(model, request: "JobRequest", pins: Mapping[str, str]) -> list[Download]:
    """Hub files the job's LoRAs need. Raises if a local file is missing."""
    needed: list[Download] = []
    for lora in selected(model, request):
        for ref in lora.spec.files():
            target = parse_ref(ref)
            if isinstance(target, HubFile):
                download = Download(target.repo, pins.get(target.repo), (target.filename,))
                if download not in needed:
                    needed.append(download)
            elif not target.is_file():
                raise FileNotFoundError(f"LoRA {lora.name!r}: no file at {target}")
    return needed


def local_path(ref: str, repos: Mapping[str, Path]) -> Path:
    target = parse_ref(ref)
    if isinstance(target, HubFile):
        return repos[target.repo] / target.filename
    return target
