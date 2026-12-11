"""The /v1/videos endpoints: the OpenAI Videos shape, with extension fields
named like vLLM-Omni's where it has them (docs/api/openapi.yaml is normative).

Jobs are created and read here; running them is the scheduler's business, so
reading never starts a model.
"""
from __future__ import annotations

import asyncio
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args
from urllib.parse import urlparse

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

from ..config import ModelConfig, ServerConfig
from .config import ControlType
from .downloads import Hub, PreflightError, preflight
from .media import AudioInfo, MediaError, VideoInfo, probe, probe_audio
from .request import InvalidRequest, build_job_fields
from .scheduler import Scheduler
from .schema import JobInputs, JobRequest
from .store import Job

# Upload field → (job input, accepted media kinds).
_UPLOADS = {
    "input_reference": (None, ("image", "video")),  # first_frame or source_video
    "last_frame": ("last_frame", ("image",)),
    "input_references": ("reference_images", ("image",)),
    "control_reference": ("control_video", ("video",)),
    "mask_reference": ("mask", ("image", "video")),
    "input_audio": ("audio", ("audio",)),
}
_IMAGE_FORMATS = {"png_pipe": ".png", "jpeg_pipe": ".jpg", "webp_pipe": ".webp"}
_VIDEO_FORMATS = {"mov,mp4,m4a,3gp,3g2,mj2": ".mp4", "matroska,webm": ".webm"}
_AUDIO_FORMATS = {
    "wav": ".wav", "mp3": ".mp3", "flac": ".flac", "ogg": ".ogg", "aac": ".aac",
    "mov,mp4,m4a,3gp,3g2,mj2": ".mp4", "matroska,webm": ".webm",
}
_MAX_PIXELS = 8192 * 8192
_MAX_INPUT_SECONDS = 600
_MAX_FILES = 16
_DELETE_WAIT_SECONDS = 30.0
_JOB_ID = re.compile(r"video_[0-9a-f]{32}")
# How capability reports name each input.
_CAPABILITY_NAME = {
    "first_frame": "input_reference:image",
    "source_video": "input_reference:video",
    "last_frame": "last_frame:image",
    "reference_images": "input_references:image",
    "control_video": "control_reference:video",
    "mask": "mask_reference",
    "audio": "input_audio:audio",
}


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.kind = kind


async def api_error_response(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status,
        content={"error": {"message": exc.message, "type": exc.kind}},
    )


# ── representations ────────────────────────────────────────────────────────

def _plain(number: float | None) -> str | None:
    return None if number is None else f"{round(number, 3):g}"


def _error(job: Job) -> dict | None:
    """The job's error with the home directory shown as ~: engine messages quote
    local paths, which would reveal the account name."""
    if job.state.error is None:
        return None
    error = job.state.error.model_dump()
    error["message"] = error["message"].replace(str(Path.home()), "~")
    return error


def job_object(job: Job, ttl_hours: float) -> dict:
    request, state = job.request, job.state
    out = state.output
    width, height = (out.width, out.height) if out else (request.width, request.height)
    completed = state.completed_at
    return {
        "id": job.id,
        "object": "video",
        "model": request.model,
        "status": state.status,
        "progress": state.progress,
        "stage": state.stage,
        "mode": request.mode,
        "prompt": request.prompt,
        "seconds": _plain(out.duration if out else request.seconds),
        "size": f"{width}x{height}" if width and height else None,
        "fps": (out.fps if out else None) or request.fps,
        "num_frames": (out.frames if out else None) or request.num_frames,
        "seed": request.seed,
        "error": _error(job),
        "created_at": int(request.created_at),
        "completed_at": int(completed) if completed else None,
        "expires_at": int(completed + ttl_hours * 3600) if completed else None,
    }


def capability_object(model: ModelConfig) -> dict:
    caps = model.resolve_backend().capabilities(model)
    video = model.video
    return {
        "model": model.name,
        "object": "video.capabilities",
        "backend": model.backend,
        "family": video.family,
        "memory_gb": model.memory_gb,
        "modes": {
            name: {
                "required": sorted(_CAPABILITY_NAME[i] for i in spec.required),
                "optional": sorted(_CAPABILITY_NAME[i] for i in spec.optional),
                "fields": sorted(caps.fields | spec.fields),
                "sized": spec.sized,
                "size_from_source": not (spec.sized and spec.canvas),
            }
            for name, spec in caps.modes.items()
        },
        "control_types": [
            t for t in get_args(ControlType)
            if t in caps.control_types
            and (not caps.control_needs_lora or t in video.control_loras)
        ],
        "size_multiple": caps.size_multiple,
        "max_pixels": caps.max_pixels,
        "default_size": video.defaults.size or caps.default_size,
        "default_seconds": video.defaults.seconds or caps.default_seconds,
        "default_fps": video.defaults.fps or caps.default_fps,
        "fps_range": list(caps.fps_range) if caps.fps_range else None,
        "frames": {"offset": caps.frame_offset, "step": caps.frame_step, "max": caps.max_frames},
        "loras": sorted(video.loras),
        "default_loras": list(video.default_loras),
        "extra_params": {
            k: list(v) if isinstance(v, tuple) else v.__name__
            for k, v in caps.extra_params.items()
        },
        "max_references": caps.max_references,
        "video_mask": caps.video_mask,
    }


# ── request handling ───────────────────────────────────────────────────────

def _check_origin(request: Request) -> None:
    """The router has no authentication, and a web page may POST a form to
    localhost. Browsers announce that with an Origin header."""
    origin = request.headers.get("origin")
    if origin is not None and urlparse(origin).netloc != request.headers.get("host"):
        raise ApiError(403, f"Cross-origin requests are not allowed (origin {origin})", "forbidden")


def _classify_audio(field: str, path: Path) -> tuple[str, str, AudioInfo]:
    try:
        info = probe_audio(path)
    except MediaError as exc:
        # The temp file name means nothing to the caller.
        raise ApiError(400, str(exc).replace(path.name, field)) from None
    suffix = _AUDIO_FORMATS.get(info.format_name)
    if suffix is None:
        raise ApiError(
            400, f"{field}: expected wav, mp3, flac, ogg or aac audio, "
            "or an mp4, m4a, mov, webm or mkv file with an audio track"
        )
    if info.duration > _MAX_INPUT_SECONDS:
        raise ApiError(400, f"{field}: media is too large (longer than {_MAX_INPUT_SECONDS}s)")
    return "audio", suffix, info


def _classify(field: str, path: Path) -> tuple[str, str, VideoInfo | AudioInfo]:
    """(media kind, file suffix, media facts) from the content of an upload."""
    # By field, not by content: an mp4 is a video or a source of sound.
    if "audio" in _UPLOADS[field][1]:
        return _classify_audio(field, path)
    try:
        info: VideoInfo = probe(path)
    except MediaError:
        info = None  # type: ignore[assignment]
    kind = suffix = None
    if info is not None:
        if info.format_name in _IMAGE_FORMATS:
            kind, suffix = "image", _IMAGE_FORMATS[info.format_name]
        elif info.format_name in _VIDEO_FORMATS:
            kind, suffix = "video", _VIDEO_FORMATS[info.format_name]
    if kind is None:
        raise ApiError(
            400, f"{field}: expected a png, jpeg or webp image, or an mp4, mov, webm or mkv video"
        )
    accepted = _UPLOADS[field][1]
    if kind not in accepted:
        raise ApiError(400, f"{field} must be {' or '.join(accepted)}, got a {kind}")
    if info.width * info.height > _MAX_PIXELS or (info.duration or 0) > _MAX_INPUT_SECONDS:
        raise ApiError(400, f"{field}: media is too large (resolution or duration)")
    return kind, suffix, info


def _store_upload(
    field: str, upload: UploadFile, directory: Path, index: int
) -> tuple[str, Path, str, VideoInfo | AudioInfo]:
    """Copy an upload to disk. Returns (job input name, path, media kind,
    media facts)."""
    path = directory / f"{field}_{index}"
    with path.open("wb") as out:
        upload.file.seek(0)
        while chunk := upload.file.read(1 << 20):
            out.write(chunk)
    kind, suffix, info = _classify(field, path)
    named = path.with_name(path.name + suffix)
    path.rename(named)
    name = _UPLOADS[field][0] or ("first_frame" if kind == "image" else "source_video")
    return name, named, kind, info


async def _read_body(
    request: Request, directory: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(scalar fields, input name → path or list of paths, facts per video or
    audio input)."""
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type == "application/json":
        try:
            body = await request.json()
        except ValueError:
            raise ApiError(400, "The body is not valid JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "The body must be a JSON object")
        if files := sorted(set(body) & set(_UPLOADS)):
            raise ApiError(400, f"{', '.join(files)}: send media as multipart/form-data file parts")
        return body, {}, {}
    if content_type != "multipart/form-data":
        raise ApiError(415, "Use multipart/form-data or application/json", "invalid_request_error")

    try:
        form = await request.form(max_files=_MAX_FILES, max_fields=64)
    except HTTPException as exc:
        raise ApiError(400, f"Invalid multipart body: {exc.detail}") from None
    fields: dict[str, Any] = {}
    inputs: dict[str, Any] = {}
    videos: dict[str, Any] = {}
    try:
        for index, (name, value) in enumerate(form.multi_items()):
            if not isinstance(value, UploadFile):
                if name in _UPLOADS:
                    raise ApiError(400, f"{name} must be a file part")
                if name in fields:
                    raise ApiError(400, f"Field {name} is given twice")
                fields[name] = value
                continue
            if name not in _UPLOADS:
                raise ApiError(
                    400, f"Unknown file field {name!r}. Supported: {', '.join(_UPLOADS)}"
                )
            key, path, kind, info = await run_in_threadpool(
                _store_upload, name, value, directory, index
            )
            if kind != "image":
                videos[key] = info
            if name == "input_references":
                inputs.setdefault(key, []).append(path)
            elif key in inputs:
                raise ApiError(400, f"{name} is given twice")
            else:
                inputs[key] = path
    finally:
        await form.close()
    return fields, inputs, videos


def build_router(
    get_cfg: Callable[[], ServerConfig],
    get_scheduler: Callable[[], Scheduler],
    get_hub: Callable[[], Hub],
) -> APIRouter:
    api = APIRouter(prefix="/v1/videos")

    def video_model(name: Any) -> ModelConfig:
        if not isinstance(name, str) or not name:
            raise ApiError(400, "Missing `model` field")
        cfg = get_cfg()
        model = cfg.model_by_name(name)
        videos = [m.name for m in cfg.models if m.is_job]
        if model is None:
            raise ApiError(404, f"Unknown model '{name}'. Video models: {videos}")
        if not model.is_job:
            raise ApiError(400, f"'{name}' is not a video model. Video models: {videos}")
        return model

    def find(video_id: str) -> Job:
        job = get_scheduler().store.get(video_id)
        if job is None:
            raise ApiError(404, f"No video with id '{video_id}'", "not_found")
        return job

    def check_capacity(model: ModelConfig) -> None:
        cfg = get_cfg()
        cap = cfg.max_total_memory_gb
        if cap is not None and model.memory_gb > cap:
            raise ApiError(
                400,
                f"Model '{model.name}' needs {model.memory_gb:.0f} GB, more than "
                f"max_total_memory_gb={cap:.0f}; it could never run",
            )
        waiting = sum(not j.finished for j in get_scheduler().store.list())
        if waiting >= cfg.video_max_queued:
            raise ApiError(429, f"{waiting} video jobs are already waiting", "queue_full")

    @api.post("")
    async def create(request: Request) -> dict:
        _check_origin(request)
        cfg = get_cfg()
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            raise ApiError(411, "Content-Length is required")
        if int(length) > cfg.video_upload_limit_mb * 1024 * 1024:
            raise ApiError(413, f"The request exceeds {cfg.video_upload_limit_mb} MB")

        store = get_scheduler().store
        store.root.mkdir(parents=True, exist_ok=True)
        # Same filesystem as the jobs, so accepted uploads are simply moved.
        with tempfile.TemporaryDirectory(prefix=".tmp-upload-", dir=store.root) as tmp:
            fields, inputs, videos = await _read_body(request, Path(tmp))
            model = video_model(fields.pop("model", None))
            try:
                job_fields = build_job_fields(
                    model, fields, set(inputs),
                    reference_count=len(inputs.get("reference_images", [])),
                    videos=videos,
                )
            except InvalidRequest as exc:
                raise ApiError(400, str(exc)) from None
            check_capacity(model)
            job_fields["memory_wait_timeout_s"] = cfg.video_memory_wait_minutes * 60

            # Check disk space and repo access now rather than an hour from now.
            names = {
                k: [p.name for p in v] if isinstance(v, list) else v.name
                for k, v in inputs.items()
            }
            draft = JobRequest(
                id="video_" + "0" * 32, created_at=time.time(), model=model.name,
                snapshot=model.model_dump(), inputs=JobInputs(**names), **job_fields,
            )
            try:
                needed = model.resolve_backend().downloads(model, draft)
            except (ValueError, OSError) as exc:
                raise ApiError(400, str(exc)) from None
            try:
                await run_in_threadpool(preflight, get_hub(), needed)
            except PreflightError as exc:
                status = {"insufficient_disk": 507, "gated": 403, "unavailable": 503}
                raise ApiError(status.get(exc.code, 400), str(exc), exc.code) from None

            check_capacity(model)  # again: the checks above take a while
            job = store.create(model=model, inputs=inputs, **job_fields)
        return job_object(job, cfg.video_ttl_hours)

    @api.get("")
    def list_videos(limit: str = "20", order: str = "desc", after: str | None = None) -> dict:
        if not limit.isdigit() or not 1 <= int(limit) <= 100:
            raise ApiError(400, "limit must be between 1 and 100")
        if order not in ("asc", "desc"):
            raise ApiError(400, "order must be 'asc' or 'desc'")
        jobs = get_scheduler().store.list()
        if order == "desc":
            jobs.reverse()
        if after is not None:
            ids = [j.id for j in jobs]
            if after not in ids:
                raise ApiError(400, f"after: no video with id '{after}'")
            jobs = jobs[ids.index(after) + 1:]
        page = jobs[: int(limit)]
        ttl = get_cfg().video_ttl_hours
        return {
            "object": "list",
            "data": [job_object(j, ttl) for j in page],
            "first_id": page[0].id if page else None,
            "last_id": page[-1].id if page else None,
            "has_more": len(jobs) > len(page),
        }

    # Declared before /{video_id}, which would otherwise capture it.
    @api.get("/capabilities")
    def capabilities(model: str | None = None) -> dict:
        if model is not None:
            return capability_object(video_model(model))
        return {
            "object": "list",
            "data": [capability_object(m) for m in get_cfg().models if m.is_job],
        }

    @api.get("/{video_id}")
    def retrieve(video_id: str) -> dict:
        return job_object(find(video_id), get_cfg().video_ttl_hours)

    @api.get("/{video_id}/content")
    def content(video_id: str, variant: str = "video") -> FileResponse:
        job = find(video_id)
        files = {"video": ("output.mp4", "video/mp4"), "thumbnail": ("thumbnail.jpg", "image/jpeg")}
        if variant not in files:
            raise ApiError(400, f"variant must be one of {', '.join(files)}")
        if job.state.status != "completed":
            raise ApiError(409, f"Video '{video_id}' is {job.state.status}, not completed")
        name, media_type = files[variant]
        path = get_scheduler().store.job_dir(video_id) / name
        if not path.exists():
            raise ApiError(404, f"Video '{video_id}' has no {variant}", "not_found")
        return FileResponse(
            path, media_type=media_type, filename=f"{video_id}{path.suffix}",
        )

    @api.delete("/{video_id}")
    async def delete(video_id: str, request: Request) -> dict:
        """Cancel the job if needed, then remove it and its files."""
        _check_origin(request)
        find(video_id)
        scheduler = get_scheduler()
        await run_in_threadpool(scheduler.cancel, video_id)
        deadline = time.monotonic() + _DELETE_WAIT_SECONDS
        while scheduler.store.is_running(video_id) and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        try:
            await run_in_threadpool(scheduler.store.delete, video_id)
        except FileNotFoundError:
            pass  # deleted concurrently
        except RuntimeError:
            raise ApiError(409, "The job is still stopping; try again shortly", "conflict") from None
        return {"id": video_id, "object": "video.deleted", "deleted": True}

    return api
