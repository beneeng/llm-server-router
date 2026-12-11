"""
FastAPI reverse proxy on port 6300.

Routing logic:
  1. Extract `model` from the JSON body (POST) or `model` query param (GET).
  2. Look up the ModelConfig; inject its `defaults` into the body for any key
     the caller did not supply (caller values always win).
  3. Forward the (possibly enriched) request to the model's mlx_lm.server backend.
  4. Stream the response back verbatim.

/v1/models is handled specially: it aggregates the model list from the YAML
config rather than forwarding, so it works even when backends are offline.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from typing import AsyncGenerator

import httpx
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute

def _has_non_text_content(body: dict) -> bool:
    """Return True if any message in the request contains a non-text content block."""
    for msg in body.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") not in ("text",):
                    return True
    return False


def _error_message(raw: bytes) -> str:
    """The human-readable reason in a backend's error body, whatever its shape."""
    text = raw.decode(errors="replace")
    try:
        body = json.loads(text)
        detail = body.get("error") or body.get("detail") or text
    except (ValueError, AttributeError):
        return text
    if isinstance(detail, dict):
        detail = detail.get("message") or detail
    return detail if isinstance(detail, str) else json.dumps(detail)


def _sse_error(message: str, kind: str, code: int | None = None) -> bytes:
    """One SSE error event for both client kinds: `error.message` (OpenAI chat) and
    `type: "error"` + `message` (the image stream's own error event)."""
    error: dict = {"message": message, "type": kind}
    if code is not None:
        error["code"] = code
    event = json.dumps({"type": "error", "message": message, "error": error})
    return f"data: {event}\n\ndata: [DONE]\n\n".encode()


def _backend_unavailable(model_name: str, port: int) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"error": {
            "message": f"Model '{model_name}' backend is not running (port {port}). Run: mlx start --model {model_name}",
            "type": "service_unavailable",
        }},
    )

from .activity import Tracker
from .apc_gc import start_background_gc
from .audio_families import describe as describe_audio
from .backends import BACKENDS
from .config import ServerConfig, load_config
from .dashboard import build_router as _build_dashboard_router
from . import keepawake
from .manager import STATE_DIR
from .memory import MemoryManager
from .metrics_poller import poll_model, start_background_poller
from .metrics_store import MetricsStore
from .video import service as video_service
from .video.api import ApiError, api_error_response, build_router as _build_video_router
from .video.downloads import Hub
from .video.reservations import job_reservations
from .video.scheduler import Scheduler


class _CurrentStderrHandler(logging.StreamHandler):
    """Writes to whatever sys.stderr is at emit time (like logging.lastResort).

    A handler that keeps the stream it was created with fails at interpreter exit
    when a test runner has replaced and closed it.
    """

    def __init__(self) -> None:
        logging.Handler.__init__(self)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr


def _configure_logging() -> None:
    """Make the router's own log lines (memory decisions above all) reach the log file.

    Nothing configured logging for the `mlx_server` loggers, so every info line of the
    memory manager ("Starting model", "Evicting") was dropped and only warnings showed.
    """
    log = logging.getLogger("mlx_server")
    if not any(getattr(h, "_mlx_router", False) for h in log.handlers):
        handler = _CurrentStderrHandler()
        handler._mlx_router = True  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


_configure_logging()

# Loaded once at startup; re-read the file on SIGHUP if you want hot reload.
_cfg: ServerConfig | None = None
_mem: MemoryManager | None = None
_store: MetricsStore | None = None
_video_scheduler_instance: Scheduler | None = None
_video_hub_instance: Hub | None = None
_tracker = Tracker()


def _config() -> ServerConfig:
    global _cfg
    if _cfg is None:
        _cfg = load_config()
    return _cfg


def _memory_manager() -> MemoryManager:
    global _mem
    if _mem is None:
        _mem = MemoryManager(
            _config(),
            reservations=lambda: job_reservations(video_service.default_store()),
            state_file=STATE_DIR / "last_used.json",
        )
        # Last look at a backend's per-request metrics before it is evicted.
        _mem.before_stop = lambda name: poll_model(_config(), _metrics_store(), name)
    return _mem


def _metrics_store() -> MetricsStore:
    global _store
    if _store is None:
        _store = MetricsStore(STATE_DIR / "metrics.db", _config().metrics_retention_rows)
    return _store


def _video_scheduler() -> Scheduler:
    global _video_scheduler_instance
    if _video_scheduler_instance is None:
        _video_scheduler_instance = video_service.default_scheduler()
    return _video_scheduler_instance


def _video_hub() -> Hub:
    global _video_hub_instance
    if _video_hub_instance is None:
        _video_hub_instance = video_service.default_hub()
    return _video_hub_instance


def _count(model_name: str, error: bool = False) -> None:
    """Tally a proxied request for the dashboard. Never allowed to break the proxy."""
    try:
        if _config().dashboard_enabled:
            store = _metrics_store()
            (store.count_error if error else store.count_request)(model_name)
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    mem = _memory_manager()  # create asyncio.Lock on the running event loop
    start_background_gc()  # hourly sweep of APC shards older than 48h
    if _config().dashboard_enabled:
        start_background_poller(_config(), _metrics_store())  # per-request speeds -> SQLite
    # Runs video jobs. Cancelling it on shutdown leaves a running job alone.
    video_loop = asyncio.create_task(video_service.run_scheduler(
        _video_scheduler(), mem, ttl_seconds=_config().video_ttl_hours * 3600,
    ))
    # Stops an idle model when the kernel reports memory pressure between requests.
    pressure_watch = asyncio.create_task(mem.watch_pressure())
    yield
    pressure_watch.cancel()
    video_loop.cancel()


app = FastAPI(lifespan=lifespan)
# Mounted before the catch-all proxy route below, so /_dashboard/* is never read as a model.
app.include_router(_build_dashboard_router(_config, _metrics_store, _memory_manager))
app.include_router(_build_video_router(_config, _video_scheduler, _video_hub))
app.add_exception_handler(ApiError, api_error_response)


# ── /v1/models ────────────────────────────────────────────────────────────────

@app.get("/v1/models")
async def list_models() -> JSONResponse:
    cfg = _config()
    data = []
    for m in cfg.models:
        entry: dict = {"id": m.name, "object": "model", "owned_by": "mlx-community"}
        # What a client needs to use them; never the file paths.
        if m.sliders:
            entry["sliders"] = [
                {"id": i, **d.model_dump(exclude_none=True, exclude={"path"})}
                for i, d in m.slider_defs()
            ]
        if m.toggles:
            entry["toggles"] = [
                {"id": i, **d.model_dump(exclude_none=True, exclude={"path"})}
                for i, d in m.toggle_defs()
            ]
        if m.audio:
            entry["audio"] = describe_audio(m.audio.family)
        data.append(entry)
    return JSONResponse({"object": "list", "data": data})


# ── /v1/activity ──────────────────────────────────────────────────────────────

@app.get("/v1/activity")
def activity(modality: str | None = None) -> Response:
    """Whether anyone is using the router, so low-priority work can wait for quiet.

    `modality` (comma separated) narrows the question, e.g. `image,video` for an
    agent whose own LLM requests go through this router.
    Not a proxied route: asking does not count as activity.
    """
    known = set().union(*(b.modalities for b in BACKENDS.values()))
    wanted = known if modality is None else set(modality.split(","))
    if not wanted <= known:
        return JSONResponse(status_code=400, content={"error": {
            "message": f"Unknown modality in '{modality}'. Available: {sorted(known)}",
            "type": "invalid_request_error",
        }})
    in_flight, idle = _tracker.snapshot(wanted)
    jobs = _video_scheduler().store.list() if "video" in wanted else []
    unfinished = sum(not j.finished for j in jobs)
    busy = in_flight > 0 or unfinished > 0
    # Video jobs run outside the proxy, so their end also restarts the idle time.
    ended = [j.state.completed_at for j in jobs if j.state.completed_at is not None]
    if ended:
        idle = min(idle, time.time() - max(ended))
    return JSONResponse({
        "busy": busy,
        "requests_in_flight": in_flight,
        "video_jobs": unfinished,
        "idle_seconds": 0 if busy else max(int(idle), 0),
    })


# ── catch-all proxy ───────────────────────────────────────────────────────────

# Set by `proxy` once it knows the model, so the route can end what it began.
_MODALITY = "mlx.modality"


class _KeepAwakeRoute(APIRoute):
    """Holds the Mac awake from the arrival of a request until its response is sent.

    Wrapping the route's ASGI call covers model loading, the backend's work and the
    whole stream, and releases exactly once however the request ends.
    """

    async def handle(self, scope, receive, send) -> None:
        keepawake.begin()
        try:
            await super().handle(scope, receive, send)
        finally:
            keepawake.end()
            if modality := scope.get(_MODALITY):
                _tracker.end(modality)


async def proxy(path: str, request: Request) -> Response:
    cfg = _config()

    # --- determine which model is requested ---
    model_name: str | None = request.query_params.get("model")
    body_bytes = await request.body()
    body: dict = {}

    if body_bytes:
        try:
            body = json.loads(body_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        if not model_name:
            model_name = body.get("model")

    # For multipart/form-data (e.g. audio transcriptions), extract `model` form field
    if not model_name and body_bytes:
        ct = request.headers.get("content-type", "")
        if "multipart/form-data" in ct:
            m = re.search(rb'name="model"\r\n\r\n([^\r\n]+)', body_bytes)
            if m:
                model_name = m.group(1).decode(errors="replace").strip()

    if not model_name:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Missing `model` field", "type": "invalid_request_error"}},
        )

    model_cfg = cfg.model_by_name(model_name)
    if model_cfg is None:
        available = [m.name for m in cfg.models]
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Unknown model '{model_name}'. Available: {available}",
                    "type": "invalid_request_error",
                }
            },
        )

    if model_cfg.is_job:
        return JSONResponse(
            status_code=400,
            content={"error": {
                "message": f"Model '{model_name}' generates video; submit jobs to POST /v1/videos.",
                "type": "invalid_request_error",
            }},
        )

    # --- sliders/toggles on a model without any: reject before starting or evicting models.
    # Ids and values are checked by the model server.
    if model_cfg.modality == "image" and isinstance(body, dict):
        for field in ("sliders", "toggles"):
            if body.get(field) not in (None, {}) and not getattr(model_cfg, field):
                print(f"[router] error 400: model {model_name!r} has no {field}", flush=True)
                return JSONResponse(
                    status_code=400,
                    content={"error": {
                        "message": f"Model '{model_name}' has no {field}.",
                        "type": "invalid_request_error",
                    }},
                )

    request.scope[_MODALITY] = model_cfg.modality
    _tracker.begin(model_cfg.modality)

    # --- on-demand start + LRU eviction ---
    try:
        await _memory_manager().ensure_model_ready(model_name)
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"error": {
                "message": f"Failed to start model '{model_name}': {exc}",
                "type": "service_unavailable",
            }},
        )

    # --- reject image content for text-only models before touching the backend ---
    if body and _has_non_text_content(body) and not model_cfg.accepts_image_input:
        multimodal_models = [m.name for m in cfg.models if m.accepts_image_input]
        return JSONResponse(
            status_code=400,
            content={"error": {
                "message": (
                    f"Model '{model_name}' is text-only and does not support image content. "
                    f"Use a multimodal model instead: {multimodal_models}"
                ),
                "type": "invalid_request_error",
            }},
        )

    # --- inject default hyperparams (caller values win) + rewrite model alias ---
    if body:
        defaults = model_cfg.defaults.as_request_fields()
        for key, val in defaults.items():
            if key not in body:
                body[key] = val
        # Rewrite the friendly alias to the full source ID the backend expects.
        body["model"] = model_cfg.source

        # Backend-specific request rewriting (thinking-budget handling, etc.).
        model_cfg.resolve_backend().transform_request(body, model_cfg)

        body_bytes = json.dumps(body).encode()

    # --- forward ---
    backend = model_cfg.backend_url()
    url = f"{backend}/{path}"

    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    if body_bytes:
        headers["content-length"] = str(len(body_bytes))

    is_stream = body.get("stream", False) or request.query_params.get("sse") == "true"
    fwd_params = {k: v for k, v in request.query_params.items() if k != "model"}

    # Mark the model busy for the duration of the actual backend call, so the
    # eviction logic in MemoryManager can wait for it to finish instead of
    # killing it mid-request. Guard against a double decrement across the
    # early-return / exception / streaming-generator exit paths below.
    if request.method == "POST":
        _count(model_name)
    _memory_manager().mark_busy(model_name)
    marked_idle = False

    def _mark_idle_once() -> None:
        nonlocal marked_idle
        if not marked_idle:
            marked_idle = True
            _memory_manager().mark_idle(model_name)

    if is_stream:
        # Pre-flight: a downed backend must return a real HTTP 503 rather than
        # yielding raw JSON through the SSE stream.  Clients like Pi see a
        # non-SSE body as "Stream ended without finish_reason" otherwise.
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as probe:
                await probe.head(backend)
        except (httpx.ConnectError, httpx.TimeoutException):
            _count(model_name, error=True)
            _mark_idle_once()
            return _backend_unavailable(model_name, model_cfg.port)

        # Client must live inside the generator — it would be closed by the time
        # Starlette starts iterating if we opened it in the outer scope.
        async def _stream_gen() -> AsyncGenerator[bytes, None]:
            tail = b"\n\n"  # the last bytes sent: is the stream between two events?
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    try:
                        async with client.stream(
                            request.method, url,
                            content=body_bytes, headers=headers, params=fwd_params,
                        ) as resp:
                            if resp.status_code >= 400:
                                _count(model_name, error=True)
                                # Backend returned an error (e.g. 404 from mlx_lm.server
                                # when it rejects a request). Emit a proper SSE error so
                                # the client sees it rather than "Stream ended without
                                # finish_reason".
                                raw = await resp.aread()
                                yield _sse_error(_error_message(raw), "backend_error", resp.status_code)
                                return
                            async for chunk in resp.aiter_bytes():
                                tail = (tail + chunk)[-2:]
                                yield chunk
                    except httpx.TransportError:
                        # Stopped, evicted or crashed. Without an event the client
                        # would only see its connection break off.
                        _count(model_name, error=True)
                        if tail != b"\n\n":
                            yield b"\n\n"  # close the half-sent event
                        yield _sse_error(f"Backend for '{model_name}' died mid-stream", "service_unavailable")
            finally:
                _mark_idle_once()

        return StreamingResponse(_stream_gen(), media_type="text/event-stream")
    else:
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                resp = await client.request(
                    request.method, url,
                    content=body_bytes, headers=headers, params=fwd_params,
                )
            if resp.status_code >= 400:
                _count(model_name, error=True)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=_reply_headers(resp.headers),
            )
        except (httpx.ConnectError, httpx.TimeoutException):
            _count(model_name, error=True)
            return _backend_unavailable(model_name, model_cfg.port)
        except httpx.TransportError:
            _count(model_name, error=True)
            return JSONResponse(
                status_code=503,
                content={"error": {
                    "message": f"Backend for '{model_name}' died during the request",
                    "type": "service_unavailable",
                }},
            )
        finally:
            _mark_idle_once()


# Headers of a backend reply that describe how its bytes travelled, not what they are.
# The router sends the decoded body again with its own framing: a backend's
# `transfer-encoding: chunked` next to the router's content-length is rejected by
# Node's undici, `content-encoding` would mislabel the already decoded body, and
# date/server would be doubled by uvicorn's own.
_NOT_FORWARDED = frozenset({
    "transfer-encoding", "content-length", "content-encoding", "connection", "keep-alive",
    "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade", "date", "server",
})


def _reply_headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _NOT_FORWARDED}


app.router.add_api_route(
    "/{path:path}", proxy, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    route_class_override=_KeepAwakeRoute,
)
