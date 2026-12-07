"""Shared server of the upscalers (`seedvr2_wrapper.py`, `hat_wrapper.py`).

Endpoints:
  POST /v1/images/upscale  one image in `images`, exactly one of `scale` / `short_edge`
  GET  /                   health

Nothing is silently adjusted: unknown fields, a factor the engine does not do and
outputs above `--max-megapixels` are 400s. The result is always a PNG; what the
image handling could not carry over is listed in `data[0].notes` (_upscale_io.py).

SSE via ?sse=true (event format of the image backends):
  progress: {"type":"progress","step":N,"total":N,"percent":N,"eta_seconds":N}
  done:     {"type":"done","created":N,"data":[...]}
  error:    {"type":"error","message":"..."}

An engine is `engine(rgb, (width, height), seed, progress) -> rgb` (uint8 arrays).
It runs on one dedicated thread and calls `progress(step, total)` between units of
work; that call raises GenerationAborted once the client is gone.

Runs in the isolated backend envs: stdlib, fastapi, pydantic, PIL, numpy.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import json
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from _upscale_io import InputError, SourceImage, read_image, target_size, write_png
from _wrapper_base import add_health, base_parser, error_response, log_rejection

DEFAULT_SEED = 42


class UpscaleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = ""
    images: list[str]
    scale: Optional[float] = Field(None, strict=True)
    short_edge: Optional[int] = Field(None, strict=True)
    seed: Optional[int] = Field(None, strict=True)
    response_format: str = "b64_json"


@dataclass(frozen=True)
class UpscaleSpec:
    label: str                        # backend name, used in messages and logs
    scales: tuple[int, ...] | None    # the only factors the engine does; None: any, or short_edge
    seeded: bool                      # False: the result has no randomness, `seed` is refused


class GenerationAborted(Exception):
    pass


class BadResult(RuntimeError):
    pass


Engine = Callable  # (rgb, (width, height), seed, progress) -> rgb


def _prepare(spec: UpscaleSpec, req: UpscaleRequest, max_megapixels: float) -> tuple[SourceImage, tuple[int, int]]:
    if req.response_format != "b64_json":
        raise InputError("response_format must be b64_json")
    if len(req.images) != 1:
        raise InputError("`images` must hold exactly one image")
    if req.seed is not None and not spec.seeded:
        raise InputError(f"{spec.label} does not accept: seed (its result has no randomness)")
    if spec.scales is not None and (req.short_edge is not None or req.scale not in spec.scales):
        allowed = " or ".join(str(s) for s in spec.scales)
        raise InputError(f"{spec.label} needs scale {allowed} (no other factor, no short_edge)")
    try:
        data = base64.b64decode(req.images[0], validate=True)
    except ValueError:
        raise InputError("images[0] is not valid base64")
    source = read_image(data)
    size = target_size(source.width, source.height, scale=req.scale, short_edge=req.short_edge)
    megapixels = size[0] * size[1] / 1e6
    if megapixels > max_megapixels:
        raise InputError(f"the output would have {megapixels:.1f} megapixels ({size[0]}x{size[1]}),"
                         f" the limit of this model is {max_megapixels:g}")
    return source, size


def create_app(spec: UpscaleSpec, engine: Engine, executor: concurrent.futures.Executor, model: str,
               max_megapixels: float, after_request: Callable[[], None] | None = None) -> FastAPI:
    app = FastAPI()

    def _fail(status: int, message: str) -> JSONResponse:
        log_rejection(spec.label, status, message)
        return error_response(status, message)

    @app.exception_handler(RequestValidationError)
    async def _invalid_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _fail(400, "; ".join(
            f"{'.'.join(str(p) for p in e['loc'] if p != 'body') or 'body'}: {e['msg']}" for e in exc.errors()))

    add_health(app, lambda: {"model": model, "backend": spec.label, "status": "ok"})

    def _work(source: SourceImage, size: tuple[int, int], seed: int, abort: threading.Event,
              push: Callable[[dict], None] | None) -> dict | None:
        """Runs on the engine thread. None = aborted by a client disconnect."""
        started = time.time()

        def progress(step: int, total: int) -> None:
            if abort.is_set():
                raise GenerationAborted()
            if push is not None:
                per_step = (time.time() - started) / step if step else 0
                push({"type": "progress", "step": step, "total": total, "percent": int(step / total * 100),
                      "eta_seconds": round(per_step * (total - step), 1)})

        try:
            if abort.is_set():
                raise GenerationAborted()
            out = engine(source.rgb, size, seed, progress)
            if out.shape != (size[1], size[0], 3):
                raise BadResult(f"the engine returned {out.shape[1]}x{out.shape[0]} instead of {size[0]}x{size[1]}")
            if not out.any() and source.rgb.any():
                raise BadResult("the model returned a pure black image: numerical failure, not a result")
            item = {
                "b64_json": base64.b64encode(write_png(source, out)).decode(),
                "width": size[0], "height": size[1],
                "source_width": source.width, "source_height": source.height,
                "notes": source.notes,
            }
            print(f"[{spec.label}] {source.width}x{source.height} -> {size[0]}x{size[1]}"
                  f" in {time.time() - started:.1f}s", flush=True)
            return {"created": int(time.time()), "data": [item]}
        except GenerationAborted:
            print(f"[{spec.label}] aborted (client disconnected)", flush=True)
            return None
        finally:
            if after_request is not None:
                try:
                    after_request()
                except Exception:  # diagnostics must not replace the request's outcome
                    traceback.print_exc()

    async def _watch(http_req: Request, abort: threading.Event, task: asyncio.Future) -> None:
        while not task.done():
            if await http_req.is_disconnected():
                abort.set()
                return
            await asyncio.sleep(0.3)

    @app.post("/v1/images/upscale")
    async def upscale(req: UpscaleRequest, http_req: Request, sse: bool = False):
        try:
            source, size = _prepare(spec, req, max_megapixels)
        except InputError as e:
            return _fail(400, str(e))
        seed = req.seed if req.seed is not None else DEFAULT_SEED
        loop = asyncio.get_running_loop()
        abort = threading.Event()
        queue: asyncio.Queue = asyncio.Queue()
        push = (lambda ev: loop.call_soon_threadsafe(queue.put_nowait, ev)) if sse else None

        def _run():
            try:
                return _work(source, size, seed, abort, push)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel, also on error

        task = loop.run_in_executor(executor, _run)
        watcher = asyncio.create_task(_watch(http_req, abort, task))

        if not sse:
            try:
                result = await task
            except Exception as e:
                traceback.print_exc()
                return _fail(500, f"upscaling failed: {e}")
            finally:
                watcher.cancel()
            return JSONResponse(result if result is not None else {"created": int(time.time()), "data": []})

        async def event_stream():
            try:
                while (event := await queue.get()) is not None:
                    yield f"data: {json.dumps(event)}\n\n"
                try:
                    result = await task
                except Exception as e:
                    traceback.print_exc()
                    message = f"upscaling failed: {e}"
                    log_rejection(spec.label, 500, message)
                else:
                    if result is not None:
                        yield f"data: {json.dumps({'type': 'done', **result})}\n\n"
                        return
                    message = "upscaling aborted"
                yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"
            finally:
                # On a disconnect Starlette drops this stream, often before the watcher noticed.
                abort.set()
                watcher.cancel()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def build_parser(description: str, max_megapixels: float) -> argparse.ArgumentParser:
    parser = base_parser(description)
    parser.add_argument("--max-megapixels", type=float, default=max_megapixels,
                        help="Largest output accepted (default: %(default)s)")
    return parser
