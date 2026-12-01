"""
Ideogram 4 image generation wrapper.
Exposes /v1/images/generations (txt2img only — no img2img support in Ideogram 4).

Presets map to mflux's Ideogram4Scheduler:
  V4_TURBO_12  — 12 steps, variable guidance schedule (fastest)
  V4_DEFAULT_20 — 20 steps, variable guidance schedule (default)
  V4_QUALITY_48 — 48 steps, variable guidance schedule (highest quality)

When steps matches a known preset (12, 20, 48), the full preset schedule is used.
Any other step count passes num_inference_steps directly (flat guidance=7.0).
Explicit preset= in the request always wins.

SSE progress via ?sse=true (same event format as mflux2):
  progress: {"type":"progress","step":N,"total":N,"percent":N,"eta_seconds":N}
  done:     {"type":"done","created":N,"data":[{"b64_json":"...","revised_prompt":"..."}]}
  error:    {"type":"error","message":"..."}

Batch (n>1): sequential calls to generate_image (no tensor-batched batch API);
progress counts denoising steps across all images.

A client disconnect stops the generation at the next step.

`sliders` picks slider LoRAs and their strength for one request, `toggles` turns
optional LoRAs on or off; they apply to both transformers (see _mflux_sliders.py).
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import io
import json
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from _mflux_image_app import GenerationAborted, ProgressCallback, error_response
from _mflux_sliders import (
    IDEOGRAM4, SliderBank, SliderLoadError, SliderRequestError, add_sliders_argument, prepare,
)
from _wrapper_base import add_health, base_parser, serve


_model = None
_model_source: str = ""
_model_init_kwargs: dict = {}
_mlx_executor: concurrent.futures.ThreadPoolExecutor | None = None
_sliders: dict | None = None
_bank: SliderBank | None = None

STEP_TO_PRESET: dict[int, str] = {
    12: "V4_TURBO_12",
    20: "V4_DEFAULT_20",
    48: "V4_QUALITY_48",
}


class ImageGenRequest(BaseModel):
    model: str = ""
    prompt: str
    negative_prompt: Optional[str] = None  # accepted for API compatibility, ignored
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "b64_json"
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seed: Optional[int] = None
    preset: Optional[str] = None  # V4_TURBO_12 | V4_DEFAULT_20 | V4_QUALITY_48
    sliders: Any = None  # {slider id: strength}
    toggles: Any = None  # {toggle id: true/false}


def _resolve_preset_and_steps(req: ImageGenRequest) -> tuple[str | None, int | None]:
    """Return (preset, num_inference_steps) to pass to generate_image.

    preset=X, num_inference_steps=None → mflux uses the preset's variable guidance schedule.
    preset=None, num_inference_steps=N → flat guidance=7.0 for N steps.
    preset=None, num_inference_steps=None → mflux defaults to V4_DEFAULT_20.
    """
    if req.preset:
        return req.preset, None
    if req.steps in STEP_TO_PRESET:
        return STEP_TO_PRESET[req.steps], None
    if req.steps:
        return None, req.steps
    return None, None


def _resolve_dims(req: ImageGenRequest) -> tuple[int, int]:
    if req.width is not None and req.height is not None:
        return req.width, req.height
    try:
        w_str, h_str = req.size.split("x")
        return int(w_str), int(h_str)
    except (ValueError, AttributeError):
        return 1024, 1024


app = FastAPI()
add_health(app, lambda: {"model": _model_source, "status": "ok"})


def _generate_all(request: ImageGenRequest, cb: ProgressCallback, active: tuple = ()) -> list | None:
    """Runs on the MLX thread. None = aborted by a client disconnect."""
    width, height = _resolve_dims(request)
    preset, num_steps = _resolve_preset_and_steps(request)
    base_seed = request.seed if request.seed is not None else int(time.time())
    print(
        f"generate: prompt={request.prompt!r:.80}"
        f" n={request.n} preset={preset!r} steps={num_steps}"
        f" guidance={request.guidance_scale} size={width}x{height} seed={base_seed}"
        f" loras={ {s.id: v for s, v in active} }",
        flush=True,
    )
    _model.callbacks.register(cb)
    try:
        with _bank.apply(active) if active else contextlib.nullcontext():
            return [
                _model.generate_image(
                    seed=base_seed + i,
                    prompt=request.prompt,
                    num_inference_steps=num_steps,
                    height=height,
                    width=width,
                    guidance=request.guidance_scale,
                    preset=preset,
                )
                for i in range(request.n)
            ]
    except GenerationAborted:
        print("[ideogram4] generation aborted (client disconnected)", flush=True)
        return None
    finally:
        _model.callbacks = type(_model.callbacks)()  # a fresh, empty CallbackRegistry


def _response(results: list, prompt: str) -> dict:
    data = []
    for result in results:
        buf = io.BytesIO()
        result.image.save(buf, format="PNG")
        data.append({"b64_json": base64.b64encode(buf.getvalue()).decode(), "revised_prompt": prompt})
    return {"created": int(time.time()), "data": data}


async def _watch(http_req: Request, cb: ProgressCallback, task: asyncio.Future) -> None:
    while not task.done():
        if await http_req.is_disconnected():
            cb.abort_event.set()
            return
        await asyncio.sleep(0.3)


async def _run_generate(request: ImageGenRequest, http_req: Request, active: tuple) -> JSONResponse:
    cb = ProgressCallback(request.n, None)
    task = asyncio.get_running_loop().run_in_executor(_mlx_executor, _generate_all, request, cb, active)
    watcher = asyncio.create_task(_watch(http_req, cb, task))
    try:
        results = await task
    except SliderLoadError as exc:
        traceback.print_exc()
        return error_response(500, str(exc))
    finally:
        watcher.cancel()
    if results is None:
        return JSONResponse({"created": int(time.time()), "data": []})
    return JSONResponse(_response(results, request.prompt))


async def _run_generate_sse(request: ImageGenRequest, http_req: Request, active: tuple) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cb = ProgressCallback(request.n, lambda ev: loop.call_soon_threadsafe(queue.put_nowait, ev))

    def _work():
        try:
            return _generate_all(request, cb, active)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel, also on error

    task = loop.run_in_executor(_mlx_executor, _work)
    watcher = asyncio.create_task(_watch(http_req, cb, task))

    async def event_stream():
        try:
            while (event := await queue.get()) is not None:
                yield f"data: {json.dumps(event)}\n\n"
            try:
                results = await task
            except Exception as exc:
                traceback.print_exc()
                message = f"generation failed: {exc}"
            else:
                if results is not None:
                    yield f"data: {json.dumps({'type': 'done', **_response(results, request.prompt)})}\n\n"
                    return
                message = "generation aborted"
            yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"
        finally:
            # On a disconnect Starlette drops this stream, often before the watcher
            # has noticed. Harmless once the generation is finished.
            cb.abort_event.set()
            watcher.cancel()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/v1/images/generations")
async def generate_images(request: ImageGenRequest, http_req: Request, sse: bool = False):
    if request.negative_prompt:
        print(
            f"[ideogram4] negative_prompt ignored (not supported by Ideogram4 API): {request.negative_prompt!r:.60}",
            flush=True,
        )
    try:
        selection = prepare(request.sliders, request.prompt, _sliders, IDEOGRAM4, toggles=request.toggles)
    except SliderRequestError as exc:
        return error_response(400, str(exc))
    request = request.model_copy(update={"prompt": selection.prompt})
    if sse:
        return await _run_generate_sse(request, http_req, selection.active)
    return await _run_generate(request, http_req, selection.active)


def main():
    global _model, _model_source, _model_init_kwargs, _mlx_executor, _sliders, _bank

    parser = base_parser("mflux Ideogram 4 image generation server")
    parser.add_argument(
        "--quantize", type=int, default=None, choices=[4, 8],
        help="Weight quantization bits (None = fp8/BF16 as stored in weights)",
    )
    parser.add_argument(
        "--lora-paths", nargs="+", default=None,
        help="LoRA .safetensors paths (loaded at startup)",
    )
    parser.add_argument(
        "--lora-scales", nargs="+", type=float, default=None,
        help="LoRA scale weights (one per --lora-paths entry, default 1.0)",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Local model directory override (use with pre-quantized community models)",
    )
    add_sliders_argument(parser)
    args = parser.parse_args()

    _model_source = args.model
    _sliders = args.sliders

    lora_paths = None
    if args.lora_paths:
        lora_paths = [str(Path(p).expanduser()) for p in args.lora_paths]

    model_path = str(Path(args.model_path).expanduser()) if args.model_path else None

    extra = []
    if lora_paths:
        extra.append(f"lora={lora_paths}")
    if model_path:
        extra.append(f"model_path={model_path}")
    desc = ", ".join(extra) if extra else "no extras"
    print(
        f"Loading Ideogram 4 model: {args.model} "
        f"(quantize={args.quantize}, {desc})",
        flush=True,
    )

    _mlx_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def _init_model():
        global _model
        from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4
        from mflux.models.common.config.model_config import ModelConfig
        model_config = ModelConfig.from_name(args.model)
        _model = Ideogram4(
            quantize=args.quantize,
            model_path=model_path,
            model_config=model_config,
            lora_paths=lora_paths,
            lora_scales=args.lora_scales,
        )

    _mlx_executor.submit(_init_model).result()
    if _sliders:
        _bank = SliderBank(_model, _sliders, IDEOGRAM4)

    print(f"Model loaded. Starting server on {args.host}:{args.port}", flush=True)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
