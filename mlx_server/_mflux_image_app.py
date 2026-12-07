"""Shared server for single-class mflux image families (Krea 2, MOSS-Image, Qwen-Image 2.1, FLUX 3 klein).

Each family wrapper (`krea2_wrapper.py`, ...) only declares a `FamilySpec` and
calls `main(spec)`. This module runs in the isolated `image` venv; mflux itself is
imported lazily (inside `load_model`), so tests can drive `create_app` with a
fake model and no mflux installed.

Endpoints:
  POST /v1/images/generations  txt2img; with `images` an img2img edit (if supported)
  POST /v1/images/edits        img2img edit, `images` required (if supported)
  GET  /                       health

Request handling rules:
  - Only fields the caller (or the router's config defaults) actually set are
    passed to mflux; everything else uses the model class's own defaults.
  - An edit renders at the reference image's size (the router merges generation
    defaults such as 1024x1024 into every body, so width/height cannot tell a
    caller's wish from a config default), unless `output_size: "request"` says the
    width/height are meant. mflux snaps sizes to its own grid.
  - A multi-reference family (`max_reference_images`) gets `image_paths` and no
    size on an edit: mflux derives it from the first reference.
  - Fields the family does not accept, and editing on a txt2img-only family,
    are rejected with 400, never silently dropped. A ValueError raised by mflux
    (e.g. Qwen's step/guidance check) is a 400 with mflux's message.

SSE progress via ?sse=true (same event format as mflux2):
  progress: {"type":"progress","step":N,"total":N,"percent":N,"eta_seconds":N}
  done:     {"type":"done","created":N,"data":[{"b64_json":"...","revised_prompt":"..."}]}
  error:    {"type":"error","message":"..."}
With n>1 the images are generated one after another (seeds seed, seed+1, ...);
progress counts denoising steps across all of them.

`sliders` and `toggles` (families with a `slider_family`) pick slider LoRAs with
their strength and switch optional LoRAs on or off for this request; see
_mflux_sliders.py.

MLX keeps freed buffers for reuse. Requests of varying shapes (resolution, LoRA
set, references) make that cache grow over time, so it is capped
(`--cache-limit-gb`). After every request the log gets `memory: active= cache=
peak=`: growing `cache` is the buffer cache, growing `active` (beyond the loaded
sliders) would be a leak.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import contextlib
import importlib
import io
import json
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from _mflux_sliders import (
    Slider, SliderBank, SliderFamily, SliderLoadError, SliderRequestError, add_sliders_argument, prepare,
)
from _wrapper_base import add_health, base_parser, serve

# Family-specific request fields. A family lists the ones its generate_image
# accepts in FamilySpec.extra_fields; the rest are rejected when set.
EXTRA_FIELDS = (
    "scheduler", "step_cache_ratio", "teacache_ratio",
    "uncond_skip_layers", "pid_decode", "pid_degrade_sigma",
)


DEFAULT_CACHE_LIMIT_GB = 16


class ImageGenRequest(BaseModel):
    model: str = ""
    prompt: str
    negative_prompt: Optional[str] = None
    n: int = 1
    size: Optional[str] = None
    response_format: str = "b64_json"
    images: Optional[list[str]] = None
    image_strength: Optional[float] = None
    # Accepted for client compatibility with mflux2; editing is implied by `images`.
    edit_mode: Optional[bool] = None
    # Merged from config defaults by the router.
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seed: Optional[int] = None
    # {slider id: strength}. Untyped so that every mistake is our 400, never coerced.
    sliders: Any = None
    # {toggle id: true/false}, likewise untyped.
    toggles: Any = None
    # Family-specific (see EXTRA_FIELDS).
    scheduler: Optional[str] = None
    step_cache_ratio: Optional[float] = None
    teacache_ratio: Optional[float] = None
    uncond_skip_layers: Optional[list[int]] = None
    pid_decode: Optional[bool] = None
    pid_degrade_sigma: Optional[float] = None
    # Edit-LoRA settings (families with in_context_edit); the toggle's config supplies the defaults.
    ref_boost: Optional[float] = None
    grounding_px: Optional[int] = None
    ref_position: Optional[str] = None
    # With two reference images: ref_boost / ref_position are the last one's (the subject), these the first's.
    ref_boost_a: Optional[float] = None
    ref_position_a: Optional[str] = None
    # "fit" (default) or "crop": how a reference of another aspect ratio is fitted to the output.
    fit_mode: Optional[str] = None
    # Crop each reference before the edit: [left, top, right, bottom] as fractions of the image (one box for
    # one image, else a list with a box or null per image). The edit then sees only that part (and renders at
    # its size unless output_size is "request"), e.g. an arm without the face.
    ref_crop: Any = None
    # "reference" (default): an edit with one image renders at that image's size. "request": at width x height
    # (several images always do), so a character reference can become a wide sheet or a square portrait.
    output_size: Optional[str] = None
    # NAG, a negative prompt for edits at guidance 1: nag_phi (the scale) switches it on, the other two
    # tune it (defaults 2.5 and 0.25). Uses `negative_prompt`.
    nag_phi: Optional[float] = None
    nag_tau: Optional[float] = None
    nag_alpha: Optional[float] = None


@dataclass(frozen=True)
class FamilySpec:
    label: str                       # backend name, used in messages and logs
    description: str                 # argparse description
    model_class: str                 # "module.path:ClassName"
    supports_edit: bool
    extra_fields: frozenset[str] = frozenset()
    # Adds family-specific CLI flags and maps parsed args to extra __init__ kwargs.
    add_args: Callable[[argparse.ArgumentParser], None] | None = None
    init_kwargs: Callable[[argparse.Namespace], dict] = field(default=lambda args: {})
    # Set for models that take `image_paths` (1..N, no image_strength) instead of one `image_path`.
    max_reference_images: int | None = None
    supports_negative_prompt: bool = True
    # Set for families that take slider LoRAs (their backend has supports_sliders).
    slider_family: SliderFamily | None = None
    # An edit is an in-context edit driven by an edit toggle (no img2img, no image_strength); the
    # model's generate_image then takes `edit_params`. `max_reference_images` is then how many images an
    # edit takes: `image_path` is one path (the output has the image's size) or a list (the output has the
    # requested width x height).
    in_context_edit: bool = False


class BadRequest(Exception):
    pass


class GenerationAborted(Exception):
    pass


class ProgressCallback:
    """Registered on the model's CallbackRegistry for one request (all n images)."""

    def __init__(self, n_images: int, push: Callable[[dict], None] | None):
        self._n = n_images
        self._push = push
        self._done_before = 0      # steps finished in earlier images
        self._per_image = 0
        self._step = 0             # steps done in the current image
        self._t1: float | None = None  # first in_loop call: the ETA clock
        self.abort_event = threading.Event()

    def call_before_loop(self, seed, prompt, latents, config, **kw):
        self._done_before += self._step
        self._step = 0
        # img2img starts later in the schedule; only the remaining steps run.
        self._per_image = config.num_inference_steps - getattr(config, "init_time_step", 0)

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps, **kw):
        if self.abort_event.is_set():
            raise GenerationAborted()
        self._step += 1
        if self._push is None:
            return
        step = self._done_before + self._step
        total = max(self._per_image * self._n, step)
        # Most mflux loops call this before evaluating the step (MLX is lazy), so the
        # time since the first call covers step-1 steps. 0 = no estimate yet. For the
        # loops that evaluate first, the ETA is one step too high.
        now = time.time()
        if self._t1 is None:
            self._t1 = now
        per_step = (now - self._t1) / (step - 1) if step > 1 else 0
        self._push({
            "type": "progress", "step": step, "total": total,
            "percent": int(step / total * 100),
            "eta_seconds": round(per_step * (total - step + 1), 1),
        })


def log_memory(label: str) -> None:
    """One line of MLX memory use; call on the MLX thread."""
    import mlx.core as mx

    gib = 2**30
    print(f"[{label}] memory: active={mx.get_active_memory() / gib:.1f}G"
          f" cache={mx.get_cache_memory() / gib:.1f}G peak={mx.get_peak_memory() / gib:.1f}G", flush=True)
    mx.reset_peak_memory()


def set_cache_limit(gigabytes: float) -> None:
    import mlx.core as mx

    mx.set_cache_limit(int(gigabytes * 2**30))


def log_rejection(label: str, status: int, message: str) -> None:
    """The access log only has the status; the model log must also say why."""
    print(f"[{label}] error {status}: {message}", flush=True)


def error_response(status: int, message: str) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


class BlackImageError(RuntimeError):
    """The result is pure black: non-finite pixels are cast to 0, so this is a numerical failure."""


def _check_not_black(result: Any, seed: int) -> Any:
    img = getattr(result, "image", result)
    if not any(img.convert("RGB").getextrema()[band][1] for band in range(3)):
        raise BlackImageError(f"the model returned a pure black image (seed {seed}): numerical failure, not a result")
    return result


def _encode_png(result: Any) -> str:
    img = getattr(result, "image", result)  # GeneratedImage or a raw PIL image
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _parse_size(size: str | None) -> tuple[int, int] | None:
    if not size:
        return None
    try:
        w, h = size.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise BadRequest(f"size must look like WIDTHxHEIGHT, got {size!r}")


class _Job:
    """One validated request: generate_image kwargs, seeds and temp files."""

    def __init__(self, spec: FamilySpec, req: ImageGenRequest, edit_endpoint: bool,
                 sliders: dict[str, Slider] | None = None):
        self.tmp_files: list[str] = []
        if req.n < 1:
            raise BadRequest("n must be at least 1")
        unsupported = [f for f in EXTRA_FIELDS if f not in spec.extra_fields and getattr(req, f) is not None]
        if unsupported:
            raise BadRequest(f"{spec.label} does not accept: {', '.join(unsupported)}")
        if (edit_endpoint or req.images) and not spec.supports_edit:
            raise BadRequest(f"{spec.label} does not support image editing (text-to-image only)")
        if edit_endpoint and not req.images:
            raise BadRequest("/v1/images/edits needs at least one image in `images`")
        max_images = spec.max_reference_images or 1
        if req.images and len(req.images) > max_images:
            limit = "exactly one reference image" if max_images == 1 else f"at most {max_images} reference images"
            raise BadRequest(f"{spec.label} takes {limit}")
        if req.negative_prompt and not spec.supports_negative_prompt:
            raise BadRequest(f"{spec.label} does not accept: negative_prompt")
        if req.image_strength is not None and spec.in_context_edit:
            raise BadRequest(f"{spec.label} does not accept: image_strength (edits use an edit toggle, not img2img)")
        if req.image_strength is not None:
            if spec.max_reference_images is not None:
                raise BadRequest(f"{spec.label} does not accept: image_strength")
            if not req.images:
                raise BadRequest("image_strength needs a reference image in `images`")
        try:
            selection = prepare(req.sliders, req.prompt, sliders, spec.slider_family, toggles=req.toggles)
        except SliderRequestError as e:
            raise BadRequest(str(e)) from e
        self.active = selection.active
        self.prompt = selection.prompt
        edit_params = self._edit_params(spec, req, selection, sliders)

        kw: dict[str, Any] = {"prompt": self.prompt}
        if req.steps is not None:
            kw["num_inference_steps"] = req.steps
        if req.guidance_scale is not None:
            kw["guidance"] = req.guidance_scale
        if req.negative_prompt:
            kw["negative_prompt"] = req.negative_prompt
        for f in spec.extra_fields:
            v = getattr(req, f)
            if v is not None:
                kw[f] = tuple(v) if f == "uncond_skip_layers" else v

        if req.images and spec.in_context_edit:
            paths = [self._write_image(b64, i) for i, b64 in enumerate(req.images)]
            from PIL import Image
            from _mflux_krea2_edit import crop_pixels, parse_ref_crops, target_size
            try:
                for path, box in zip(paths, parse_ref_crops(req.ref_crop, len(paths))):
                    if box is not None:
                        with Image.open(path) as im:
                            im.load()
                            cropped = im.crop(crop_pixels(box, *im.size))
                        cropped.save(path, format="PNG")
                dims = None
                if len(paths) > 1 or req.output_size == "request":  # several references, or asked for: the requested size
                    dims = (req.width, req.height) if req.width and req.height else _parse_size(req.size)
                if dims is None:
                    with Image.open(paths[0]) as im:
                        dims = im.size
                size = target_size(*dims)
            except ValueError as e:
                self.cleanup()
                raise BadRequest(str(e)) from e
            kw["edit_params"] = edit_params
            kw["width"], kw["height"] = size
            kw["image_path"] = paths[0] if len(paths) == 1 else paths
        elif req.images and spec.max_reference_images is not None:
            kw["image_paths"] = [self._write_image(b64, i) for i, b64 in enumerate(req.images)]
        elif req.images:
            path = self._write_image(req.images[0], 0)
            from PIL import Image
            with Image.open(path) as im:
                size = im.size
            if edit_params is not None:
                from _mflux_krea2_edit import target_size
                try:
                    size = target_size(*size)
                except ValueError as e:
                    self.cleanup()
                    raise BadRequest(str(e)) from e
                kw["edit_params"] = edit_params
            kw["width"], kw["height"] = size
            kw["image_path"] = path
            if req.image_strength is not None:
                kw["image_strength"] = req.image_strength
        else:
            dims = (req.width, req.height) if req.width and req.height else _parse_size(req.size)
            if dims:
                kw["width"], kw["height"] = dims

        base = req.seed if req.seed is not None else int(time.time())
        self.seeds = [base + i for i in range(req.n)]
        self.kwargs = kw

    @staticmethod
    def _edit_params(spec: FamilySpec, req: ImageGenRequest, selection: Any, registry: Any) -> Any:
        """EditParams when an edit toggle is on (None otherwise); rejects every inconsistent combination."""
        given = [f for f in ("ref_boost", "grounding_px", "ref_position", "ref_boost_a", "ref_position_a", "fit_mode",
                             "ref_crop", "output_size", "nag_phi", "nag_tau", "nag_alpha") if getattr(req, f) is not None]
        if not spec.in_context_edit:
            if given:
                raise BadRequest(f"{spec.label} does not accept: {', '.join(given)}")
            return None
        if selection.edit is None:
            if req.images:
                ids = [i for i, s in (registry or {}).items() if s.is_edit]
                raise BadRequest("an edit needs an edit toggle (toggles: {id: true}); "
                                 + (f"available: {', '.join(ids)}" if ids else "this model has none"))
            if given:
                raise BadRequest(f"{', '.join(given)} only apply to edits (turn on an edit toggle)")
            return None
        if not req.images:
            raise BadRequest("edit toggles need a reference image in `images`")
        from _mflux_krea2_edit import EditParams
        if req.output_size not in (None, "reference", "request"):
            raise BadRequest("output_size must be 'reference' or 'request'")
        if req.output_size == "request" and not (req.width and req.height):
            raise BadRequest("output_size 'request' needs width and height")
        if len(req.images) < 2:
            two_only = [f for f in ("ref_boost_a", "ref_position_a") if getattr(req, f) is not None]
            if two_only:
                raise BadRequest(f"{', '.join(two_only)} need two reference images")
        if req.nag_phi is None and (req.nag_tau is not None or req.nag_alpha is not None):
            raise BadRequest("nag_tau and nag_alpha need nag_phi (it switches NAG on)")
        if req.nag_phi is not None:
            if not req.negative_prompt:
                raise BadRequest("nag_phi needs a negative_prompt (NAG is the negative prompt at guidance 1)")
            if req.guidance_scale is not None and req.guidance_scale != 1:
                raise BadRequest("nag_phi needs guidance_scale 1 (NAG replaces the negative branch of CFG)")
        try:
            return EditParams(
                ref_boost=req.ref_boost if req.ref_boost is not None else selection.edit.ref_boost,
                grounding_px=req.grounding_px if req.grounding_px is not None else selection.edit.grounding_px,
                ref_position=req.ref_position or "aligned",
                ref_boost_a=req.ref_boost_a if req.ref_boost_a is not None else 1.0,
                ref_position_a=req.ref_position_a or "aligned",
                fit_mode=req.fit_mode or "fit",
                nag_phi=req.nag_phi,
                **{k: v for k, v in (("nag_tau", req.nag_tau), ("nag_alpha", req.nag_alpha)) if v is not None})
        except ValueError as e:
            raise BadRequest(str(e)) from e

    def _write_image(self, b64: str, index: int) -> str:
        try:
            data = base64.b64decode(b64, validate=True)
        except ValueError:
            self.cleanup()  # earlier references
            raise BadRequest(f"images[{index}] is not valid base64")
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        f.write(data)
        f.close()
        self.tmp_files.append(f.name)
        try:
            from PIL import Image
            with Image.open(f.name) as im:
                im.verify()
        except Exception:
            self.cleanup()
            raise BadRequest(f"images[{index}] is not a readable image")
        return f.name

    def cleanup(self) -> None:
        for p in self.tmp_files:
            Path(p).unlink(missing_ok=True)
        self.tmp_files = []


def create_app(spec: FamilySpec, model: Any, executor: concurrent.futures.Executor, source: str,
               sliders: dict[str, Slider] | None = None, bank: SliderBank | None = None,
               after_request: Callable[[], None] | None = None) -> FastAPI:
    """FastAPI app serving `model` (already loaded, owned by `executor`'s single thread)."""
    if bank is None and sliders:
        bank = SliderBank(model, sliders, spec.slider_family)
    app = FastAPI()

    @app.exception_handler(RequestValidationError)
    async def _invalid_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Wrong JSON types: same error shape (and log line) as every other rejection.
        message = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'] if p != 'body') or 'body'}: {e['msg']}" for e in exc.errors())
        log_rejection(spec.label, 422, message)
        return error_response(422, message)

    add_health(app, lambda: {"model": source, "backend": spec.label, "status": "ok"})

    def _reset_callbacks() -> None:
        model.callbacks = type(model.callbacks)()  # a fresh, empty CallbackRegistry

    def _work(job: _Job, cb: ProgressCallback) -> list | None:
        """Runs on the MLX thread. None = aborted by a client disconnect."""
        model.callbacks.register(cb)
        try:
            with bank.apply(job.active) if job.active else contextlib.nullcontext():
                return [_check_not_black(model.generate_image(seed=s, **job.kwargs), s) for s in job.seeds]
        except GenerationAborted:
            return None
        except ValueError as e:  # mflux's own argument checks
            raise BadRequest(str(e)) from e
        finally:
            _reset_callbacks()
            job.cleanup()
            if after_request is not None:
                try:
                    after_request()
                except Exception:  # diagnostics must not replace the request's outcome
                    traceback.print_exc()

    def _response(results: list, prompt: str) -> dict:
        return {
            "created": int(time.time()),
            "data": [{"b64_json": _encode_png(r), "revised_prompt": prompt} for r in results],
        }

    async def _watch(http_req: Request, cb: ProgressCallback, task: asyncio.Future) -> None:
        while not task.done():
            if await http_req.is_disconnected():
                cb.abort_event.set()
                return
            await asyncio.sleep(0.3)

    def _fail(status: int, message: str) -> JSONResponse:
        log_rejection(spec.label, status, message)
        return error_response(status, message)

    async def _handle(req: ImageGenRequest, http_req: Request, sse: bool, edit_endpoint: bool):
        try:
            job = _Job(spec, req, edit_endpoint, sliders)
        except BadRequest as e:
            return _fail(400, str(e))
        print(
            f"[{spec.label}] {'edit' if req.images else 'generate'}{'(sse)' if sse else ''}:"
            f" prompt={job.prompt!r:.80} n={req.n} seeds={job.seeds[0]}..{job.seeds[-1]}"
            f" loras={ {s.id: v for s, v in job.active} }"
            f" kwargs={ {k: v for k, v in job.kwargs.items() if k not in ('prompt', 'negative_prompt', 'image_path', 'image_paths')} }",
            flush=True,
        )
        loop = asyncio.get_running_loop()

        if not sse:
            cb = ProgressCallback(req.n, None)
            task = loop.run_in_executor(executor, _work, job, cb)
            watcher = asyncio.create_task(_watch(http_req, cb, task))
            try:
                results = await task
            except BadRequest as e:
                return _fail(400, str(e))
            except (SliderLoadError, BlackImageError) as e:
                traceback.print_exc()
                return _fail(500, str(e))
            finally:
                watcher.cancel()
            if results is None:
                print(f"[{spec.label}] generation aborted (client disconnected)", flush=True)
                return JSONResponse({"created": int(time.time()), "data": []})
            return JSONResponse(_response(results, job.prompt))

        queue: asyncio.Queue = asyncio.Queue()
        cb = ProgressCallback(req.n, lambda ev: loop.call_soon_threadsafe(queue.put_nowait, ev))

        def _work_sse():
            try:
                return _work(job, cb)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel, also on error

        task = loop.run_in_executor(executor, _work_sse)
        watcher = asyncio.create_task(_watch(http_req, cb, task))

        async def event_stream():
            try:
                while (event := await queue.get()) is not None:
                    yield f"data: {json.dumps(event)}\n\n"
                try:
                    results = await task
                except BadRequest as e:
                    message = str(e)
                    log_rejection(spec.label, 400, message)
                except Exception as e:
                    traceback.print_exc()
                    message = f"generation failed: {e}"
                    log_rejection(spec.label, 500, message)
                else:
                    if results is None:
                        message = "generation aborted"
                    else:
                        yield f"data: {json.dumps({'type': 'done', **_response(results, job.prompt)})}\n\n"
                        return
                yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"
            finally:
                # On a disconnect Starlette drops this stream, often before the watcher
                # has noticed. Harmless once the generation is finished.
                cb.abort_event.set()
                watcher.cancel()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/images/generations")
    async def generations(request: ImageGenRequest, http_req: Request, sse: bool = False):
        return await _handle(request, http_req, sse, edit_endpoint=False)

    @app.post("/v1/images/edits")
    async def edits(request: ImageGenRequest, http_req: Request, sse: bool = False):
        return await _handle(request, http_req, sse, edit_endpoint=True)

    return app


def _non_negative(text: str) -> float:
    value = float(text)
    if not value >= 0:  # also rejects NaN
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def build_parser(spec: FamilySpec) -> argparse.ArgumentParser:
    parser = base_parser(spec.description)
    parser.add_argument("--quantize", type=int, default=None, choices=[3, 4, 5, 6, 8],
                        help="Weight quantization bits (default: unquantized)")
    parser.add_argument("--model-path", default=None, help="Local model directory (pre-quantized or saved)")
    parser.add_argument("--lora-paths", nargs="+", default=None, help="LoRA .safetensors paths")
    parser.add_argument("--lora-scales", nargs="+", type=float, default=None,
                        help="LoRA scales, one per --lora-paths entry")
    parser.add_argument("--cache-limit-gb", type=_non_negative, default=DEFAULT_CACHE_LIMIT_GB,
                        help="Cap of the MLX buffer cache in GiB (default: %(default)s)")
    if spec.slider_family:
        add_sliders_argument(parser)
    if spec.add_args:
        spec.add_args(parser)
    return parser


def load_model(spec: FamilySpec, args: argparse.Namespace) -> Any:
    """Instantiate the family's mflux class. `--model` is an mflux alias or HF repo id."""
    from mflux.models.common.config.model_config import ModelConfig

    module_name, class_name = spec.model_class.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(
        model_config=ModelConfig.from_name(args.model),
        quantize=args.quantize,
        model_path=str(Path(args.model_path).expanduser()) if args.model_path else None,
        lora_paths=[str(Path(p).expanduser()) for p in args.lora_paths] if args.lora_paths else None,
        lora_scales=args.lora_scales,
        **spec.init_kwargs(args),
    )


def main(spec: FamilySpec) -> None:
    args = build_parser(spec).parse_args()
    print(f"[{spec.label}] loading {args.model} (quantize={args.quantize}, model_path={args.model_path},"
          f" loras={args.lora_paths})", flush=True)
    # The MLX thread that loads the model must also run every generation.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    executor.submit(set_cache_limit, args.cache_limit_gb).result()
    model = executor.submit(load_model, spec, args).result()
    print(f"[{spec.label}] model loaded, serving on {args.host}:{args.port}", flush=True)
    executor.submit(log_memory, spec.label).result()  # baseline: the loaded model
    app = create_app(spec, model, executor, args.model, sliders=getattr(args, "sliders", None),
                     after_request=lambda: log_memory(spec.label))
    serve(app, args.host, args.port)
