"""Server of the mlx-audio backend (`mlx_audio_wrapper.py` loads the model).

Endpoints, of which a model serves the one of its task:
  POST /v1/audio/speech          JSON, OpenAI-shaped; voice cloning via `ref_audio` (base64)
  POST /v1/audio/transcriptions  multipart, OpenAI-shaped; `verbose_json` with word timestamps
  POST /v1/audio/separations     multipart; vocals and instrumental, as long as the input
  GET  /                         health

With a family (`audio_families.py`) nothing is silently ignored: unknown fields
and out-of-range values are 400s. Without one, speech and transcriptions behave
like plain mlx-audio models and the family features are refused.

Separations stream progress with ?sse=true (event format of the upscalers):
  progress: {"type":"progress","step":N,"total":N,"percent":N,"eta_seconds":N}
  done:     {"type":"done", ...the response of the plain request}
  error:    {"type":"error","message":"..."}

All model work runs on one dedicated thread.
Runs in the isolated backend env: stdlib, fastapi, numpy.
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import re
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.datastructures import UploadFile

import _audio_io as audio_io
import _melroformer
from _audio_io import InputError
from _wrapper_base import add_health, error_response, log_rejection
from audio_families import FAMILIES, Family

LABEL = "mlx-audio"
_SPEECH_BASE = {"model", "input", "response_format"}
# Without a family: what is passed to the model as is.
_PLAIN_SPEECH = ("voice", "speed", "temperature", "top_p", "top_k", "lang_code", "instruct")
_NEEDS_FAMILY = ("ref_audio", "ref_text", "seed")
_TYPES = {"speech": "tts", "transcription": "stt", "separation": "sts"}
_ENDPOINTS = {
    "speech": "/v1/audio/speech",
    "transcription": "/v1/audio/transcriptions",
    "separation": "/v1/audio/separations",
}
_MAX_REFERENCE_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class Loaded:
    model: str
    task: str  # "speech" | "transcription" | "separation"
    family_name: str | None
    # speech/transcription: an mlx-audio model (`generate`);
    # separation: `separate(chunk) -> vocals`.
    engine: object
    seed: Callable[[int], None] = lambda _: None

    @property
    def family(self) -> Family | None:
        return FAMILIES[self.family_name] if self.family_name else None


class Aborted(Exception):
    pass


class BadResult(RuntimeError):
    pass


@dataclass(frozen=True)
class Speech:
    text: str
    response_format: str
    arguments: dict
    reference: bytes | None
    seed: int | None


def parse_speech(body: object, family_name: str | None) -> Speech:
    if not isinstance(body, dict):
        raise InputError("the body must be a JSON object")
    body = {k: v for k, v in body.items() if v is not None}
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        raise InputError("`input` (the text to speak) is required")
    response_format = body.get("response_format", "mp3")
    if response_format not in audio_io.OUTPUT_FORMATS:
        raise InputError(f"response_format must be one of {', '.join(audio_io.OUTPUT_FORMATS)}")

    if family_name is None:
        refused = [k for k in _NEEDS_FAMILY if k in body]
        if refused:
            raise InputError(f"{', '.join(refused)}: this model has no `audio.family` configured")
        arguments = {"speed": 1.0} | {k: body[k] for k in _PLAIN_SPEECH if k in body}
        return Speech(text, response_format, arguments, None, None)

    family = FAMILIES[family_name]
    allowed = _SPEECH_BASE | set(family.params)
    if family.languages:
        allowed.add("lang_code")
    if family.voice_cloning:
        allowed.add("ref_audio")
    if family.ref_text:
        allowed.add("ref_text")
    if family.seeded:
        allowed.add("seed")
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise InputError(f"{family_name} does not accept: {', '.join(unknown)}")
    if family.max_input_chars and len(text) > family.max_input_chars:
        raise InputError(f"`input` has {len(text)} characters, the limit of this model is"
                         f" {family.max_input_chars}; split the text")

    arguments: dict = {"verbose": False}
    for name, param in family.params.items():
        value = body.get(name, param.default)
        wanted = int if param.type == "integer" else (int, float)
        if isinstance(value, bool) or not isinstance(value, wanted):
            raise InputError(f"{name} must be {'an integer' if param.type == 'integer' else 'a number'}")
        if not param.min <= value <= param.max:
            raise InputError(f"{name} must be between {param.min:g} and {param.max:g}")
        arguments[name] = value

    if "lang_code" in body:
        code = body["lang_code"]
        if code not in family.languages:
            raise InputError(f"lang_code must be one of {', '.join(family.languages)}")
        arguments["lang_code"] = family.language_names.get(code, code)

    reference = None
    if "ref_audio" in body:
        try:
            reference = base64.b64decode(body["ref_audio"], validate=True)
        except (ValueError, TypeError):
            raise InputError("ref_audio must be the base64 of an audio file") from None
        if not reference or len(reference) > _MAX_REFERENCE_BYTES:
            raise InputError("ref_audio is empty or larger than 50 MB")
    elif family.voice_cloning == "required":
        raise InputError(f"{family_name} needs `ref_audio`: a sample of the voice to speak with")
    if "ref_text" in body:
        if reference is None:
            raise InputError("ref_text is the transcript of ref_audio, which is missing")
        if not isinstance(body["ref_text"], str):
            raise InputError("ref_text must be a string")
        arguments["ref_text"] = body["ref_text"]

    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32):
        raise InputError("seed must be an integer from 0 to 4294967295")
    return Speech(text, response_format, arguments, reference, seed)


def speak(loaded: Loaded, request: Speech, check: Callable[[], None]) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        arguments = dict(request.arguments)
        if request.reference is not None:
            upload = Path(tmp) / "upload"
            upload.write_bytes(request.reference)
            info = audio_io.probe(upload, "ref_audio", loaded.family.max_input_seconds)
            # The models read fewer formats than we accept.
            reference = Path(tmp) / "reference.wav"
            reference.write_bytes(
                audio_io.encode(audio_io.decode(upload, info.sample_rate, 1), info.sample_rate, "wav"))
            arguments["ref_audio"] = str(reference)
        check()
        if request.seed is not None:
            loaded.seed(request.seed)
        chunks, rate = [], None
        for result in loaded.engine.generate(request.text, **arguments):
            check()
            chunks.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
            rate = rate or int(result.sample_rate)
    if not chunks:
        raise BadResult("the model returned no audio")
    audio = np.concatenate(chunks)
    if not np.isfinite(audio).all() or not audio.any():
        raise BadResult("the model returned silence or invalid samples: numerical failure, not a result")
    return audio_io.encode(audio[None], rate, request.response_format)


def transcribe_plain(loaded: Loaded, path: Path, language: str | None) -> str:
    result = loaded.engine.generate(str(path), language=language, verbose=False)
    # Whisper returns an object with .text; streaming models return a generator
    if hasattr(result, "text"):
        return result.text.strip()
    return "".join(c if isinstance(c, str) else getattr(c, "text", "") for c in result).strip()


def verbose_transcript(result, seconds: float, words: bool) -> dict:
    """OpenAI's `verbose_json`: segments, and with `words` a flat word list."""
    segments = result.segments or []
    out = {
        "task": "transcribe",
        "language": result.language,
        "duration": round(seconds, 3),
        "text": result.text.strip(),
        "segments": [
            {"id": i, "start": float(s["start"]), "end": float(s["end"]), "text": s["text"]}
            for i, s in enumerate(segments)
        ],
    }
    if words:
        out["words"] = [
            {"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"]),
             "probability": float(w["probability"])}
            for s in segments for w in s.get("words", [])
        ]
    return out


def separate(loaded: Loaded, upload: Path, response_format: str,
             progress: Callable[[int, int], None]) -> dict:
    info = audio_io.probe(upload, "file", loaded.family.max_input_seconds)
    rate = info.sample_rate
    mix = audio_io.decode(upload, rate, 2)
    length = mix.shape[1]
    at_model_rate = audio_io.resample(mix, rate, _melroformer.RATE)
    vocals = _melroformer.overlap_add(at_model_rate, loaded.engine, progress=progress)
    if not np.isfinite(vocals).all():
        raise BadResult("the model returned invalid samples: numerical failure, not a result")
    # Back to the input's rate and length, so both stems line up with the original
    # and add up to it.
    vocals = audio_io.resample(vocals, _melroformer.RATE, rate)[:, :length]
    vocals = np.pad(vocals, ((0, 0), (0, length - vocals.shape[1])))
    stems = {"vocals": vocals, "instrumental": mix - vocals}
    return {
        "created": int(time.time()),
        "sample_rate": rate,
        "duration": round(length / rate, 3),
        "format": response_format,
        "stems": [
            {"name": name, "b64_json": base64.b64encode(
                audio_io.encode(samples, rate, response_format)).decode()}
            for name, samples in stems.items()
        ],
    }


def create_app(loaded: Loaded, executor: concurrent.futures.Executor,
               after_request: Callable[[], None] | None = None) -> FastAPI:
    app = FastAPI()
    health = {"model": loaded.model, "status": "ok", "type": _TYPES[loaded.task]}
    if loaded.family_name:
        health["family"] = loaded.family_name
    add_health(app, lambda: health)

    def _fail(status: int, message: str) -> JSONResponse:
        log_rejection(LABEL, status, message)
        return error_response(status, message)

    def _wrong_task(task: str) -> JSONResponse | None:
        if loaded.task == task:
            return None
        return _fail(400, f"Model {loaded.model!r} does {loaded.task}; use {_ENDPOINTS[loaded.task]}")

    def _status(exc: Exception) -> tuple[int, str]:
        if isinstance(exc, ValueError):  # ours and the model's refusals
            return 400, str(exc)
        traceback.print_exception(exc)
        return 500, f"{loaded.task} failed: {exc}"

    def _guarded(work: Callable):
        started = time.time()
        try:
            result = work()
            print(f"[{LABEL}] {loaded.task} in {time.time() - started:.1f}s", flush=True)
            return result
        finally:
            if after_request is not None:
                try:
                    after_request()
                except Exception:  # diagnostics must not replace the request's outcome
                    traceback.print_exc()

    async def _watch(request: Request, abort: threading.Event, task: asyncio.Future) -> None:
        while not task.done():
            if await request.is_disconnected():
                abort.set()
                return
            await asyncio.sleep(0.3)

    async def _run(request: Request, work: Callable[[Callable[[], None]], Response]) -> Response:
        """Run `work(check)` on the model thread; `check()` raises once the client is gone."""
        abort = threading.Event()

        def check() -> None:
            if abort.is_set():
                raise Aborted()

        def job():
            check()
            return _guarded(lambda: work(check))

        task = asyncio.get_running_loop().run_in_executor(executor, job)
        watcher = asyncio.create_task(_watch(request, abort, task))
        try:
            return await task
        except Aborted:
            return _fail(499, "aborted (client disconnected)")
        except Exception as exc:
            return _fail(*_status(exc))
        finally:
            watcher.cancel()

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        if wrong := _wrong_task("speech"):
            return wrong
        try:
            body = await request.json()
        except ValueError:
            return _fail(400, "the body is not valid JSON")
        try:
            parsed = parse_speech(body, loaded.family_name)
        except InputError as exc:
            return _fail(400, str(exc))
        media_type = audio_io.OUTPUT_FORMATS[parsed.response_format][1]
        return await _run(
            request, lambda check: Response(speak(loaded, parsed, check), media_type=media_type))

    async def _form(request: Request, allowed: set[str]) -> tuple[UploadFile, dict[str, list[str]]]:
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise InputError("`file` (the audio) is required, as multipart/form-data")
        fields: dict[str, list[str]] = {}
        for key, value in form.multi_items():
            if key == "file":
                continue
            if key not in allowed:
                raise InputError(f"unknown field: {key}")
            fields.setdefault(key, []).append(str(value))
        return upload, fields

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        if wrong := _wrong_task("transcription"):
            return wrong
        allowed = {"model", "language", "response_format"}
        if loaded.family:
            allowed |= {"prompt", "timestamp_granularities[]", "timestamp_granularities"}
        try:
            upload, fields = await _form(request, allowed)
            language = fields.get("language", [None])[0] or None
            response_format = fields.get("response_format", ["json"])[0]
            granularities = set(
                fields.get("timestamp_granularities[]", []) + fields.get("timestamp_granularities", []))
            formats = ("json", "text", "verbose_json") if loaded.family else ("json", "text")
            if response_format not in formats:
                raise InputError(f"response_format must be one of {', '.join(formats)}"
                                 + ("" if loaded.family else " (this model has no `audio.family` configured)"))
            if granularities - {"word", "segment"}:
                raise InputError("timestamp_granularities must be word or segment")
            if granularities and response_format != "verbose_json":
                raise InputError("timestamp_granularities needs response_format=verbose_json")
            if loaded.family and language and not re.fullmatch(r"[a-z]{2,3}", language):
                raise InputError("language must be an ISO 639 code such as de or en")
        except InputError as exc:
            return _fail(400, str(exc))
        data = await upload.read()
        suffix = Path(upload.filename or "audio.mp3").suffix or ".mp3"
        prompt = fields.get("prompt", [None])[0]

        def work(check):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"upload{suffix}"
                path.write_bytes(data)
                if not loaded.family:
                    text = transcribe_plain(loaded, path, language)
                else:
                    info = audio_io.probe(path, "file", loaded.family.max_input_seconds)
                    wav = Path(tmp) / "input.wav"
                    wav.write_bytes(audio_io.encode(audio_io.decode(path, 16000, 1), 16000, "wav"))
                    result = loaded.engine.generate(
                        str(wav), language=language, verbose=False, initial_prompt=prompt,
                        word_timestamps="word" in granularities)
                    if response_format == "verbose_json":
                        return JSONResponse(
                            verbose_transcript(result, info.seconds, "word" in granularities))
                    text = result.text.strip()
            if response_format == "text":
                return Response(text, media_type="text/plain")
            return JSONResponse({"text": text})

        return await _run(request, work)

    @app.post("/v1/audio/separations")
    async def separations(request: Request, sse: bool = False):
        if wrong := _wrong_task("separation"):
            return wrong
        try:
            upload, fields = await _form(request, {"model", "response_format"})
            response_format = fields.get("response_format", ["wav"])[0]
            if response_format not in ("wav", "flac"):
                raise InputError("response_format must be wav or flac")
        except InputError as exc:
            return _fail(400, str(exc))
        data = await upload.read()

        def run(progress: Callable[[int, int], None]) -> dict:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "upload"
                path.write_bytes(data)
                return separate(loaded, path, response_format, progress)

        if not sse:
            return await _run(request, lambda check: JSONResponse(run(lambda *_: check())))

        loop = asyncio.get_running_loop()
        abort = threading.Event()
        queue: asyncio.Queue = asyncio.Queue()

        def push(event: dict | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def job() -> dict:
            started = time.time()

            def progress(step: int, total: int) -> None:
                if abort.is_set():
                    raise Aborted()
                push({"type": "progress", "step": step, "total": total,
                      "percent": int(step / total * 100),
                      "eta_seconds": round((time.time() - started) / step * (total - step), 1)})

            try:
                if abort.is_set():
                    raise Aborted()
                return _guarded(lambda: run(progress))
            finally:
                push(None)

        task = loop.run_in_executor(executor, job)
        watcher = asyncio.create_task(_watch(request, abort, task))

        async def events():
            try:
                while (event := await queue.get()) is not None:
                    yield f"data: {json.dumps(event)}\n\n"
                try:
                    done = {"type": "done", **await task}
                except Aborted:
                    done = {"type": "error", "message": "separation aborted"}
                except Exception as exc:
                    status, message = _status(exc)
                    log_rejection(LABEL, status, message)
                    done = {"type": "error", "message": message}
                yield f"data: {json.dumps(done)}\n\n"
            finally:
                # On a disconnect Starlette drops this stream, often before the watcher noticed.
                abort.set()
                watcher.cancel()

        return StreamingResponse(events(), media_type="text/event-stream")

    return app
