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
import secrets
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
from audio_families import FAMILIES, Family, Param

LABEL = "mlx-audio"
_SPEECH_BASE = {"model", "input", "response_format"}
# Without a family: what is passed to the model as is.
_PLAIN_SPEECH = ("voice", "speed", "temperature", "top_p", "top_k", "lang_code", "instruct")
_NEEDS_FAMILY = ("ref_audio", "ref_text", "seed")
_TYPES = {
    "speech": "tts", "transcription": "stt", "separation": "sts", "conversion": "sts", "music": "music",
    "edit": "sts",
}
_ENDPOINTS = {
    "speech": "/v1/audio/speech",
    "transcription": "/v1/audio/transcriptions",
    "separation": "/v1/audio/separations",
    "conversion": "/v1/audio/conversions",
    "music": "/v1/audio/music",
    "edit": "/v1/audio/edits",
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


def check_param(name: str, param: Param, value: object) -> object:
    if param.type == "boolean":
        if not isinstance(value, bool):
            raise InputError(f"{name} must be true or false")
    elif param.type == "enum":
        if value not in param.choices:
            raise InputError(f"{name} must be one of {', '.join(param.choices)}")
    else:
        wanted = int if param.type == "integer" else (int, float)
        if isinstance(value, bool) or not isinstance(value, wanted):
            raise InputError(f"{name} must be {'an integer' if param.type == 'integer' else 'a number'}")
        if not param.min <= value <= param.max:
            raise InputError(f"{name} must be between {param.min:g} and {param.max:g}")
    return value


def check_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise InputError("seed must be an integer from 0 to 4294967295")
    return seed


def from_form(name: str, kind: str, text: str) -> object:
    """A multipart field as the type it stands for."""
    if kind == "boolean":
        if text not in ("true", "false"):
            raise InputError(f"{name} must be true or false")
        return text == "true"
    if kind in ("integer", "number"):
        try:
            value = int(text) if kind == "integer" else float(text)
        except ValueError:
            raise InputError(f"{name} must be {'an integer' if kind == 'integer' else 'a number'}") from None
        return value
    return text


def form_params(
    family: Family, fields: dict[str, list[str]], extra: dict[str, Param] | None = None,
) -> tuple[dict, int]:
    """The model's parameters from form fields, defaults filled in, and the seed
    (a random one if none was sent, so that every result can be repeated)."""
    params = {}
    for name, param in (family.params | (extra or {})).items():
        value = from_form(name, param.type, fields[name][0]) if name in fields else param.default
        params[name] = check_param(name, param, value)
    if "seed" in fields:
        return params, check_seed(from_form("seed", "integer", fields["seed"][0]))
    return params, secrets.randbelow(2**32)


@dataclass(frozen=True)
class Music:
    task: str
    prompt: str
    lyrics: str
    language: str | None
    duration: int | None
    score: str | None
    tracks: tuple[str, ...]
    params: dict
    seed: int


_MUSIC_BASE = {"model", "task", "prompt", "response_format", "seed"}


def parse_music(fields: dict[str, list[str]], has_file: bool, family_name: str) -> Music:
    family = FAMILIES[family_name]
    one = {key: values[0] for key, values in fields.items()}
    name = one.get("task") or ("cover" if has_file else "generate")
    task = family.music.get(name)
    if task is None:
        raise InputError(f"{family_name} does not do task {name!r}; it does {', '.join(family.music)}")

    allowed = _MUSIC_BASE | set(family.params) | set(task.params) | {"lyrics"}
    if family.languages:
        allowed.add("language")
    if task.duration:
        allowed.add("duration")
    if task.score:
        allowed.add("score")
    if task.tracks:
        allowed.add("tracks")
    unknown = sorted(set(one) - allowed)
    if unknown:
        raise InputError(f"task {name!r} of {family_name} does not accept: {', '.join(unknown)}")

    prompt = one.get("prompt", "").strip()
    if not prompt:
        raise InputError("`prompt` (a description of the style) is required")
    lyrics = one.get("lyrics", "").strip()
    if task.lyrics == "required" and not lyrics:
        raise InputError(f"task {name!r} needs `lyrics`")
    for field_name, value, limit in (
        ("prompt", prompt, family.max_prompt_chars), ("lyrics", lyrics, family.max_lyrics_chars),
    ):
        if limit and len(value) > limit:
            raise InputError(f"`{field_name}` has {len(value)} characters, the limit is {limit}")

    score = one.get("score", "").strip() or None
    if task.audio is None and has_file:
        raise InputError(f"task {name!r} takes no `file`")
    if task.audio == "required" and not has_file:
        raise InputError(f"task {name!r} needs `file`, the audio to work on")
    if task.audio == "optional" and has_file == bool(score):
        raise InputError(f"task {name!r} needs either `file` or `score`")

    language = one.get("language") or None
    if language and language not in family.languages:
        raise InputError(f"language must be one of {', '.join(family.languages)}")
    duration = None
    if "duration" in one:
        duration = from_form("duration", "integer", one["duration"])
        if not task.duration[0] <= duration <= task.duration[1]:
            raise InputError(f"duration must be between {task.duration[0]} and {task.duration[1]} seconds")
    tracks = tuple(t.strip() for t in one.get("tracks", "").split(",") if t.strip())
    if set(tracks) - set(task.tracks):
        raise InputError(f"tracks must be a comma separated list of {', '.join(task.tracks)}")
    params, seed = form_params(family, fields, task.params)
    return Music(name, prompt, lyrics, language, duration, score, tracks, params, seed)


# What AuK understands as a change of words (its cookbook).
_REPLACE = {
    "singing": 'Change "{old}" to "{new}" in the vocal recording.',
    "speech": "Replace '{old}' with '{new}'.",
}


@dataclass(frozen=True)
class Edit:
    instruction: str
    duration: float | None  # of the result; None: that of the input
    params: dict
    seed: int


def parse_edit(fields: dict[str, list[str]], family_name: str) -> Edit:
    one = {key: values[0].strip() for key, values in fields.items()}
    params, seed = form_params(FAMILIES[family_name], fields)
    old, new, instruction = one.get("old_text"), one.get("new_text"), one.get("instruction")
    if instruction and not (old or new):
        pass
    elif old and new and not instruction:
        instruction = _REPLACE[params["mode"]].format(old=old, new=new)
    else:
        raise InputError("send either `old_text` and `new_text`, or `instruction`")
    if len(instruction) > 1000:
        raise InputError("the instruction is longer than 1000 characters")
    duration = None
    if "duration" in one:
        duration = from_form("duration", "number", one["duration"])
        if not 1 <= duration <= 20:
            raise InputError("duration must be between 1 and 20 seconds")
    return Edit(instruction, duration, params, seed)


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

    arguments: dict = {"verbose": False, **family.fixed_args}
    for name, param in family.params.items():
        arguments[name] = check_param(name, param, body.get(name, param.default))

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
    if seed is not None:
        check_seed(seed)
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
    vocals = fit(vocals, _melroformer.RATE, rate, length)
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


def fit(samples: np.ndarray, rate: int, target_rate: int, length: int) -> np.ndarray:
    """At `target_rate` and exactly `length` samples: the grid of the input."""
    samples = audio_io.resample(samples, rate, target_rate)[:, :length]
    return np.pad(samples, ((0, 0), (0, length - samples.shape[1])))


def audio_result(samples: np.ndarray, rate: int, response_format: str, **extra) -> dict:
    """The response of an endpoint that creates one piece of audio."""
    if not np.isfinite(samples).all() or not samples.any():
        raise BadResult("the model returned silence or invalid samples: numerical failure, not a result")
    return {
        "created": int(time.time()),
        "sample_rate": rate,
        "duration": round(samples.shape[1] / rate, 3),
        "format": response_format,
        "b64_json": base64.b64encode(audio_io.encode(samples, rate, response_format)).decode(),
        **extra,
    }


def convert(loaded: Loaded, source: Path, reference: Path, params: dict, seed: int,
            response_format: str, progress: Callable[[int, int], None]) -> dict:
    """The source in the reference's voice, on the source's sample grid."""
    info = audio_io.probe(source, "file", loaded.family.max_input_seconds)
    audio_io.probe(reference, "reference", loaded.family.max_reference_seconds)
    length = audio_io.decode(source, info.sample_rate, 1).shape[1]
    # engine.convert(source, reference, params, seed, progress) -> (samples, rate)
    samples, rate = loaded.engine.convert(source, reference, params, seed, progress)
    return audio_result(
        fit(samples, rate, info.sample_rate, length), info.sample_rate, response_format, seed=seed)


def make_music(loaded: Loaded, request: Music, source: Path | None, response_format: str,
               progress: Callable[[int, int], None]) -> dict:
    family = loaded.family
    info = None
    if source is not None:
        info = audio_io.probe(source, "file", family.max_input_seconds)
        if family.min_input_seconds and info.seconds < family.min_input_seconds:
            raise InputError(f"`file` must be at least {family.min_input_seconds} seconds long")
        # The engines read fewer formats than we accept.
        wav = source.with_suffix(".wav")
        wav.write_bytes(audio_io.encode(audio_io.decode(source, 48000, 2), 48000, "wav"))
    # engine.music(request, source_wav | None, progress) -> (samples, rate, extra)
    samples, rate, extra = loaded.engine.music(request, wav if info else None, progress)
    if family.music[request.task].aligned:
        length = audio_io.decode(source, info.sample_rate, 1).shape[1]
        samples, rate = fit(samples, rate, info.sample_rate, length), info.sample_rate
    return audio_result(samples, rate, response_format, seed=request.seed, task=request.task, **extra)


def edit(loaded: Loaded, request: Edit, source: Path, response_format: str,
         progress: Callable[[int, int], None]) -> dict:
    """The edited recording; as long as the input unless `duration` says otherwise."""
    info = audio_io.probe(source, "file", loaded.family.max_input_seconds)
    mono = audio_io.decode(source, info.sample_rate, 1)
    seconds = request.duration or mono.shape[1] / info.sample_rate
    wav = source.with_suffix(".wav")
    wav.write_bytes(audio_io.encode(mono, info.sample_rate, "wav"))
    # engine.edit(source_wav, request, seconds, progress) -> (samples, rate)
    samples, rate = loaded.engine.edit(wav, request, seconds, progress)
    length = mono.shape[1] if request.duration is None else round(seconds * info.sample_rate)
    return audio_result(
        fit(samples, rate, info.sample_rate, length), info.sample_rate, response_format,
        seed=request.seed, instruction=request.instruction)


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

    async def _form(
        request: Request, allowed: set[str], files: dict[str, bool] | None = None,
    ) -> tuple[dict[str, bytes], dict[str, list[str]], str]:
        """(uploads, other fields, file name of the first upload) of a multipart
        request. `files` maps each upload field to whether it is required."""
        files = {"file": True} if files is None else files
        form = await request.form()
        uploads: dict[str, bytes] = {}
        fields: dict[str, list[str]] = {}
        filename = ""
        for key, value in form.multi_items():
            if key in files:
                if not isinstance(value, UploadFile) or key in uploads:
                    raise InputError(f"`{key}` must be one file")
                uploads[key] = await value.read()
                filename = filename or value.filename or ""
            elif key not in allowed:
                raise InputError(f"unknown field: {key}")
            else:
                fields.setdefault(key, []).append(str(value))
        for key, required in files.items():
            if required and key not in uploads:
                raise InputError(f"`{key}` (an audio file) is required, as multipart/form-data")
        return uploads, fields, filename

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        if wrong := _wrong_task("transcription"):
            return wrong
        allowed = {"model", "language", "response_format"}
        if loaded.family:
            allowed |= {"prompt", "timestamp_granularities[]", "timestamp_granularities"}
        try:
            uploads, fields, filename = await _form(request, allowed)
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
        data = uploads["file"]
        suffix = Path(filename or "audio.mp3").suffix or ".mp3"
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

    async def _deliver(request: Request, sse: bool, uploads: dict[str, bytes],
                       work: Callable[[dict[str, Path], Callable[[int, int], None]], dict]):
        """Run a long job: `work(files, progress) -> response`, plain or as an
        event stream. `progress(step, total)` raises once the client is gone."""

        def run(progress: Callable[[int, int], None]) -> dict:
            with tempfile.TemporaryDirectory() as tmp:
                files = {}
                for name, data in uploads.items():
                    files[name] = Path(tmp) / name
                    files[name].write_bytes(data)
                return work(files, progress)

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
                      "eta_seconds": round((time.time() - started) / max(step, 1) * (total - step), 1)})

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
                    done = {"type": "error", "message": "aborted"}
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

    def _output_format(fields: dict[str, list[str]]) -> str:
        response_format = fields.get("response_format", ["wav"])[0]
        if response_format not in ("wav", "flac"):
            raise InputError("response_format must be wav or flac")
        return response_format

    @app.post("/v1/audio/separations")
    async def separations(request: Request, sse: bool = False):
        if wrong := _wrong_task("separation"):
            return wrong
        try:
            uploads, fields, _ = await _form(request, {"model", "response_format"})
            response_format = _output_format(fields)
        except InputError as exc:
            return _fail(400, str(exc))
        return await _deliver(
            request, sse, uploads,
            lambda files, progress: separate(loaded, files["file"], response_format, progress))

    @app.post("/v1/audio/conversions")
    async def conversions(request: Request, sse: bool = False):
        if wrong := _wrong_task("conversion"):
            return wrong
        family = loaded.family
        try:
            uploads, fields, _ = await _form(
                request, {"model", "response_format", "seed", *family.params},
                {"file": True, "reference": True})
            response_format = _output_format(fields)
            params, seed = form_params(family, fields)
        except InputError as exc:
            return _fail(400, str(exc))
        return await _deliver(
            request, sse, uploads,
            lambda files, progress: convert(
                loaded, files["file"], files["reference"], params, seed, response_format, progress))

    @app.post("/v1/audio/music")
    async def music(request: Request, sse: bool = False):
        if wrong := _wrong_task("music"):
            return wrong
        family = loaded.family
        allowed = {*_MUSIC_BASE, "lyrics", "language", "duration", "score", "tracks", *family.params}
        for task in family.music.values():
            allowed |= set(task.params)
        try:
            uploads, fields, _ = await _form(request, allowed, {"file": False})
            response_format = _output_format(fields)
            parsed = parse_music(fields, "file" in uploads, loaded.family_name)
        except InputError as exc:
            return _fail(400, str(exc))
        return await _deliver(
            request, sse, uploads,
            lambda files, progress: make_music(
                loaded, parsed, files.get("file"), response_format, progress))

    @app.post("/v1/audio/scores")
    async def scores(request: Request, sse: bool = False):
        if not (loaded.family and loaded.family.scores):
            return _fail(400, f"Model {loaded.model!r} does not transcribe melodies")
        try:
            uploads, _, _ = await _form(request, {"model"})
        except InputError as exc:
            return _fail(400, str(exc))

        def work(files: dict[str, Path], progress: Callable[[int, int], None]) -> dict:
            audio_io.probe(files["file"], "file", loaded.family.max_input_seconds)
            wav = files["file"].with_suffix(".wav")
            wav.write_bytes(audio_io.encode(audio_io.decode(files["file"], 48000, 2), 48000, "wav"))
            # engine.score(source_wav, progress) -> ABC notation
            return {"created": int(time.time()), "score": loaded.engine.score(wav, progress)}

        return await _deliver(request, sse, uploads, work)

    @app.post("/v1/audio/edits")
    async def edits(request: Request, sse: bool = False):
        if wrong := _wrong_task("edit"):
            return wrong
        try:
            uploads, fields, _ = await _form(request, {
                "model", "response_format", "seed", "old_text", "new_text", "instruction", "duration",
                *loaded.family.params})
            response_format = _output_format(fields)
            parsed = parse_edit(fields, loaded.family_name)
        except InputError as exc:
            return _fail(400, str(exc))
        return await _deliver(
            request, sse, uploads,
            lambda files, progress: edit(loaded, parsed, files["file"], response_format, progress))

    return app
