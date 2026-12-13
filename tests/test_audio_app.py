"""The audio server (with fake models), its config block and /v1/models.

No mlx, no weights; needs ffmpeg. Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_audio_app.py -v
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _audio_app as app_core  # noqa: E402
import _audio_io  # noqa: E402
from audio_families import FAMILIES, describe  # noqa: E402

from mlx_server.config import ModelConfig, ServerConfig  # noqa: E402


def tone(seconds=1.0, rate=48000, channels=2, frequency=440) -> np.ndarray:
    t = np.arange(round(seconds * rate)) / rate
    return np.tile(0.5 * np.sin(2 * np.pi * frequency * t), (channels, 1)).astype(np.float32)


def wav_bytes(seconds=1.0, rate=48000, channels=2) -> bytes:
    return _audio_io.encode(tone(seconds, rate, channels), rate, "wav")


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768
        return samples.reshape(-1, f.getnchannels()).T, f.getframerate()


class FakeTts:
    def __init__(self, silent=False, error=None):
        self.calls: list[dict] = []
        self.silent = silent
        self.error = error

    def generate(self, text, **arguments):
        call = {"text": text, **arguments}
        if "ref_audio" in arguments:
            # The file only exists during the call.
            call["reference"] = read_wav(Path(arguments["ref_audio"]).read_bytes())
        self.calls.append(call)
        if self.error:
            raise self.error
        for _ in range(2):
            audio = np.zeros(2400) if self.silent else tone(0.1, 24000, 1)[0]
            yield SimpleNamespace(audio=audio, sample_rate=24000)


class FakeStt:
    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, path, **arguments):
        self.calls.append(arguments)
        words = [
            {"word": " Hallo", "start": np.float64(0.0), "end": 0.4, "probability": np.float32(0.9)},
            {"word": " Welt", "start": 0.4, "end": 0.9, "probability": 0.8},
        ]
        segment = {"start": 0.0, "end": 0.9, "text": " Hallo Welt"}
        if arguments.get("word_timestamps"):
            segment["words"] = words
        return SimpleNamespace(text=" Hallo Welt", segments=[segment], language="de")


def quarter(chunk):
    """A "separator" whose vocals are a quarter of the mix."""
    return chunk * 0.25


def client(task, family, engine, seeds=None) -> TestClient:
    loaded = app_core.Loaded(
        "org/model", task, family, engine,
        seed=(seeds.append if seeds is not None else lambda _: None))
    return TestClient(app_core.create_app(loaded, concurrent.futures.ThreadPoolExecutor(1)))


def speak(c, **body):
    return c.post("/v1/audio/speech", json={"model": "m", "input": "Hallo Welt", **body})


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# ── speech ───────────────────────────────────────────────────────────────────

def test_voice_cloning_reaches_the_model():
    engine, seeds = FakeTts(), []
    c = client("speech", "qwen3-tts", engine, seeds)

    r = speak(c, ref_audio=b64(wav_bytes(2.0)), ref_text="Das bin ich.", lang_code="de",
              seed=7, temperature=0.5, response_format="wav")

    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    audio, rate = read_wav(r.content)
    assert rate == 24000 and audio.shape == (1, 4800)  # both segments, joined
    call = engine.calls[0]
    assert call["text"] == "Hallo Welt"
    assert call["lang_code"] == "german"  # Qwen takes names, the API takes codes
    assert call["ref_text"] == "Das bin ich."
    assert call["temperature"] == 0.5
    assert call["top_k"] == 50  # the default /v1/models announces
    reference, reference_rate = call["reference"]
    assert reference.shape == (1, 96000) and reference_rate == 48000
    assert seeds == [7]


def test_higgs_passes_control_tokens_and_its_fixed_limit():
    engine = FakeTts()
    text = "<|emotion:fear|> Hallo Welt <|prosody:speed_slow|>"
    r = speak(client("speech", "higgs-tts-3", engine), input=text, top_k=10)

    assert r.status_code == 200, r.text
    call = engine.calls[0]
    assert call["text"] == text  # unchanged
    assert call["max_new_tokens"] == 2048 and call["top_k"] == 10 and call["temperature"] == 0.8
    assert "lang_code" not in call  # the model hears the language in the text


def test_higgs_has_no_language_field_and_a_text_limit():
    engine = FakeTts()
    c = client("speech", "higgs-tts-3", engine)
    assert speak(c, lang_code="de").status_code == 400
    assert speak(c, input="a" * 801).status_code == 400
    assert engine.calls == []


def test_chatterbox_default_repetition_penalty_is_the_engines():
    engine = FakeTts()
    speak(client("speech", "chatterbox", engine), ref_audio=b64(wav_bytes()))
    assert engine.calls[0]["repetition_penalty"] == 1.2


def test_chatterbox_takes_language_codes():
    engine = FakeTts()
    r = speak(client("speech", "chatterbox", engine), ref_audio=b64(wav_bytes()), lang_code="de")

    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/mpeg"
    assert engine.calls[0]["lang_code"] == "de"
    assert engine.calls[0]["exaggeration"] == 0.5


@pytest.mark.parametrize("response_format, magic", [
    ("wav", b"RIFF"), ("flac", b"fLaC"), ("mp3", b""), ("opus", b"OggS"), ("pcm", b""),
])
def test_every_output_format_encodes(response_format, magic):
    r = speak(client("speech", "qwen3-tts", FakeTts()), response_format=response_format)

    assert r.status_code == 200, r.text
    assert r.content.startswith(magic) and len(r.content) > 100


@pytest.mark.parametrize("family, body, message", [
    ("qwen3-tts", {"input": " "}, "input"),
    ("qwen3-tts", {"speed": 1.5}, "does not accept: speed"),
    ("qwen3-tts", {"voice": "alloy"}, "does not accept: voice"),
    ("voxcpm2", {"ref_text": "x"}, "does not accept: ref_text"),
    ("voxcpm2", {"lang_code": "de"}, "does not accept: lang_code"),
    ("qwen3-tts", {"lang_code": "nl"}, "lang_code must be one of"),
    ("qwen3-tts", {"temperature": 5}, "temperature must be between"),
    ("qwen3-tts", {"temperature": "0.5"}, "temperature must be a number"),
    ("qwen3-tts", {"top_k": 2.5}, "top_k must be an integer"),
    ("qwen3-tts", {"seed": -1}, "seed"),
    ("qwen3-tts", {"ref_text": "x"}, "ref_audio, which is missing"),
    ("qwen3-tts", {"ref_audio": "not base64!"}, "base64"),
    ("qwen3-tts", {"ref_audio": b64(b"not audio")}, "not a readable audio file"),
    ("qwen3-tts", {"response_format": "aiff"}, "response_format"),
    ("chatterbox", {}, "needs `ref_audio`"),
    ("chatterbox", {"input": "a" * 501}, "split the text"),
])
def test_speech_rejections(family, body, message):
    engine = FakeTts()
    r = speak(client("speech", family, engine), **body)

    assert r.status_code == 400, r.text
    assert message in r.json()["error"]["message"]
    assert engine.calls == []


def test_a_reference_that_is_too_long_is_refused():
    r = speak(client("speech", "qwen3-tts", FakeTts()), ref_audio=b64(wav_bytes(61, 8000, 1)))

    assert r.status_code == 400
    assert "limit of this model is 60s" in r.json()["error"]["message"]


def test_without_a_family_speech_works_as_before():
    engine = FakeTts()
    c = client("speech", None, engine)

    r = speak(c, voice="af_heart", something_unknown=1)

    assert r.status_code == 200, r.text
    assert engine.calls[0] == {"text": "Hallo Welt", "voice": "af_heart", "speed": 1.0}


def test_without_a_family_cloning_is_refused_not_ignored():
    r = speak(client("speech", None, FakeTts()), ref_audio=b64(wav_bytes()))

    assert r.status_code == 400
    assert "audio.family" in r.json()["error"]["message"]


@pytest.mark.parametrize("engine", [FakeTts(silent=True), FakeTts(error=RuntimeError("boom"))])
def test_a_broken_result_is_a_server_error(engine):
    r = speak(client("speech", "qwen3-tts", engine))

    assert r.status_code == 500
    assert r.json()["error"]["type"] == "server_error"


# ── transcription ────────────────────────────────────────────────────────────

def transcribe(c, data=None, audio=None):
    return c.post("/v1/audio/transcriptions", data={"model": "m", **(data or {})},
                  files={"file": ("a.wav", audio or wav_bytes())})


def test_word_timestamps():
    engine = FakeStt()
    r = transcribe(client("transcription", "whisper", engine), {
        "response_format": "verbose_json", "timestamp_granularities[]": "word",
        "language": "de", "prompt": "Namen: Ten",
    })

    assert r.status_code == 200, r.text
    out = r.json()
    assert out["text"] == "Hallo Welt" and out["language"] == "de"
    assert out["duration"] == pytest.approx(1.0, abs=0.01)
    assert out["segments"] == [{"id": 0, "start": 0.0, "end": 0.9, "text": " Hallo Welt"}]
    assert [w["word"] for w in out["words"]] == ["Hallo", "Welt"]
    assert engine.calls[0]["word_timestamps"] is True
    assert engine.calls[0]["initial_prompt"] == "Namen: Ten"


def test_segments_only_by_default():
    out = transcribe(client("transcription", "whisper", FakeStt()),
                     {"response_format": "verbose_json"}).json()

    assert "words" not in out and len(out["segments"]) == 1


@pytest.mark.parametrize("family", ["whisper", None])
def test_plain_transcription(family):
    r = transcribe(client("transcription", family, FakeStt()))

    assert r.json() == {"text": "Hallo Welt"}


@pytest.mark.parametrize("family, data, message", [
    ("whisper", {"timestamp_granularities[]": "word"}, "needs response_format=verbose_json"),
    ("whisper", {"response_format": "verbose_json", "timestamp_granularities[]": "letter"}, "word or segment"),
    ("whisper", {"response_format": "srt"}, "response_format"),
    ("whisper", {"temperature": "0"}, "unknown field: temperature"),
    ("whisper", {"language": "German"}, "ISO 639"),
    (None, {"response_format": "verbose_json"}, "audio.family"),
])
def test_transcription_rejections(family, data, message):
    r = transcribe(client("transcription", family, FakeStt()), data)

    assert r.status_code == 400, r.text
    assert message in r.json()["error"]["message"]


def test_transcription_needs_audio():
    c = client("transcription", "whisper", FakeStt())

    assert c.post("/v1/audio/transcriptions", data={"model": "m"}).status_code == 400
    assert transcribe(c, audio=b"nope").status_code == 400


# ── separation ───────────────────────────────────────────────────────────────

def separate(c, audio, query="", data=None):
    return c.post(f"/v1/audio/separations{query}", data={"model": "m", **(data or {})},
                  files={"file": ("song.wav", audio)})


@pytest.mark.parametrize("rate, channels", [(48000, 2), (44100, 2), (22050, 1)])
def test_stems_line_up_with_the_input_and_add_up_to_it(rate, channels):
    mix = tone(1.2345, rate, channels)
    upload = _audio_io.encode(mix, rate, "wav")

    r = separate(client("separation", "mel-roformer", quarter), upload)

    assert r.status_code == 200, r.text
    out = r.json()
    assert out["sample_rate"] == rate and out["format"] == "wav"
    stems = {s["name"]: read_wav(base64.b64decode(s["b64_json"])) for s in out["stems"]}
    assert list(stems) == ["vocals", "instrumental"]
    for audio, stem_rate in stems.values():
        assert stem_rate == rate and audio.shape == (2, mix.shape[1])
    if channels == 2:  # a mono input is upmixed by ffmpeg, at its own level
        original, _ = read_wav(upload)
        total = stems["vocals"][0] + stems["instrumental"][0]
        np.testing.assert_allclose(total, original, atol=1e-3)
        np.testing.assert_allclose(stems["vocals"][0], original * 0.25, atol=0.01)


def test_separation_progress_stream():
    r = separate(client("separation", "mel-roformer", quarter), wav_bytes(), "?sse=true",
                 {"response_format": "flac"})

    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert [e["type"] for e in events[:-1]] == ["progress"] * (len(events) - 1)
    assert events[-2]["percent"] == 100
    assert events[-1]["type"] == "done"
    assert base64.b64decode(events[-1]["stems"][0]["b64_json"])[:4] == b"fLaC"


def test_separation_errors_arrive_in_the_stream():
    def broken(chunk):
        raise RuntimeError("boom")

    r = separate(client("separation", "mel-roformer", broken), wav_bytes(), "?sse=true")

    assert '"type": "error"' in r.text and "boom" in r.text


@pytest.mark.parametrize("data, message", [
    ({"response_format": "mp3"}, "wav or flac"),
    ({"stems": "drums"}, "unknown field: stems"),
])
def test_separation_rejections(data, message):
    r = separate(client("separation", "mel-roformer", quarter), wav_bytes(), data=data)

    assert r.status_code == 400
    assert message in r.json()["error"]["message"]


def test_a_playlist_is_not_audio():
    playlist = b"#EXTM3U\n#EXTINF:1,\n/etc/passwd\n"

    r = separate(client("separation", "mel-roformer", quarter), playlist)

    assert r.status_code == 400


# ── tasks, config, discovery ─────────────────────────────────────────────────

def test_a_model_serves_only_its_task():
    c = client("separation", "mel-roformer", quarter)

    r = speak(c)

    assert r.status_code == 400
    assert "/v1/audio/separations" in r.json()["error"]["message"]
    assert c.get("/").json()["family"] == "mel-roformer"


def test_the_family_becomes_a_wrapper_flag():
    model = ModelConfig(name="t", source="org/m", backend="mlx-audio", audio={"family": "chatterbox"})
    plain = ModelConfig(name="k", source="org/k", backend="mlx-audio")
    backend = model.resolve_backend()

    assert backend.extra_flags(model) == ["--family", "chatterbox"]
    assert backend.extra_flags(plain) == []


@pytest.mark.parametrize("backend, audio", [
    ("mlx-audio", {"family": "nope"}),
    ("mlx-audio", {"family": "whisper", "extra": 1}),
    ("mlx-lm", {"family": "whisper"}),
])
def test_bad_audio_blocks_fail_at_load(backend, audio):
    with pytest.raises(ValidationError):
        ModelConfig(name="x", source="org/x", backend=backend, audio=audio)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_family_describes_itself(family):
    out = describe(family)

    assert out["task"] in ("speech", "transcription", "separation", "conversion", "music", "edit")
    json.dumps(out)
    for name, param in out.get("params", {}).items():
        if "min" in param:
            assert param["min"] <= param["default"] <= param["max"], name


def test_models_list_carries_the_audio_block(monkeypatch):
    from mlx_server import router

    cfg = ServerConfig(models=[
        ModelConfig(name="clone", source="org/c", backend="mlx-audio", audio={"family": "qwen3-tts"}),
        ModelConfig(name="plain", source="org/p", backend="mlx-audio"),
    ])
    monkeypatch.setattr(router, "_config", lambda: cfg)

    data = {m["id"]: m for m in TestClient(router.app).get("/v1/models").json()["data"]}

    assert data["clone"]["audio"]["voice_cloning"] == "optional"
    assert "ref_text" in data["clone"]["audio"] and "audio" not in data["plain"]


# ── through the router ───────────────────────────────────────────────────────

class _Memory:
    before_stop = None

    async def ensure_model_ready(self, name): ...

    def mark_busy(self, name): ...

    def mark_idle(self, name): ...


def routed(monkeypatch, task, family, engine) -> TestClient:
    """The router in front of the audio app, without processes or sockets."""
    from mlx_server import router

    backend = client(task, family, engine).app
    cfg = ServerConfig(models=[
        ModelConfig(name="alias", source="org/model", backend="mlx-audio", audio={"family": family})])
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", _Memory())
    real = httpx.AsyncClient
    monkeypatch.setattr(
        router.httpx, "AsyncClient",
        lambda *a, **k: real(transport=httpx.ASGITransport(app=backend), **k))
    return TestClient(router.app)


def test_the_router_adds_nothing_the_strict_server_would_refuse(monkeypatch):
    c = routed(monkeypatch, "speech", "qwen3-tts", FakeTts())

    r = c.post("/v1/audio/speech", json={"model": "alias", "input": "Hallo", "lang_code": "de"})

    assert r.status_code == 200, r.text


@pytest.mark.parametrize("query", ["", "?sse=true"])
def test_separations_pass_the_router(monkeypatch, query):
    c = routed(monkeypatch, "separation", "mel-roformer", quarter)

    r = c.post(f"/v1/audio/separations{query}", data={"model": "alias"},
               files={"file": ("song.wav", wav_bytes())})

    assert r.status_code == 200, r.text
    assert '"instrumental"' in r.text


# ── voice conversion ─────────────────────────────────────────────────────────

class FakeConverter:
    """Returns the source at another rate and a little short, like a real model."""

    def __init__(self):
        self.calls: list[dict] = []

    def convert(self, source, reference, params, seed, progress):
        self.calls.append({"params": params, "seed": seed})
        progress(1, 1)
        audio = _audio_io.decode(source, 44100, 1)
        return audio[:, :-100], 44100


def conversion(c, data=None, source=None, reference=None, query=""):
    files = {"file": ("song.wav", source or wav_bytes(1.2345)),
             "reference": ("voice.wav", reference or wav_bytes(2.0))}
    return c.post(f"/v1/audio/conversions{query}", data={"model": "m", **(data or {})}, files=files)


def test_conversion_keeps_the_sample_grid_of_the_source():
    engine = FakeConverter()
    source = wav_bytes(1.2345, 48000)

    r = conversion(client("conversion", "seed-vc", engine),
                   {"steps": "12", "auto_pitch": "true", "semitone_shift": "-3", "seed": "5"}, source)

    assert r.status_code == 200, r.text
    out = r.json()
    assert out["sample_rate"] == 48000 and out["seed"] == 5
    audio, rate = read_wav(base64.b64decode(out["b64_json"]))
    assert audio.shape[1] == read_wav(source)[0].shape[1]
    assert engine.calls[0] == {
        "params": {"steps": 12, "cfg_rate": 0.7, "semitone_shift": -3, "auto_pitch": True}, "seed": 5}


def test_a_missing_seed_is_drawn_and_reported():
    engine = FakeConverter()

    out = conversion(client("conversion", "seed-vc", engine)).json()

    assert out["seed"] == engine.calls[0]["seed"]


@pytest.mark.parametrize("data, message", [
    ({"steps": "1000"}, "steps must be between"),
    ({"steps": "many"}, "steps must be an integer"),
    ({"auto_pitch": "yes"}, "auto_pitch must be true or false"),
    ({"temperature": "1"}, "unknown field: temperature"),
    ({"response_format": "mp3"}, "wav or flac"),
])
def test_conversion_rejections(data, message):
    engine = FakeConverter()

    r = conversion(client("conversion", "seed-vc", engine), data)

    assert r.status_code == 400, r.text
    assert message in r.json()["error"]["message"] and engine.calls == []


def test_conversion_needs_both_files_and_a_short_reference():
    c = client("conversion", "seed-vc", FakeConverter())

    only_source = c.post("/v1/audio/conversions", data={"model": "m"},
                         files={"file": ("a.wav", wav_bytes())})
    too_long = conversion(c, reference=wav_bytes(26, 8000, 1))

    assert only_source.status_code == 400 and "`reference`" in only_source.text
    assert too_long.status_code == 400 and "25s" in too_long.text


def test_new_engines_need_their_family():
    with pytest.raises(ValidationError):
        ModelConfig(name="v", source="Plachta/Seed-VC", backend="seed-vc")
    with pytest.raises(ValidationError):
        ModelConfig(name="v", source="x", backend="seed-vc", audio={"family": "whisper"})
    model = ModelConfig(name="v", source="x", backend="seed-vc", audio={"family": "seed-vc"})
    flags = model.resolve_backend().extra_flags(model)
    assert flags[:2] == ["--family", "seed-vc"] and flags[2] == "--source"


# ── music ────────────────────────────────────────────────────────────────────

class FakeComposer:
    def __init__(self):
        self.calls: list = []

    def music(self, request, source, progress):
        self.calls.append((request, None if source is None else read_wav(source.read_bytes())))
        progress(1, 2)
        return tone(2.0, 48000), 48000, {}


def music(c, data, audio=None, query=""):
    files = {"file": ("a.wav", audio)} if audio else {}
    # A multipart body also without a file, like `curl -F`.
    files |= {key: (None, str(value)) for key, value in {"model": "m", **data}.items()}
    return c.post(f"/v1/audio/music{query}", files=files)


def test_generating_a_song():
    engine = FakeComposer()

    r = music(client("music", "ace-step", engine),
              {"prompt": "German pop", "lyrics": "[verse]\nHallo", "language": "de", "duration": "30",
               "steps": "20", "seed": "3"})

    assert r.status_code == 200, r.text
    out = r.json()
    assert out["task"] == "generate" and out["seed"] == 3 and out["duration"] == pytest.approx(2.0)
    request, source = engine.calls[0]
    assert source is None and request.language == "de" and request.duration == 30
    assert request.params == {"steps": 20, "guidance": 7.0, "shift": 3.0}


def test_a_file_makes_it_a_cover():
    engine = FakeComposer()

    r = music(client("music", "ace-step", engine), {"prompt": "operetta"}, wav_bytes(7, 44100))

    assert r.status_code == 200, r.text
    request, (source, rate) = engine.calls[0]
    assert request.task == "cover" and request.params["audio_cover_strength"] == 0.4
    assert rate == 48000 and source.shape[0] == 2


def test_completion_lines_up_with_the_recording():
    r = music(client("music", "ace-step-base", FakeComposer()),
              {"prompt": "band", "task": "complete", "tracks": "drums, bass"}, wav_bytes(7.5, 44100))

    audio, rate = read_wav(base64.b64decode(r.json()["b64_json"]))
    assert rate == 44100 and audio.shape[1] == round(7.5 * 44100)


@pytest.mark.parametrize("data, with_file, message", [
    ({}, False, "`prompt`"),
    ({"prompt": "x" * 513}, False, "limit is 512"),
    ({"prompt": "x", "task": "complete"}, True, "does not do task"),
    ({"prompt": "x", "task": "cover"}, False, "needs `file`"),
    ({"prompt": "x", "task": "generate"}, True, "takes no `file`"),
    ({"prompt": "x", "audio_cover_strength": "0.5"}, False, "does not accept: audio_cover_strength"),
    ({"prompt": "x", "duration": "30"}, True, "does not accept: duration"),
    ({"prompt": "x", "duration": "5"}, False, "between 10 and 600"),
    ({"prompt": "x", "language": "xx"}, False, "language must be one of"),
    ({"prompt": "x", "cot": "full"}, False, "unknown field: cot"),
])
def test_music_rejections(data, with_file, message):
    engine = FakeComposer()

    r = music(client("music", "ace-step", engine), data, wav_bytes(7) if with_file else None)

    assert r.status_code == 400, r.text
    assert message in r.json()["error"]["message"] and engine.calls == []


def test_a_source_that_is_too_short_is_refused():
    r = music(client("music", "ace-step", FakeComposer()), {"prompt": "x"}, wav_bytes(3))

    assert r.status_code == 400 and "at least 6 seconds" in r.text


# ── melody scores ────────────────────────────────────────────────────────────

class FakeYue(FakeComposer):
    def score(self, source, progress):
        progress(1, 1)
        return "X:1\nK:C\nCDEF|"


def test_melody_transcription():
    r = client("music", "yue2", FakeYue()).post(
        "/v1/audio/scores", data={"model": "m"}, files={"file": ("a.wav", wav_bytes())})

    assert r.status_code == 200, r.text
    assert r.json()["score"].startswith("X:1")


def test_only_models_that_can_transcribe_melodies_do():
    r = client("music", "ace-step", FakeComposer()).post(
        "/v1/audio/scores", data={"model": "m"}, files={"file": ("a.wav", wav_bytes())})

    assert r.status_code == 400


def test_a_cover_from_a_score_needs_no_audio():
    engine = FakeYue()

    r = music(client("music", "yue2", engine),
              {"task": "cover", "prompt": "jazz", "lyrics": "la", "score": "X:1\nK:C\nC|"})

    assert r.status_code == 200, r.text
    request, source = engine.calls[0]
    assert source is None and request.score.startswith("X:1") and request.params["cot"] == "melody"


@pytest.mark.parametrize("data, with_file, message", [
    ({"task": "cover", "prompt": "x", "lyrics": "la"}, False, "either `file` or `score`"),
    ({"task": "cover", "prompt": "x", "lyrics": "la", "score": "X:1"}, True, "either `file` or `score`"),
    ({"task": "cover", "prompt": "x"}, True, "needs `lyrics`"),
    ({"task": "cover", "prompt": "x", "lyrics": "la", "cot": "off"}, True, "cot must be one of"),
    ({"prompt": "x", "language": "de"}, False, "does not accept: language"),
])
def test_yue_rejections(data, with_file, message):
    r = music(client("music", "yue2", FakeYue()), data, wav_bytes(7) if with_file else None)

    assert r.status_code == 400, r.text
    assert message in r.json()["error"]["message"]


# ── editing ──────────────────────────────────────────────────────────────────

class FakeEditor:
    def __init__(self):
        self.calls: list = []

    def edit(self, source, request, seconds, progress):
        self.calls.append((request, seconds))
        return tone(seconds + 0.013, 24000, 1), 24000  # the model rounds up


def edit_request(c, data, audio=None):
    return c.post("/v1/audio/edits", data={"model": "m", **data},
                  files={"file": ("a.wav", audio or wav_bytes(3.21, 44100))})


def test_changing_words_keeps_the_length():
    engine = FakeEditor()

    r = edit_request(client("edit", "auk", engine), {"old_text": "sieben", "new_text": "neun"})

    assert r.status_code == 200, r.text
    audio, rate = read_wav(base64.b64decode(r.json()["b64_json"]))
    assert rate == 44100 and audio.shape[1] == round(3.21 * 44100)
    assert engine.calls[0][0].instruction == 'Change "sieben" to "neun" in the vocal recording.'


def test_a_free_instruction_with_its_own_length():
    engine = FakeEditor()

    r = edit_request(client("edit", "auk", engine),
                     {"instruction": "Adjust the speech speed to 0.5x.", "duration": "6"})

    assert r.json()["duration"] == pytest.approx(6.0)
    assert engine.calls[0][1] == 6.0


@pytest.mark.parametrize("data", [
    {}, {"old_text": "a"}, {"old_text": "a", "new_text": "b", "instruction": "c"},
])
def test_an_edit_needs_one_kind_of_instruction(data):
    r = edit_request(client("edit", "auk", FakeEditor()), data)

    assert r.status_code == 400 and "either" in r.text
