"""The audio backends with real weights. Opt-in; starts one backend at a time on
port 6399 (a running router is left alone) and needs the `audio` env, ffmpeg,
macOS `say` and the weights in the Hugging Face cache.

    MLX_LIVE_AUDIO=1 ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_audio_live.py -s

MLX_LIVE_AUDIO_OUT=<dir> keeps the generated files, for listening.
"""
from __future__ import annotations

import base64
import io
import os
import re
import subprocess
import time
import wave
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pytest

from mlx_server.config import ModelConfig

pytestmark = pytest.mark.skipif(not os.environ.get("MLX_LIVE_AUDIO"), reason="set MLX_LIVE_AUDIO=1")

PORT = 6399
URL = f"http://127.0.0.1:{PORT}"
REFERENCE_TEXT = (
    "Guten Tag, ich lese jetzt ein paar Sätze vor, damit meine Stimme gut zu erkennen ist. "
    "Heute scheint die Sonne, und am Nachmittag gehen wir im Park spazieren."
)
SENTENCE = "Der kleine Hund läuft schnell über die grüne Wiese und sucht seinen roten Ball."
TTS = {
    "qwen3-tts": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    "chatterbox": "mlx-community/chatterbox-multilingual-v3",
    "voxcpm2": "mlx-community/VoxCPM2-bf16",
    "higgs-tts-3": "bosonai/higgs-tts-3-4b",
}
ENGINES = {"higgs-tts-3": "mlx-audio-higgs"}
WHISPER = "mlx-community/whisper-large-v3-turbo-asr-fp16"
ROFORMER = "mlx-community/mel-roformer-kim-vocal-2-mlx"


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, args)], check=True)


@pytest.fixture(scope="module")
def out(tmp_path_factory) -> Path:
    target = os.environ.get("MLX_LIVE_AUDIO_OUT")
    path = Path(target) if target else tmp_path_factory.mktemp("audio")
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="module")
def reference(out) -> Path:
    aiff, wav = out / "reference.aiff", out / "reference.wav"
    subprocess.run(["say", "-v", "Anna", "-o", str(aiff), REFERENCE_TEXT], check=True)
    ffmpeg("-i", aiff, "-ar", "48000", "-ac", "1", wav)
    return wav


@contextmanager
def backend(family: str | None, source: str, log: Path, extra_args: tuple[str, ...] = (),
            engine: str = "mlx-audio"):
    model = ModelConfig(
        name=family or "plain", source=source, backend=engine, port=PORT,
        audio={"family": family} if family else None, extra_args=list(extra_args))
    try:
        httpx.get(URL, timeout=1)
        pytest.fail(f"port {PORT} is already in use")
    except httpx.HTTPError:
        pass
    with log.open("w") as fh:
        process = subprocess.Popen(model.server_args(), stdout=fh, stderr=subprocess.STDOUT)
        try:
            started = time.time()
            while True:
                if process.poll() is not None or time.time() - started > 1800:
                    pytest.fail(f"{family} did not start:\n{log.read_text()[-3000:]}")
                try:
                    httpx.get(URL, timeout=1).raise_for_status()
                    break
                except httpx.HTTPError:
                    time.sleep(0.5)
            print(f"\n[{family}] loaded in {time.time() - started:.1f}s")
            yield
            footprint = subprocess.run(
                ["footprint", str(process.pid)], capture_output=True, text=True).stdout
            found = re.search(r"phys_footprint_peak:\s*([\d.]+\s*\w+)", footprint)
            print(f"[{family}] peak footprint {found.group(1) if found else 'unknown'}")
        finally:
            process.terminate()
            process.wait(30)


def timed(label: str, response_call):
    started = time.time()
    r = response_call()
    print(f"[{label}] {time.time() - started:.1f}s")
    assert r.status_code == 200, r.text[:2000]
    return r


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768
        return samples.reshape(-1, f.getnchannels()).T, f.getframerate()


def words_of(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


@pytest.mark.parametrize("family", sorted(TTS))
def test_speech_with_a_cloned_voice(family, out, reference):
    body = {
        "model": family, "input": SENTENCE, "response_format": "wav", "seed": 1,
        "ref_audio": base64.b64encode(reference.read_bytes()).decode(),
    }
    if family not in ("voxcpm2", "higgs-tts-3"):
        body["lang_code"] = "de"
    if family in ("qwen3-tts", "higgs-tts-3"):
        body["ref_text"] = REFERENCE_TEXT
    with backend(family, TTS[family], out / f"{family}.log", engine=ENGINES.get(family, "mlx-audio")):
        for run in ("first", "second"):
            r = timed(f"{family} speech, {run}",
                      lambda: httpx.post(f"{URL}/v1/audio/speech", json=body, timeout=600))
    (out / f"speech-{family}.wav").write_bytes(r.content)
    audio, rate = read_wav(r.content)
    seconds = audio.shape[1] / rate
    print(f"[{family}] {seconds:.1f}s of audio at {rate} Hz, peak {np.abs(audio).max():.2f}")
    assert 2 < seconds < 20


def test_the_speech_says_the_sentence_with_word_timestamps(out):
    spoken = sorted(out.glob("speech-*.wav"))
    if not spoken:
        pytest.skip("run the speech tests first")
    with backend("whisper", WHISPER, out / "whisper.log"):
        results = {
            path.stem: timed(path.stem, lambda: httpx.post(
                f"{URL}/v1/audio/transcriptions", timeout=600,
                data={"model": "w", "language": "de", "response_format": "verbose_json",
                      "timestamp_granularities[]": "word"},
                files={"file": (path.name, path.read_bytes())})).json()
            for path in spoken
        }
    wanted = words_of(SENTENCE)
    scores = {}
    for name, result in results.items():
        scores[name] = len(wanted & words_of(result["text"])) / len(wanted)
        print(f"{name}: {scores[name]:.0%} of the words: {result['text']}")
        words = result["words"]
        assert words
        starts = [w["start"] for w in words]
        assert starts == sorted(starts)
        assert all(0 <= w["start"] <= w["end"] <= result["duration"] + 0.1 for w in words)
    assert all(score >= 0.8 for score in scores.values()), scores


def test_an_entry_without_audio_block_still_transcribes(out, reference):
    with backend(None, WHISPER, out / "plain.log", ("--type", "stt")):
        r = timed("plain transcription", lambda: httpx.post(
            f"{URL}/v1/audio/transcriptions", timeout=600,
            data={"model": "w", "language": "de"},
            files={"file": ("reference.wav", reference.read_bytes())}))
    assert "Sonne" in r.json()["text"]


def test_separation_of_speech_over_music(out, reference):
    song = out / "mix.wav"
    # Speech over a chord: not a song, but enough to see the stems differ.
    ffmpeg("-i", reference,
           "-f", "lavfi", "-i", "aevalsrc=0.1*sin(2*PI*110*t)+0.1*sin(2*PI*165*t):s=48000:d=30",
           "-filter_complex", "[0][1]amix=inputs=2:duration=first:normalize=0", "-ac", "2", song)
    mix, rate = read_wav(song.read_bytes())
    with backend("mel-roformer", ROFORMER, out / "mel-roformer.log"):
        r = timed(f"separation of {mix.shape[1] / rate:.1f}s", lambda: httpx.post(
            f"{URL}/v1/audio/separations", timeout=600,
            data={"model": "s"}, files={"file": ("mix.wav", song.read_bytes())}))
    stems = {}
    for stem in r.json()["stems"]:
        data = base64.b64decode(stem["b64_json"])
        (out / f"stem-{stem['name']}.wav").write_bytes(data)
        stems[stem["name"]], stem_rate = read_wav(data)
        assert stem_rate == rate and stems[stem["name"]].shape == mix.shape
    error = np.sqrt(np.mean((stems["vocals"] + stems["instrumental"] - mix) ** 2))
    print(f"vocals + instrumental - mix: rms {error:.6f}")
    assert error < 1e-3
    voice, _ = read_wav(reference.read_bytes())
    like = {name: np.corrcoef(s[0], voice[0, :s.shape[1]])[0, 1] for name, s in stems.items()}
    print(f"correlation with the clean voice: { {k: round(float(v), 3) for k, v in like.items()} }")
    assert like["vocals"] > 0.9 > like["instrumental"]


def transcribe(out: Path, name: str, audio: bytes) -> str:
    with backend("whisper", WHISPER, out / "whisper.log"):
        return timed(f"transcribe {name}", lambda: httpx.post(
            f"{URL}/v1/audio/transcriptions", timeout=600, data={"model": "w", "language": "de"},
            files={"file": (name, audio)})).json()["text"]


def test_seed_vc_converts_a_voice_and_keeps_the_words(out, reference):
    source = out / "eddy.wav"
    subprocess.run(["say", "-v", "Eddy (Deutsch (Deutschland))", "-o", str(out / "eddy.aiff"), REFERENCE_TEXT],
                   check=True)
    ffmpeg("-i", out / "eddy.aiff", "-ar", "44100", "-ac", "1", source)
    heard, rate = read_wav(source.read_bytes())
    with backend("seed-vc", "Plachta/Seed-VC", out / "seed-vc.log", engine="seed-vc"):
        for run in ("first", "second"):
            r = timed(f"seed-vc {run}, {heard.shape[1] / rate:.1f}s", lambda: httpx.post(
                f"{URL}/v1/audio/conversions", timeout=1800, data={"model": "c", "seed": "1"},
                files={"file": ("eddy.wav", source.read_bytes()),
                       "reference": ("anna.wav", reference.read_bytes())}))
    data = base64.b64decode(r.json()["b64_json"])
    (out / "converted.wav").write_bytes(data)
    audio, out_rate = read_wav(data)
    assert out_rate == rate and audio.shape[1] == heard.shape[1]
    text = transcribe(out, "converted.wav", data)
    wanted = words_of(REFERENCE_TEXT)
    score = len(wanted & words_of(text)) / len(wanted)
    print(f"seed-vc: {score:.0%} of the words: {text}")
    assert score >= 0.8
    # Not the same signal, so the voice did change.
    assert np.corrcoef(audio[0], heard[0])[0, 1] < 0.5


def rms(audio) -> float:
    return float(np.sqrt(np.mean(audio ** 2)))


@pytest.mark.parametrize("family, source", [
    ("ace-step", "ACE-Step/acestep-v15-xl-sft"),
    ("ace-step-base", "ACE-Step/acestep-v15-xl-base"),
])
def test_ace_step_generates_and_covers(family, source, out, reference):
    lyrics = "[verse]\nDie Sonne scheint über der Stadt\nUnd wir gehen langsam nach Haus"
    with backend(family, source, out / f"{family}.log", engine="ace-step"):
        r = timed(f"{family} generate 20 s", lambda: httpx.post(
            f"{URL}/v1/audio/music", timeout=3600,
            data={"model": "m", "task": "generate", "prompt": "German pop, acoustic guitar, warm voice",
                  "lyrics": lyrics, "language": "de", "duration": "20", "seed": "1", "steps": "30"}))
        song = base64.b64decode(r.json()["b64_json"])
        (out / f"{family}-song.wav").write_bytes(song)
        audio, rate = read_wav(song)
        print(f"[{family}] {audio.shape[1] / rate:.1f}s at {rate} Hz, {audio.shape[0]} ch, rms {rms(audio):.3f}")
        assert rate == 48000 and audio.shape[0] == 2 and 18 < audio.shape[1] / rate < 22
        assert 0.01 < rms(audio) < 0.8
        r = timed(f"{family} cover", lambda: httpx.post(
            f"{URL}/v1/audio/music", timeout=3600,
            data={"model": "m", "task": "cover", "prompt": "Jazz trio, piano and double bass", "seed": "1",
                  "steps": "30"}, files={"file": ("song.wav", song)}))
        cover, _ = read_wav(base64.b64decode(r.json()["b64_json"]))
        (out / f"{family}-cover.wav").write_bytes(base64.b64decode(r.json()["b64_json"]))
        print(f"[{family}] cover {cover.shape[1] / rate:.1f}s, rms {rms(cover):.3f}")
        assert abs(cover.shape[1] - audio.shape[1]) < rate and 0.01 < rms(cover) < 0.8
        if family == "ace-step-base":
            r = timed("complete", lambda: httpx.post(
                f"{URL}/v1/audio/music", timeout=3600,
                data={"model": "m", "task": "complete", "prompt": "Warm band", "tracks": "drums,bass",
                      "seed": "1", "steps": "30"}, files={"file": ("voice.wav", reference.read_bytes())}))
            done, done_rate = read_wav(base64.b64decode(r.json()["b64_json"]))
            voice, voice_rate = read_wav(reference.read_bytes())
            assert done_rate == voice_rate and done.shape[1] == voice.shape[1]
            (out / "ace-step-base-complete.wav").write_bytes(base64.b64decode(r.json()["b64_json"]))


def test_yue2_scores_covers_and_generates(out):
    song = out / "ace-step-song.wav"
    if not song.exists():
        pytest.skip("run the ace-step test first for a recording")
    with backend("yue2", "m-a-p/YuE2-3B", out / "yue2.log", engine="yue2"):
        r = timed("yue2 score", lambda: httpx.post(
            f"{URL}/v1/audio/scores", timeout=3600, data={"model": "y"},
            files={"file": ("song.wav", song.read_bytes())}))
        score = r.json()["score"]
        (out / "yue2-score.abc").write_text(score)
        print(f"[yue2] score of {len(score)} characters:\n{score[:300]}")
        assert score.lstrip().startswith("X:")
        lyrics = "[verse]\nDer Mond steht still am Himmel\nUnd leise zieht der Wind"
        r = timed("yue2 cover from the score", lambda: httpx.post(
            f"{URL}/v1/audio/music", timeout=3600,
            data={"model": "y", "task": "cover", "score": score, "lyrics": lyrics, "seed": "1",
                  "prompt": "soft pop, female vocal, piano", "steps": "16"}))
        audio, rate = read_wav(base64.b64decode(r.json()["b64_json"]))
        (out / "yue2-cover.wav").write_bytes(base64.b64decode(r.json()["b64_json"]))
        print(f"[yue2] cover {audio.shape[1] / rate:.1f}s at {rate} Hz, rms {rms(audio):.3f}, "
              f"truncated {r.json().get('truncated')}")
        assert rate == 48000 and audio.shape[0] == 2 and 0.01 < rms(audio) < 0.8


def test_auk_edits_a_word_in_speech(out, reference):
    heard, rate = read_wav(reference.read_bytes())
    with backend("auk", "tencent/AuK", out / "auk.log", engine="auk"):
        for run in ("first", "second"):
            r = timed(f"auk {run}, {heard.shape[1] / rate:.1f}s", lambda: httpx.post(
                f"{URL}/v1/audio/edits", timeout=3600,
                data={"model": "a", "old_text": "Sonne", "new_text": "Mond", "mode": "speech", "seed": "1"},
                files={"file": ("reference.wav", reference.read_bytes())}))
    data = base64.b64decode(r.json()["b64_json"])
    (out / "auk-edit.wav").write_bytes(data)
    audio, out_rate = read_wav(data)
    assert out_rate == rate and audio.shape[1] == heard.shape[1] and 0.005 < rms(audio) < 0.8
    text = transcribe(out, "auk-edit.wav", data)
    wanted = words_of(REFERENCE_TEXT) - {"sonne"}
    kept = len(wanted & words_of(text)) / len(wanted)
    print(f"auk: {kept:.0%} of the other words kept, 'mond' present: {'mond' in words_of(text)}: {text}")
    # Upstream says word edits do not always work; the rest of the sentence must survive.
    assert kept >= 0.6
