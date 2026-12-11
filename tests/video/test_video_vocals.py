"""The separate_voice wrapper (engines/ltx_vocals_main.py), with the separator
and the video engine replaced."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mlx_server.video.engines import ltx_vocals_main as wrapper
from mlx_server.video.media import probe


@pytest.mark.parametrize("length", [1, 399, 400, 401, 1000, 1234])
def test_cross_fading_chunks_loses_nothing(length):
    mix = np.random.default_rng(0).uniform(-1, 1, (2, length)).astype(np.float32)

    out = wrapper.overlap_add(mix, lambda chunk: chunk, chunk=400)

    np.testing.assert_allclose(out, mix, atol=1e-6)


def test_every_chunk_has_the_length_the_model_expects():
    seen = []

    def separate(chunk):
        seen.append(chunk.shape)
        return chunk

    wrapper.overlap_add(np.zeros((2, 1000), np.float32), separate, chunk=400)

    assert set(seen) == {(2, 400)}


def _tone(path: Path, frequency: int, seconds: float) -> None:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"sine=frequency={frequency}:sample_rate=44100:duration={seconds}",
         "-ac", "2", str(path)], check=True,
    )


def _pitch(path: Path) -> float:
    samples = wrapper.decode(path, 0, 60)[0]
    spectrum = np.abs(np.fft.rfft(samples))
    return float(np.argmax(spectrum) * wrapper.RATE / len(samples))


def test_engine_gets_the_vocals_and_the_output_keeps_the_mix(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"
    _tone(song, 440, 6)
    # A "separator" that halves the level, so its output is recognisable.
    monkeypatch.setattr(wrapper, "load_separator", lambda directory: lambda chunk: chunk * 0.5)
    vocals, rendered, output = (tmp_path / n for n in ("vocals.wav", "engine.mp4", "output.mp4"))
    # The "engine" renders 2 s of video with a different tone as its sound.
    engine = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=2000:duration=2",
        "-pix_fmt", "yuv420p", str(rendered),
    ]

    code = wrapper.main([
        "--model", str(tmp_path), "--audio", str(song), "--start", "1.0", "--seconds", "2.0",
        "--vocals", str(vocals), "--rendered", str(rendered), "--output", str(output),
        "--", *engine,
    ])

    assert code == 0
    spoken = wrapper.decode(vocals, 0, 60)
    assert spoken.shape[1] == round(2.1 * wrapper.RATE)  # the clip plus a margin
    original = wrapper.decode(song, 1.0, 2.0)
    assert np.abs(spoken).max() == pytest.approx(np.abs(original).max() * 0.5, rel=0.02)
    info = probe(output)
    assert (info.frames, info.has_audio) == (48, True)
    assert _pitch(output) == pytest.approx(440, abs=2)
    assert not rendered.exists()


def test_a_failing_engine_fails_the_wrapper(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"
    _tone(song, 440, 3)
    monkeypatch.setattr(wrapper, "load_separator", lambda directory: lambda chunk: chunk)

    code = wrapper.main([
        "--model", str(tmp_path), "--audio", str(song), "--start", "0", "--seconds", "1",
        "--vocals", str(tmp_path / "v.wav"), "--rendered", str(tmp_path / "e.mp4"),
        "--output", str(tmp_path / "o.mp4"),
        "--", sys.executable, "-c", "raise SystemExit(7)", "--model", "x",
    ])

    assert code == 7
    assert not (tmp_path / "o.mp4").exists()
