"""YuE2 (via mlx-Yue): songs from a style and lyrics, covers that sing a
recording's melody anew, and the melody of a recording as ABC notation. Served by
`_audio_app.py` as POST /v1/audio/music and /v1/audio/scores.

Each request runs the engine's command line in a child process, so the server
holds no model and the memory (11-14 GB) is free between requests. The engine
aborts by itself when the Mac is under memory pressure.

The upstream `cover` subcommand is not used: a cover here is `transcribe`
followed by `generate` with that score.

Runs in the isolated `yue2` env. Weights (~11 GB) are downloaded and converted on
first start, so do that beforehand.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import _audio_io as audio_io
from _audio_app import Loaded, Music, create_app
from _wrapper_base import base_parser, serve

STATE = Path.home() / ".local/share/mlx/yue2"
PRECISION = "8bit"
# (repo, revision) of the transcription models; the engine pins the same ones.
TRANSCRIPTION = (
    ("m-a-p/SheetSage2", "eab522a8168e8b8b8c4856bf8609cd86198f01fe"),
    ("m-a-p/MERT-v2-FullSong", "d8ba1c745e733b3908ce6ad16ebeb17ac7600a42"),
)
CLI = str(Path(sys.executable).parent / "mlx-yue")
# Roughly how many stages a run reports; only for the progress display.
_STAGES = 8


def run_cli(args: list[str], progress: Callable[[int, int], None], cwd: Path,
            env: dict | None = None, ok: tuple[int, ...] = (0,)) -> int:
    """Run `mlx-yue`, calling `progress` once a second. If that raises (the
    client is gone), the child is killed."""
    log = cwd / "engine.log"
    with log.open("ab") as fh:
        child = subprocess.Popen(
            [CLI, *args], stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
            cwd=cwd, env={**os.environ, "HF_HUB_OFFLINE": "1", **(env or {})})
        try:
            while child.poll() is None:
                done = log.read_bytes().count(b"] Completed")
                progress(min(done, _STAGES - 1), _STAGES)
                time.sleep(1)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    if child.returncode not in ok:
        tail = log.read_text(errors="replace").strip().splitlines()[-3:]
        raise RuntimeError(f"mlx-yue {args[0]} failed: {' | '.join(tail)[-600:]}")
    return child.returncode


class Yue2:
    def __init__(self, state: Path = STATE):
        from huggingface_hub import constants, snapshot_download

        self.cache = constants.HF_HUB_CACHE
        for repo, revision in TRANSCRIPTION:
            snapshot_download(repo, revision=revision, allow_patterns=["config.json", "model.safetensors"])
        state.mkdir(parents=True, exist_ok=True)
        # Downloads what is missing, converts once, verifies on later starts.
        out = subprocess.run(
            [CLI, "prepare", "--output", str(state / f"model-{PRECISION}"), "--precision", PRECISION],
            check=True, capture_output=True, text=True, cwd=state).stdout
        paths = json.loads(out.strip().splitlines()[-1])
        self.model, self.vae = paths["model"], paths["vae"]

    def _transcribe(self, source: Path, task: str, work: Path,
                    progress: Callable[[int, int], None]) -> tuple[str, bool]:
        """(ABC score, whether it stops early)."""
        out = work / "transcription"
        code = run_cli(
            ["transcribe", str(source), "--output", str(out), "--task", task,
             "--cache-dir", self.cache, "--offline", "--memory-budget-gib", "16"],
            progress, work, ok=(0, 1))  # 1: truncated
        return (out / "score.abc").read_text(), code == 1

    def score(self, source: Path, progress: Callable[[int, int], None]) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            return self._transcribe(source, "melody-full", Path(tmp), progress)[0]

    def music(self, request: Music, source: Path | None, progress: Callable[[int, int], None]):
        cot = request.params["cot"]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            body = {
                "style": request.prompt, "lyrics": request.lyrics, "cot": cot, "seed": request.seed,
                "generation_config": {"ode_steps": request.params["steps"]},
            }
            extra: dict = {}
            if request.task == "cover":
                if source is not None:
                    task = "melody-full" if cot == "melody" else "full"
                    body["abc"], cut = self._transcribe(source, task, work, progress)
                    if cut:
                        extra["score_truncated"] = True
                elif cot == "melody":
                    # Chords in a supplied score would contradict "only the melody".
                    (work / "in.abc").write_text(request.score)
                    run_cli(["abc", "strip-chords", "in.abc", "melody.abc"], progress, work)
                    body["abc"] = (work / "melody.abc").read_text()
                else:
                    body["abc"] = request.score
            elif not request.lyrics:
                body["style"] = f"Instrumental, {request.prompt.rstrip('., ')}, no vocals, no singing."

            (work / "request.json").write_text(json.dumps(body))
            song = work / "song"
            run_cli(
                ["generate", "request.json", "--output", str(song), "--model", self.model,
                 "--vae", self.vae, "--precision", PRECISION, "--offline"],
                progress, work)
            samples = audio_io.decode(song / "audio.flac", 48000, 2)
            if (score := song / "score.abc").exists():
                extra["score"] = score.read_text()
            truncated = json.loads((song / "result.json").read_text()).get("truncated") or {}
            # The song hit the model's length limit and ends abruptly.
            extra["truncated"] = any(truncated.values())
        return samples, 48000, extra


def main():
    parser = base_parser("YuE2 music server")
    parser.add_argument("--family", choices=["yue2"], default="yue2")
    args = parser.parse_args()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    print("Preparing YuE2", flush=True)
    engine = Yue2()
    loaded = Loaded(args.model, "music", args.family, engine)
    print(f"Ready. Starting server on {args.host}:{args.port}", flush=True)
    serve(create_app(loaded, executor), args.host, args.port)


if __name__ == "__main__":
    main()
