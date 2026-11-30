"""The h3 engine: antirez/h3.c, built from source, running MiniMax-H3."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from conftest import clip
from mlx_server import manager
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig
from mlx_server.video.request import InvalidRequest, build_job_fields
from mlx_server.video.schema import JobInputs, JobRequest

REPO = "MiniMaxAI/MiniMax-H3"
COMMIT = "8974cc055ea9c02fcd14cc27dfda3e1027c05153"
FILES = {
    "first_frame": "first_frame.png", "last_frame": "last_frame.png",
    "source_video": "source_video.mp4",
}


def model() -> ModelConfig:
    return ModelConfig(
        name="h3", source=REPO, backend="h3", memory_gb=70, video={"family": "h3"},
    )


def request(inputs=(), refs: int = 0, source=None, **fields) -> JobRequest:
    m = model()
    fields.setdefault("prompt", "a fox")
    names = set(inputs) | ({"reference_images"} if refs else set())
    videos = {n: source or clip(5.0) for n in inputs if n == "source_video"}
    job = build_job_fields(m, fields, names, refs, videos=videos)
    files = {n: f"inputs/{FILES[n]}" for n in inputs}
    if refs:
        files["reference_images"] = [f"inputs/ref_{i}.png" for i in range(refs)]
    return JobRequest(
        id="video_" + "0" * 32, created_at=time.time(), model=m.name,
        snapshot=m.model_dump(), inputs=JobInputs(**files), **job,
    )


def argv(job: JobRequest) -> list[str]:
    return BACKENDS["h3"].command(
        job.model_entry(), job, Path("/job"), Path("/job/output.mp4"), {REPO: Path("/weights")},
    )


def option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


# ── building the engine ────────────────────────────────────────────────────

@pytest.fixture
def venvs(monkeypatch, tmp_path) -> Path:
    monkeypatch.setattr(manager, "VENV_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def commands(monkeypatch, venvs):
    """Record git and make instead of running them; `make` leaves a binary."""
    calls: list[list[str]] = []

    def run(command, **kwargs):
        assert kwargs.get("check") is True
        calls.append(command)
        if command[0] == "make":
            binary = venvs / "h3" / "src" / "h3"
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.touch()

    monkeypatch.setattr("mlx_server.video.engines.h3.subprocess.run", run)
    return calls


def test_registered_with_the_commit_in_its_pins():
    backend = BACKENDS["h3"]
    assert (backend.kind, backend.env, backend.packages) == ("job", "h3", ())
    assert any(COMMIT in pin for pin in backend.pins())


def test_install_builds_exactly_the_pinned_commit(commands, venvs):
    backend = BACKENDS["h3"]
    assert not backend.is_provisioned()

    manager.ensure_backend_env(backend)

    src = str(venvs / "h3" / "src")
    assert commands == [
        ["git", "init", "--quiet", src],
        ["git", "-C", src, "fetch", "--quiet", "--depth", "1",
         "https://github.com/antirez/h3.c", COMMIT],
        ["git", "-C", src, "checkout", "--quiet", "--detach", "FETCH_HEAD"],
        ["make", "-C", src, "-j8", "h3"],
    ]
    assert backend.is_provisioned()
    manager.ensure_backend_env(backend)
    assert len(commands) == 4  # nothing rebuilt


def test_a_rebuild_starts_from_a_clean_checkout(commands, venvs):
    stale = venvs / "h3" / "src" / "stale.o"
    stale.parent.mkdir(parents=True)
    stale.touch()
    BACKENDS["h3"].provision()
    assert not stale.exists()


def test_missing_binary_means_not_provisioned(commands, venvs):
    manager.ensure_backend_env(BACKENDS["h3"])
    (venvs / "h3" / "src" / "h3").unlink()
    assert not BACKENDS["h3"].is_provisioned()


def test_engine_runs_in_its_source_directory(venvs):
    """It loads its Metal shaders relative to the working directory."""
    assert BACKENDS["h3"].working_dir(Path("/job")) == venvs / "h3" / "src"


# ── limits ─────────────────────────────────────────────────────────────────

def test_default_clip():
    job = request()
    assert (job.width, job.height, job.fps, job.num_frames) == (864, 480, 24, 56)


@pytest.mark.parametrize("seconds, frames", [(0.5, 22), (1, 22), (4, 90), (15, 362)])
def test_frames_follow_the_17n_plus_5_grid_from_22(seconds, frames):
    assert request(seconds=seconds).num_frames == frames


@pytest.mark.parametrize("fields, hint", [
    ({"seconds": 16}, "frames"), ({"num_frames": 5}, "num_frames"), ({"fps": 16}, "fps"),
    ({"size": "1920x1088"}, "pixels"), ({"size": "850x480"}, "multiples of 32"),
    ({"negative_prompt": "x"}, "negative_prompt"), ({"guidance_scale": 3}, "guidance_scale"),
    ({"num_inference_steps": 1}, "num_inference_steps"),
    ({"extra_params": {"reuse": 4}}, "reuse"),
    ({"extra_params": {"layers": 30}}, "layers"),
    ({"extra_params": {"core_reuse": 7}}, "core_reuse"),
    ({"extra_params": {"reuse": 2, "core_reuse": 4}}, "combined"),
    ({"extra_params": {"ssd_streaming": True, "int8_row_fc2": True}}, "combined"),
    ({"extra_params": {"use_source_audio": True}}, "use_source_audio"),
    ({"extra_params": {"ref_image_size": "max"}}, "ref_image_size"),
])
def test_what_the_engine_would_refuse_is_refused_at_submit(fields, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(**fields)


def test_references_exclude_frame_anchors():
    with pytest.raises(InvalidRequest):
        request(("first_frame",), refs=1, mode="ref2v")


KEEP_AUDIO = {"use_source_audio": True}


@pytest.mark.parametrize("length", [1.0, 2.2, 20.0])
def test_source_audio_needs_a_source_of_56_frames_to_15_seconds(length):
    with pytest.raises(InvalidRequest, match="use_source_audio"):
        request(("source_video",), source=clip(length, audio=True), extra_params=KEEP_AUDIO,
                seconds=3)


def test_source_audio_needs_56_output_frames():
    with pytest.raises(InvalidRequest, match="56"):
        request(("source_video",), source=clip(5.0, audio=True), extra_params=KEEP_AUDIO,
                num_frames=39)


def test_source_audio_needs_an_audio_track():
    with pytest.raises(InvalidRequest, match="no audio"):
        request(("source_video",), source=clip(5.0), extra_params=KEEP_AUDIO)


def test_at_most_nine_reference_images():
    request(refs=9)
    with pytest.raises(InvalidRequest, match="9"):
        request(refs=10)


# ── downloads ──────────────────────────────────────────────────────────────

def _patterns(job: JobRequest) -> list[tuple[str, ...]]:
    needed = BACKENDS["h3"].downloads(job.model_entry(), job)
    assert {(d.repo, d.revision) for d in needed} == {
        (REPO, "12253298adb81e36757eabebb81d2ba1c0cc70cc")
    }
    return [d.patterns for d in needed]


@pytest.mark.parametrize("job", [
    lambda: request(), lambda: request(("first_frame", "last_frame")),
])
def test_prompt_and_frame_jobs_need_only_fl2va(job):
    assert _patterns(job()) == [("FL2VA/*",)]


@pytest.mark.parametrize("job", [
    lambda: request(refs=1), lambda: request(("source_video",)),
])
def test_reference_jobs_add_ref2va(job):
    assert _patterns(job()) == [("FL2VA/*",), ("Ref2VA/*",)]


# ── argv ───────────────────────────────────────────────────────────────────

def test_start_and_end_frame_argv(venvs):
    args = argv(request(("first_frame", "last_frame"), seed=4, num_inference_steps=6,
                        prompt="-dash", extra_params={
                            "reuse": 2, "layers": 45, "token_reduction": True,
                            "ssd_streaming": True,
                        }))

    assert args[0] == str(venvs / "h3" / "src" / "h3")
    for name, value in (
        ("-d", "/weights"), ("-p", "-dash"), ("-o", "/job/output.mp4"), ("--width", "864"),
        ("--height", "480"), ("--frames", "56"), ("--steps", "6"), ("--seed", "4"),
        ("--first-frame", "/job/inputs/first_frame.png"),
        ("--last-frame", "/job/inputs/last_frame.png"),
        ("--reuse", "2"), ("--layers", "45"),
    ):
        assert option(args, name) == value, name
    assert "--token-reduction" in args and "--ssd-streaming" in args
    assert "--use-int8-row-fc2" not in args


def test_references_keep_their_order_and_video_is_silent_by_default():
    args = argv(request(("source_video",), refs=2))
    flags = [a for a in args if a.startswith("--ref")]
    assert flags == ["--ref-image", "--ref-image", "--ref-silent-video"]
    assert option(args, "--ref-silent-video") == "/job/inputs/source_video.mp4"
    assert "--first-frame" not in args


def test_source_audio_can_be_kept():
    args = argv(request(("source_video",), source=clip(5.0, audio=True), extra_params={
        "use_source_audio": True, "int8_row_fc2": False,
    }))
    assert option(args, "--ref-video") == "/job/inputs/source_video.mp4"
    assert "--ref-silent-video" not in args


# ── progress ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("line, percent", [
    ("text encoder                25/50  ", 5),
    ("load transformer core        50/50  ", 15),
    ("denoise                       10/20  ", 50),
    ("video VAE load               36/36  ", 95),
    ("FFmpeg                       56/56  ", 97),
    ("denoise enqueue               20/20  ", None),
    ("h3: wrote output.mp4", None),
])
def test_progress(line, percent):
    assert BACKENDS["h3"].parse_progress(line) == percent
