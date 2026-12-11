"""The ltx engine (ltx-2-mlx): capabilities, cross-field rules, downloads, argv,
progress."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from conftest import clip
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig
from mlx_server.video.engines import ltx as engine
from mlx_server.video.media import AudioInfo, probe_audio
from mlx_server.video.request import InvalidRequest, build_job_fields
from mlx_server.video.schema import JobInputs, JobRequest

REPO = "dgrauet/ltx-2.5-mlx-q8"
REVISION = "746ca9aacb697d2c739f544d68b584214dedcc75"
LAYOUT = "Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render"
UNION = "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control"
LORAS = {
    "layout": {"path": f"{LAYOUT}:layout.safetensors"},
    "union": {"path": f"{UNION}:union.safetensors", "scale": 0.8},
    "style": {"path": "someone/style:style.safetensors"},
}
CONTROLS = {"layout": "layout", "depth": "union", "pose": "union", "canny": "union"}
FILES = {
    "first_frame": "first_frame.png", "last_frame": "last_frame.png",
    "source_video": "source_video.mp4", "control_video": "control_video.mp4",
    "audio": "audio.wav",
}
SEPARATOR = "mlx-community/mel-roformer-kim-vocal-2-mlx"


@pytest.fixture(autouse=True)
def env_python(monkeypatch):
    monkeypatch.setattr(BACKENDS["ltx"], "python", lambda: "/env/bin/python3")


def model(**video) -> ModelConfig:
    video.setdefault("loras", LORAS)
    video.setdefault("control_loras", CONTROLS)
    return ModelConfig(
        name="ltx", source=REPO, backend="ltx", memory_gb=60,
        video={"family": "ltx-2.5", **video},
    )


def request(
    inputs=(), m: ModelConfig | None = None, source=None, audio_seconds: float = 10.0, **fields
) -> JobRequest:
    m = m or model()
    fields.setdefault("prompt", "a fox")
    videos = {n: source or clip() for n in inputs if n.endswith("video")}
    if "audio" in inputs:
        videos["audio"] = AudioInfo(audio_seconds, "wav")
    job = build_job_fields(m, fields, set(inputs), videos=videos)
    return JobRequest(
        id="video_" + "0" * 32, created_at=time.time(), model=m.name,
        snapshot=m.model_dump(), inputs=JobInputs(**{n: f"inputs/{FILES[n]}" for n in inputs}),
        **job,
    )


def argv(job: JobRequest, job_dir: Path = Path("/job")) -> list[str]:
    repos = {REPO: Path("/pack"), LAYOUT: Path("/layout"), UNION: Path("/union"),
             "someone/style": Path("/style"), SEPARATOR: Path("/separator")}
    return BACKENDS["ltx"].command(
        job.model_entry(), job, job_dir, job_dir / "output.mp4", repos
    )


def option(args: list[str], name: str) -> list[str]:
    values = []
    for value in args[args.index(name) + 1:]:
        if value.startswith("-") and not value.lstrip("-").replace(".", "").isdigit():
            break
        values.append(value)
    return values


def occurrences(args: list[str], name: str) -> list[list[str]]:
    return [option(args[i:], name) for i, a in enumerate(args) if a == name]


# ── registry, config, defaults ─────────────────────────────────────────────

def test_registered_with_commit_pinned_env():
    backend = BACKENDS["ltx"]
    assert (backend.kind, backend.env) == ("job", "ltx")
    commits = [p for p in backend.packages if "git+" in p]
    assert len(commits) == 2
    assert all("@b82b97e3d000e01361f8cfcb745244b15b89a521#subdirectory=" in p for p in commits)


def test_default_clip():
    job = request()
    assert (job.mode, job.width, job.height, job.fps, job.num_frames) == ("t2v", 768, 448, 24, 97)


@pytest.mark.parametrize("fields, hint", [
    ({"size": "704x480"}, "multiples of 64"),
    ({"num_frames": 98}, "num_frames"),
])
def test_limits(fields, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(**fields)


def test_lora_pairs_are_a_wan_thing():
    with pytest.raises(ValidationError, match="LoRA"):
        model(loras={"x": {"high": "o/r:h.safetensors", "low": "o/r:l.safetensors"}},
              control_loras={})


# ── rules across fields ────────────────────────────────────────────────────

@pytest.mark.parametrize("inputs, fields, hint", [
    ((), {"negative_prompt": "blur"}, "quality"),
    ((), {"guidance_scale": 3}, "quality"),
    ((), {"extra_params": {"topology": "single-stage"}}, "topology"),
    ((), {"extra_params": {"start_seconds": 1.0}}, "start_seconds"),
    (("source_video",), {}, "lora"),
    (("control_video",), {"control_type": "depth", "extra_params": {"quality": "high"}}, "quality"),
    (("source_video",), {"mode": "retake"}, "start_seconds"),
    (("source_video",), {"mode": "retake",
      "extra_params": {"start_seconds": 3.0, "end_seconds": 2.0}}, "start_seconds"),
    (("source_video",), {"mode": "retake",
      "extra_params": {"start_seconds": 1.0, "end_seconds": 30.0}}, "10.00s"),
    (("source_video",), {"mode": "extend"}, "extend_seconds"),
    (("source_video",), {"mode": "extend",
      "extra_params": {"extend_seconds": 2.0, "direction": "before"}}, "quality"),
    (("source_video",), {"mode": "extend", "num_inference_steps": 5,
      "extra_params": {"extend_seconds": 2.0}}, "num_inference_steps"),
    (("source_video",), {"mode": "extend", "extra_params": {
      "extend_seconds": 2.0, "stage2_steps": 2}}, "stage2_steps"),
])
def test_combinations_the_engine_refuses_are_refused_at_submit(inputs, fields, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(inputs, **fields)


RETAKE = {"mode": "retake", "extra_params": {"start_seconds": 1.0, "end_seconds": 2.0}}
EXTEND = {"mode": "extend", "extra_params": {"extend_seconds": 1.0}}
EXTEND_HIGH = {"mode": "extend", "extra_params": {"extend_seconds": 1.0, "quality": "high"}}


@pytest.mark.parametrize("fields, source, hint", [
    # The engine renders these at the source size.
    (RETAKE, clip(width=830), "multiple of 32"),
    (EXTEND_HIGH, clip(height=470), "multiple of 32"),
    (EXTEND, clip(width=832, height=480), "multiple of 64"),
    (RETAKE, clip(width=4096, height=2176), "pixels"),
    (EXTEND, clip(1.0), "25 frames"),
    # 233 of 240 frames are usable (the grid is 8k+1).
    ({"mode": "retake", "extra_params": {"start_seconds": 9.75, "end_seconds": 10.0}},
     clip(), "start_seconds"),
])
def test_source_videos_the_engine_cannot_take(fields, source, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(("source_video",), source=source, **dict(fields))


@pytest.mark.parametrize("fields, source", [
    (RETAKE, clip(width=800, height=480)),
    (EXTEND_HIGH, clip(width=832, height=480)),
    (EXTEND, clip(width=832, height=448)),
])
def test_source_videos_the_engine_takes(fields, source):
    request(("source_video",), source=source, **dict(fields))


def test_high_quality_accepts_guidance_and_negative_prompt():
    job = request(negative_prompt="blur", guidance_scale=3,
                  extra_params={"quality": "high"})
    assert job.guidance_scale == 3


# ── downloads ──────────────────────────────────────────────────────────────

def _downloads(job: JobRequest):
    return BACKENDS["ltx"].downloads(job.model_entry(), job)


def test_fast_jobs_skip_the_dev_transformer():
    [weights] = _downloads(request())
    assert (weights.repo, weights.revision) == (REPO, REVISION)
    assert "transformer-distilled.safetensors" in weights.patterns
    assert not any("dev" in p or "distilled-lora" in p for p in weights.patterns)


def test_high_quality_adds_the_dev_transformer():
    base, dev = _downloads(request(extra_params={"quality": "high"}))
    assert dev.patterns == (
        "transformer-dev.safetensors", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
    )


def test_control_job_downloads_its_pinned_lora():
    needed = _downloads(request(("control_video",), control_type="layout"))
    assert needed[1].repo == LAYOUT
    assert needed[1].revision == "892901ee494ccc0b19b0928c68c12c230fa3a06b"


# ── argv ───────────────────────────────────────────────────────────────────

def test_start_and_end_frame_fast():
    args = argv(request(("first_frame", "last_frame"), seed=3, num_inference_steps=6,
                        extra_params={"stage2_steps": 2}))
    assert args[:2] == ["/env/bin/ltx-2-mlx", "generate"]
    assert option(args, "--model") == ["/pack"]
    assert "--distilled" in args and "--low-ram" in args and "--prompt=a fox" in args
    assert occurrences(args, "--image") == [
        ["/job/inputs/first_frame.png", "0", "1.0"],
        ["/job/inputs/last_frame.png", "last", "1.0"],
    ]
    for name, value in (("-H", "448"), ("-W", "768"), ("-f", "97"), ("--frame-rate", "24.0"),
                        ("--seed", "3"), ("--stage1-steps", "6"), ("--stage2-steps", "2"),
                        ("--output", "/job/output.mp4")):
        assert option(args, name) == [value], name


def test_start_and_end_frame_high_quality_uses_guides():
    args = argv(request(("first_frame", "last_frame"), guidance_scale=3,
                        negative_prompt="-blur", extra_params={"quality": "high", "low_ram": False}))
    assert "--two-stage" in args and "--refine-audio" in args and "--distilled" not in args
    assert [o[-1] for o in occurrences(args, "--image")] == ["guide", "guide"]
    assert option(args, "--cfg-scale") == ["3.0"]
    assert "--negative-prompt=-blur" in args and "--low-ram" not in args


def test_generate_with_a_style_lora():
    args = argv(request(lora='{"name": "style", "scale": 0.5}'))
    assert occurrences(args, "--lora") == [["/style/style.safetensors", "0.5"]]


def test_layout_control_defaults_to_single_stage():
    args = argv(request(("control_video", "first_frame"), control_type="layout"))
    assert args[1] == "ic-lora"
    assert occurrences(args, "--lora") == [["/layout/layout.safetensors", "1.0"]]
    assert occurrences(args, "--video-conditioning") == [["/job/inputs/control_video.mp4", "1.0"]]
    assert "--single-stage" in args
    assert "--distilled" not in args


def test_depth_control_is_single_stage_with_control_strength():
    # The two-stage ic-lora pipeline needs spatial_upscaler_x2_v1_1, which the pack lacks.
    args = argv(request(("control_video",), control_type="depth", strength=0.7))
    assert occurrences(args, "--lora") == [["/union/union.safetensors", "0.8"]]
    assert option(args, "--video-conditioning")[1] == "0.7"
    assert "--single-stage" in args and "--upsample-only" not in args


@pytest.mark.parametrize("topology, flag", [
    ("two-stage", None), ("upsample-only", "--upsample-only"),
])
def test_topology_override(topology, flag):
    args = argv(request(("control_video",), control_type="layout",
                        extra_params={"topology": topology}))
    assert "--single-stage" not in args
    assert flag is None or flag in args


def test_video_to_video_runs_an_ic_lora_over_the_source():
    args = argv(request(("source_video",), lora='{"name": "style"}'))
    assert args[1] == "ic-lora"
    assert option(args, "--video-conditioning")[0] == "/job/inputs/source_video.mp4"


@pytest.fixture
def source_dir(tmp_path) -> Path:
    (tmp_path / "inputs").mkdir()
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=size=64x48:rate=24:duration=10", "-pix_fmt", "yuv420p",
         str(tmp_path / "inputs" / "source_video.mp4")], check=True,
    )
    return tmp_path


@pytest.mark.parametrize("start, end, first, stop", [
    # 24 fps: pixel 0 is latent 0, pixels 8k-7..8k are latent k.
    (0.0, 1.0, "0", "4"),
    (1.0, 2.0, "3", "7"),  # frame 24 is the last one of latent 3
    (0.0, 0.01, "0", "1"),
])
def test_retake_converts_seconds_to_latent_frames(source_dir, start, end, first, stop):
    job = request(("source_video",), mode="retake",
                  extra_params={"start_seconds": start, "end_seconds": end})
    args = argv(job, source_dir)
    assert args[1] == "retake" and "--distilled" in args
    assert (option(args, "--start"), option(args, "--end")) == ([first], [stop])
    assert not {"-H", "-W", "-f", "--frame-rate"} & set(args)


def test_retake_to_the_end_stops_at_the_last_usable_latent_frame(source_dir):
    job = request(("source_video",), mode="retake",
                  extra_params={"start_seconds": 8.0, "end_seconds": 10.0})
    assert option(argv(job, source_dir), "--end") == ["30"]  # 233 frames = 30 latents


def test_extend_converts_seconds_to_latent_frames(source_dir):
    job = request(("source_video",), mode="extend",
                  extra_params={"extend_seconds": 2.0})
    args = argv(job, source_dir)
    assert args[1] == "extend" and "--distilled" in args
    assert option(args, "--extend-frames") == ["6"]  # 48 pixel frames
    assert option(args, "--direction") == ["after"]


def test_extend_before_in_high_quality(source_dir):
    job = request(("source_video",), mode="extend", num_inference_steps=20,
                  extra_params={"extend_seconds": 0.1, "direction": "before", "quality": "high"})
    args = argv(job, source_dir)
    assert "--distilled" not in args
    assert option(args, "--extend-frames") == ["1"]
    assert option(args, "--steps") == ["20"]


# ── progress ───────────────────────────────────────────────────────────────

def _bar(done: int, total: int) -> str:
    return f"Denoising:  50%|█████     | {done}/{total} [00:10<00:10,  1.2s/it]"


def test_progress_spans_both_stages():
    parse = BACKENDS["ltx"].progress_parser(request())
    seen = [parse(_bar(d, 8)) for d in (0, 4, 8)] + [parse(_bar(d, 3)) for d in (0, 3)]
    assert seen == [0, 23.75, 47.5, 47.5, 95]


def test_single_stage_progress_uses_the_whole_range():
    job = request(("control_video",), control_type="layout")
    parse = BACKENDS["ltx"].progress_parser(job)
    assert parse(_bar(4, 8)) == 47.5


def test_other_lines_are_not_progress():
    parse = BACKENDS["ltx"].progress_parser(request())
    assert parse("[phase] loading DiT...") is None
    assert parse("[estimate] stage 1: 8 steps x 1 passes") is None


LONG = clip(30.0)  # 720 frames at 24 fps


@pytest.mark.parametrize("fields, source", [
    (RETAKE, LONG),
    (EXTEND_HIGH, LONG),
    ({"mode": "extend", "extra_params": {"extend_seconds": 100000.0}}, clip()),
    ({"mode": "extend", "extra_params": {"extend_seconds": 11.0}}, clip()),  # 10 s + 11 s
])
def test_clips_beyond_the_frame_limit_are_refused(fields, source):
    with pytest.raises(InvalidRequest, match="481 frames"):
        request(("source_video",), source=source, **dict(fields))


def test_extend_up_to_the_frame_limit():
    request(("source_video",), mode="extend", extra_params={"extend_seconds": 9.9})


@pytest.mark.parametrize("extra", [{"stage2_steps": 0}, {"stage2_steps": -3},
                                   {"stage2_steps": 10**9}])
def test_stage2_steps_out_of_range(extra):
    with pytest.raises(InvalidRequest, match="stage2_steps"):
        request(extra_params=extra)


# ── audio to video ─────────────────────────────────────────────────────────

def a2v(*extra_inputs, **fields) -> JobRequest:
    fields.setdefault("seed", 3)
    return request(("audio", *extra_inputs), mode="a2v", **fields)


@pytest.fixture
def song(tmp_path) -> Path:
    """A job directory with ten seconds of real audio."""
    (tmp_path / "inputs").mkdir()
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=10",
         str(tmp_path / "inputs" / "audio.wav")], check=True,
    )
    return tmp_path


def _common(job_dir: Path, output: str = "output.mp4") -> list[str]:
    return [
        "/env/bin/ltx-2-mlx", "a2v", "--model", "/pack", "--prompt=a fox",
        "--output", str(job_dir / output), "--seed", "3", "--low-ram",
    ]


SIZE = ["-H", "448", "-W", "768", "-f", "97", "--frame-rate", "24.0"]


def test_audio_to_video_fast(song):
    args = argv(a2v(extra_params={"audio_start_seconds": 2}), song)

    assert args == [
        *_common(song), *SIZE, "--distilled",
        "--audio", str(song / "inputs/audio.wav"), "--audio-start", "2.0",
    ]


def test_audio_to_video_high_with_a_first_frame(song):
    job = a2v("first_frame", negative_prompt="blur", guidance_scale=3.5,
              num_inference_steps=20, extra_params={"quality": "high", "stage2_steps": 2})

    args = argv(job, song)

    assert args == [
        *_common(song), "--negative-prompt=blur", "--cfg-scale", "3.5", *SIZE,
        "--stage1-steps", "20", "--stage2-steps", "2",
        "--image", str(song / "inputs/first_frame.png"), "0", "1.0",
        "--audio", str(song / "inputs/audio.wav"), "--audio-start", "0.0",
    ]
    assert "--two-stage" not in args and "--distilled" not in args


def test_a_slice_reaching_the_end_is_filled_with_silence(song):
    """97 frames are 4.04s; from 6.0s that is 0.04s more than there is."""
    args = argv(a2v(extra_params={"audio_start_seconds": 6.0}), song)

    padded = song / "audio_slice.wav"
    assert args[-4:] == ["--audio", str(padded), "--audio-start", "0.0"]
    assert probe_audio(padded).duration == pytest.approx(97 / 24 + 0.1, abs=0.001)


def test_separate_voice_wraps_the_engine(song, monkeypatch):
    monkeypatch.setattr(engine.VOCALS, "python", lambda: "/vocals/bin/python3")
    job = a2v(extra_params={"audio_start_seconds": 2, "separate_voice": True})

    args = argv(job, song)

    cut = args.index("--")
    wrapper, run = args[:cut], args[cut + 1:]
    assert wrapper[:2] == ["/vocals/bin/python3", "-P"]
    assert Path(wrapper[2]).name == "ltx_vocals_main.py" and Path(wrapper[2]).exists()
    assert wrapper[3:] == [
        "--model", "/separator", "--audio", str(song / "inputs/audio.wav"),
        "--start", "2.0", "--seconds", str(97 / 24),
        "--vocals", str(song / "vocals.wav"), "--rendered", str(song / "engine.mp4"),
        "--output", str(song / "output.mp4"),
    ]
    assert run == [
        *_common(song, "engine.mp4"), *SIZE, "--distilled",
        "--audio", str(song / "vocals.wav"), "--audio-start", "0.0",
    ]


@pytest.mark.parametrize("quality, count", [("fast", 1), ("high", 2)])
def test_audio_to_video_needs_no_extra_weights(quality, count):
    needed = _downloads(a2v(extra_params={"quality": quality}))
    assert [d.repo for d in needed] == [REPO] * count


def test_separator_weights_and_env_only_when_asked_for():
    plain = a2v()
    separate = a2v(extra_params={"separate_voice": True})

    assert BACKENDS["ltx"].companions_for(plain) == ()
    assert BACKENDS["ltx"].companions_for(separate) == (engine.VOCALS,)
    assert BACKENDS["ltx"].companions_for(a2v(extra_params={"separate_voice": False})) == ()
    separator = _downloads(separate)[-1]
    assert (separator.repo, separator.revision) == (
        SEPARATOR, "64cbfcb004e39430e5f584552c05949440ec39ce",
    )
    assert "model.safetensors" in separator.patterns


@pytest.mark.parametrize("kwargs, hint", [
    ({"extra_params": {"audio_start_seconds": 7.0}}, "10.00s"),
    ({"seconds": 12}, "10.00s"),
    ({"extra_params": {"audio_start_seconds": -1}}, "audio_start_seconds"),
    ({"negative_prompt": "blur"}, "quality"),
    ({"guidance_scale": 3}, "quality"),
    ({"strength": 0.5}, "strength"),
    ({"lora": '{"name": "style"}'}, "lora"),
    ({"control_type": "depth"}, "control_type"),
    ({"extra_params": {"topology": "two-stage"}}, "topology"),
    ({"extra_params": {"start_seconds": 1.0}}, "start_seconds"),
    ({"extra_params": {"end_seconds": 1.0}}, "end_seconds"),
    ({"extra_params": {"extend_seconds": 1.0}}, "extend_seconds"),
    ({"extra_params": {"direction": "after"}}, "direction"),
    ({"extra_params": {"separate_voice": "yes"}}, "separate_voice"),
])
def test_audio_to_video_refusals(kwargs, hint):
    with pytest.raises(InvalidRequest, match=hint):
        a2v(**kwargs)


def test_the_slice_may_overshoot_by_the_tolerance():
    a2v(audio_seconds=4.0)  # 97 frames = 4.042s
    with pytest.raises(InvalidRequest, match="3.98s"):
        a2v(audio_seconds=3.98)


@pytest.mark.parametrize("key, value", [("audio_start_seconds", 1.0), ("separate_voice", True)])
def test_audio_options_are_for_audio_to_video_only(key, value):
    with pytest.raises(InvalidRequest, match="a2v"):
        request(extra_params={key: value})
    with pytest.raises(ValidationError, match="default"):
        model(defaults={"extra_params": {key: value}})


def test_audio_alone_never_selects_the_mode():
    with pytest.raises(InvalidRequest, match="does not use audio"):
        request(("audio",))
    with pytest.raises(InvalidRequest, match="does not use audio"):
        request(("audio", "first_frame"))
    with pytest.raises(InvalidRequest, match="needs audio"):
        request(mode="a2v")


def test_audio_to_video_progress_spans_both_stages():
    parse = BACKENDS["ltx"].progress_parser(a2v())
    seen = [parse(_bar(d, 8)) for d in (0, 8)] + [parse(_bar(d, 3)) for d in (0, 3)]
    assert seen == [0, 47.5, 47.5, 95]


# Bar lines copied from real a2v runs (M5 Max, v0.18.0).
@pytest.mark.parametrize("quality, lines, expected", [
    ("fast", [
        "Denoising (ancestral):   0%|          | 0/8 [00:00<?, ?it/s]",
        "Denoising (ancestral):  88%|████████▊ | 7/8 [00:14<00:02,  2.22s/it]",
        "Denoising (ancestral):   0%|          | 0/3 [00:00<?, ?it/s]",
        "Denoising (ancestral):  67%|██████▋   | 2/3 [00:15<00:07,  7.80s/it]",
    ], [0, 41.5625, 47.5, 79.17]),
    ("high", [
        "Denoising (guided):   0%|          | 0/30 [00:00<?, ?it/s]",
        "Denoising (guided): 100%|██████████| 30/30 [05:01<00:00, 10.05s/it]",
        "Denoising:   0%|          | 0/3 [00:00<?, ?it/s]",
        "Denoising: 100%|██████████| 3/3 [00:21<00:00,  7.20s/it]",
    ], [0, 47.5, 47.5, 95]),
])
def test_progress_of_a_real_audio_to_video_log(quality, lines, expected):
    parse = BACKENDS["ltx"].progress_parser(a2v(extra_params={"quality": quality}))
    assert [parse(line) for line in lines] == pytest.approx(expected, abs=0.01)
