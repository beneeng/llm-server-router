"""The mlxgen engine: capabilities, config checks, downloads, argv, progress."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from conftest import clip
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig
from mlx_server.video.downloads import Download
from mlx_server.video.request import InvalidRequest, build_job_fields
from mlx_server.video.schema import JobInputs, JobRequest

I2V = "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit"
T2V = "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit"
VACE = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
BERNINI = "AbstractFramework/bernini-r-1.3B-diffusers-bf16"
SOURCES = {"wan-i2v": I2V, "wan-t2v": T2V, "wan-vace": VACE, "bernini-1.3b": BERNINI}
LIGHTNING = {
    "high": "lightx2v/Wan2.2-Lightning:I2V/high_noise_model.safetensors",
    "low": "lightx2v/Wan2.2-Lightning:I2V/low_noise_model.safetensors",
}


@pytest.fixture(autouse=True)
def env_python(monkeypatch):
    """No env is installed in tests; only the interpreter's location matters."""
    monkeypatch.setattr(BACKENDS["mlxgen"], "python", lambda: "/env/bin/python3")


def model(family: str, **video) -> ModelConfig:
    return ModelConfig(
        name=family, source=SOURCES[family], backend="mlxgen", memory_gb=40,
        video={"family": family, **video},
    )


# As stored by the API: the suffix reflects the content.
FILES = {
    "first_frame": "first_frame.png", "last_frame": "last_frame.png",
    "source_video": "source_video.mp4", "control_video": "control_video.mp4",
    "mask": "mask.png",
}


def request(m: ModelConfig, inputs=(), refs: int = 0, **fields) -> JobRequest:
    fields.setdefault("prompt", "a fox")
    names = set(inputs) | ({"reference_images"} if refs else set())
    job = build_job_fields(m, fields, names, refs)
    files = {name: f"inputs/{FILES[name]}" for name in inputs}
    if refs:
        files["reference_images"] = [f"inputs/ref_{i}.png" for i in range(refs)]
    return JobRequest(
        id="video_" + "0" * 32, created_at=time.time(), model=m.name,
        snapshot=m.model_dump(), inputs=JobInputs(**files), **job,
    )


def argv(m: ModelConfig, req: JobRequest, repos=None) -> list[str]:
    backend = BACKENDS["mlxgen"]
    return backend.command(m, req, Path("/job"), Path("/job/output.mp4"), repos or {})


def option(args: list[str], name: str) -> list[str]:
    """Values following `name` up to the next option."""
    values = []
    for value in args[args.index(name) + 1:]:
        if value.startswith("--"):
            break
        values.append(value)
    return values


# ── registry and capabilities ──────────────────────────────────────────────

def test_registered_with_pinned_isolated_env():
    backend = BACKENDS["mlxgen"]
    assert (backend.kind, backend.env) == ("job", "mlxgen")
    assert backend.packages == ("mlx-gen==0.40.4",)


@pytest.mark.parametrize("family, modes", [
    ("wan-i2v", {"i2v", "flf2v"}),
    ("wan-t2v", {"t2v", "v2v"}),
    ("wan-vace", {"t2v", "ref2v", "v2v", "control"}),
    ("bernini-1.3b", {"ref2v", "v2v"}),
])
def test_modes_per_family(family, modes):
    m = model(family)
    assert set(m.resolve_backend().capabilities(m).modes) == modes


def test_vace_controls_need_no_lora():
    m = model("wan-vace")
    job = request(m, ("control_video",), control_type="depth")
    assert job.mode == "control"


def test_default_clip_is_480p_16fps():
    job = request(model("wan-i2v"), ("first_frame",))
    assert (job.width, job.height, job.fps, job.num_frames) == (832, 480, 16, 81)


@pytest.mark.parametrize("fields, hint", [
    ({"fps": "12.5"}, "integer"),
    ({"num_frames": "80"}, "num_frames"),
    ({"size": "830x480"}, "multiples of 16"),
])
def test_wan_limits(fields, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(model("wan-i2v"), ("first_frame",), **fields)


@pytest.mark.parametrize("family, accepted", [("wan-t2v", False), ("wan-vace", True)])
def test_only_vace_takes_a_video_mask(family, accepted):
    m = model(family)
    build = lambda: build_job_fields(  # noqa: E731
        m, {"prompt": "x", "num_frames": 17}, {"source_video", "mask"},
        videos={"source_video": clip(), "mask": clip()},
    )
    if accepted:
        assert build()["mode"] == "v2v"
    else:
        with pytest.raises(InvalidRequest, match="still image"):
            build()


def test_vace_video_mask_must_cover_the_clip():
    with pytest.raises(InvalidRequest, match="mask"):
        build_job_fields(
            model("wan-vace"), {"prompt": "x", "num_frames": 33}, {"source_video", "mask"},
            videos={"source_video": clip(), "mask": clip(0.5)},
        )


def test_bernini_takes_at_most_eight_references():
    m = model("bernini-1.3b")
    assert request(m, refs=8).mode == "ref2v"
    with pytest.raises(InvalidRequest, match="8"):
        request(m, refs=9)


def test_extra_params_with_choices():
    m = model("wan-i2v")
    job = request(m, ("first_frame",), extra_params='{"resize_mode": "pad"}')
    assert job.extra_params == {"resize_mode": "pad"}
    with pytest.raises(InvalidRequest, match="resize_mode"):
        request(m, ("first_frame",), extra_params='{"resize_mode": "zoom"}')


# ── config checks ──────────────────────────────────────────────────────────

def test_default_extra_params_apply_and_can_be_overridden():
    m = model("wan-i2v", defaults={"extra_params": {"flow_shift": 5, "solver": "euler"}})
    job = request(m, ("first_frame",), extra_params='{"solver": "unipc"}')
    assert job.extra_params == {"flow_shift": 5, "solver": "unipc"}


@pytest.mark.parametrize("family, video, hint", [
    ("wan-i2v", {"loras": {"a": {"path": "o/r:a.safetensors"}}}, "high"),
    ("wan-t2v", {"loras": {"a": {"path": "o/r:a.safetensors"}}}, "high"),
    ("bernini-1.3b", {"loras": {"a": {"path": "o/r:a.safetensors"}}}, "LoRA"),
    ("wan-vace", {"loras": {"a": {"path": "o/r:a.safetensors"}}}, "LoRA"),
    ("wan-i2v", {"loras": {"a": {"high": "bad", "low": "bad"}}}, "LoRA"),
    ("wan-i2v", {"defaults": {"extra_params": {"nope": 1}}}, "nope"),
    ("wan-i2v", {"defaults": {"strength": 0.5}}, "strength"),
])
def test_config_mistakes_fail_at_load(family, video, hint):
    with pytest.raises(ValidationError, match=hint):
        model(family, **video)


# ── downloads ──────────────────────────────────────────────────────────────

def test_downloads_pin_the_tested_revisions():
    m = model(
        "wan-i2v", loras={"lightning": LIGHTNING}, default_loras=["lightning"],
    )
    needed = BACKENDS["mlxgen"].downloads(m, request(m, ("first_frame",)))
    assert needed[0] == Download(I2V, "1a17fbea2649c576de844e08e79fe56296751efa")
    assert needed[1:] == [
        Download("lightx2v/Wan2.2-Lightning", "18bccf8884ec0a078eed79785eb4ef13ea16ce1e",
                 ("I2V/high_noise_model.safetensors",)),
        Download("lightx2v/Wan2.2-Lightning", "18bccf8884ec0a078eed79785eb4ef13ea16ce1e",
                 ("I2V/low_noise_model.safetensors",)),
    ]


# ── argv ───────────────────────────────────────────────────────────────────

def test_start_and_end_frame_argv():
    m = model("wan-i2v")
    job = request(m, ("first_frame", "last_frame"), seed=5, prompt="-leading dash",
                  guidance_scale=3, num_inference_steps=20, negative_prompt="blurry")

    args = argv(m, job)

    assert args[0] == "/env/bin/mlxgen-generate-wan"
    assert option(args, "--model") == [I2V]
    assert "--prompt=-leading dash" in args and "--negative-prompt=blurry" in args
    assert option(args, "--image-path") == ["/job/inputs/first_frame.png"]
    assert option(args, "--last-image") == ["/job/inputs/last_frame.png"]
    assert option(args, "--output") == ["/job/output.mp4"]
    for name, value in (("--width", "832"), ("--height", "480"), ("--frames", "81"),
                        ("--fps", "16"), ("--seed", "5"), ("--guidance", "3.0"),
                        ("--steps", "20"), ("--canvas-policy", "exact-resize"),
                        ("--resize-mode", "crop")):
        assert option(args, name) == [value], name
    assert {"--json-events", "--no-prompt-cache", "--low-ram"} <= set(args)
    assert "--lora-paths" not in args


def test_low_ram_can_be_switched_off():
    m = model("wan-i2v")
    job = request(m, ("first_frame",), extra_params={"low_ram": False})
    assert "--low-ram" not in argv(m, job)


def test_a14b_lora_pairs_target_both_experts():
    m = model("wan-i2v", loras={"lightning": {**LIGHTNING, "scale": 0.9}},
              default_loras=["lightning"])
    repos = {"lightx2v/Wan2.2-Lightning": Path("/snap")}

    args = argv(m, request(m, ("first_frame",)), repos)

    assert option(args, "--lora-paths") == [
        "/snap/I2V/high_noise_model.safetensors", "/snap/I2V/low_noise_model.safetensors",
    ]
    assert option(args, "--lora-scales") == ["0.9", "0.9"]
    assert option(args, "--lora-target-roles") == [
        "high_noise_transformer", "low_noise_transformer",
    ]


def test_masked_video_to_video_argv():
    m = model("wan-t2v")
    job = request(m, ("source_video", "mask"), strength=0.7)

    args = argv(m, job)

    assert option(args, "--video-path") == ["/job/inputs/source_video.mp4"]
    assert option(args, "--video-mask-path") == ["/job/inputs/mask.png"]
    assert option(args, "--video-strength") == ["0.7"]
    assert option(args, "--solver") == ["unipc"]
    assert "--canvas-policy" not in args and "--image-path" not in args


def test_vace_control_repaints_from_the_control_video():
    m = model("wan-vace")
    args = argv(m, request(m, ("control_video",), control_type="depth", refs=0))
    assert option(args, "--video-path") == ["/job/inputs/control_video.mp4"]
    assert option(args, "--vace-masked-region") == ["repaint"]
    assert "--video-mask-path" not in args and "--solver" not in args


@pytest.mark.parametrize("inputs, region", [
    (("source_video",), "repaint"),
    (("source_video", "mask"), "generate"),
])
def test_vace_edit_region_depends_on_the_mask(inputs, region):
    m = model("wan-vace")
    assert option(argv(m, request(m, inputs)), "--vace-masked-region") == [region]


def test_vace_references_and_scale():
    m = model("wan-vace")
    args = argv(m, request(m, refs=2, extra_params={"conditioning_scale": 0.8}))
    assert [args[i + 1] for i, a in enumerate(args) if a == "--reference-image"] == [
        "/job/inputs/ref_0.png", "/job/inputs/ref_1.png",
    ]
    assert option(args, "--conditioning-scale") == ["0.8"]
    assert "--video-path" not in args


def test_bernini_reference_edit_argv():
    m = model("bernini-1.3b")
    args = argv(m, request(m, ("source_video",), refs=1,
                           extra_params={"source_guidance": 2.0}))
    assert option(args, "--video-path") == ["/job/inputs/source_video.mp4"]
    assert option(args, "--reference-image") == ["/job/inputs/ref_0.png"]
    assert option(args, "--source-guidance") == ["2.0"]
    assert not {"--canvas-policy", "--resize-mode", "--solver", "--lora-paths"} & set(args)


# ── progress ───────────────────────────────────────────────────────────────

def _event(phase: str, progress: float) -> str:
    return json.dumps({"type": "runtime", "phase": phase, "progress": progress})


@pytest.mark.parametrize("line, percent", [
    (_event("start", 0.0), 0),
    (_event("denoise", 0.5), 47.5),
    (_event("generated", 1.0), 95),
    (_event("save", 1.0), 97),
    (_event("complete", 1.0), 99),
    (_event("failed", 0.3), None),
    ("Saving video to: x.mp4", None),
    ('{"type": "other", "progress": 1}', None),
    ("{not json", None),
])
def test_progress_from_json_events(line, percent):
    assert BACKENDS["mlxgen"].parse_progress(line) == percent


def _bernini(inputs=(), refs=0, source=None, **fields):
    m = model("bernini-1.3b")
    fields.setdefault("prompt", "x")
    names = set(inputs) | ({"reference_images"} if refs else set())
    videos = {n: source or clip() for n in inputs}
    return build_job_fields(m, fields, names, refs, videos=videos)


@pytest.mark.parametrize("kwargs", [
    {"refs": 1, "num_frames": 17},
    {"refs": 1, "seconds": 1},
    {"inputs": ("source_video",), "source": clip(1.0)},
    {"inputs": ("source_video",), "num_frames": 21, "num_inference_steps": 13},
])
def test_bernini_needs_25_frames_beyond_twelve_steps(kwargs):
    with pytest.raises(InvalidRequest, match="25 frames"):
        _bernini(**kwargs)


def test_bernini_short_smoke_runs_are_allowed_with_few_steps():
    assert _bernini(refs=1, num_frames=17, num_inference_steps=12)["num_frames"] == 17


def test_bernini_edit_length_follows_a_short_source():
    assert _bernini(("source_video",), source=clip(2.0))["num_frames"] == 29


def test_bernini_edit_longer_than_the_source_is_refused():
    with pytest.raises(InvalidRequest, match="source_video"):
        _bernini(("source_video",), source=clip(2.0), num_frames=81)


@pytest.mark.parametrize("fields", [{"size": "832x480"}, {"width": 832, "height": 480}])
def test_bernini_takes_the_canvas_of_an_edit_from_the_source(fields):
    with pytest.raises(InvalidRequest, match="size"):
        _bernini(("source_video",), **fields)


def test_bernini_edit_sends_no_canvas_to_the_engine():
    m = model("bernini-1.3b")
    job = request(m, ("source_video",), num_frames=33)
    assert job.width is None and job.height is None and job.num_frames == 33
    args = argv(m, job)
    assert "--width" not in args and "--height" not in args
    assert option(args, "--frames") == ["33"]


def test_resize_mode_needs_something_to_resize():
    with pytest.raises(InvalidRequest, match="resize_mode"):
        request(model("wan-t2v"), extra_params={"resize_mode": "pad"})


def test_resize_mode_for_a_source_video():
    job = request(model("wan-t2v"), ("source_video",), extra_params={"resize_mode": "pad"})
    assert job.extra_params["resize_mode"] == "pad"


@pytest.mark.parametrize("family, extra", [
    ("wan-i2v", {"flow_shift": 0}), ("wan-i2v", {"flow_shift": -1.0}),
    ("wan-i2v", {"guidance_2": -1}), ("wan-vace", {"conditioning_scale": -0.5}),
    ("bernini-1.3b", {"source_guidance": -1}),
    ("wan-i2v", {"flow_shift": 10**400}),
])
def test_extra_params_out_of_range(family, extra):
    inputs = ("first_frame",) if family == "wan-i2v" else ()
    refs = 1 if family.startswith("bernini") else 0
    with pytest.raises(InvalidRequest):
        request(model(family), inputs, refs=refs, extra_params=extra)
