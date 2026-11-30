"""Turning request fields and uploaded media into a validated job."""
from __future__ import annotations

import pytest

from conftest import clip
from mlx_server.config import ModelConfig
from mlx_server.video.request import InvalidRequest, build_job_fields


@pytest.fixture
def model(fake_backend):
    return ModelConfig(
        name="vid", source="org/vid", backend="fake-video", memory_gb=5,
        video={
            "family": "basic",
            "loras": {
                "speed": {"path": "o/r:speed.safetensors", "scale": 0.5},
                "style": {"path": "o/r:style.safetensors"},
                "depth-ctl": {"path": "o/r:depth.safetensors"},
            },
            "default_loras": ["speed"],
            "control_loras": {"depth": "depth-ctl"},
        },
    )


def build(model, inputs=None, **fields):
    fields.setdefault("prompt", "a fox")
    return build_job_fields(model, fields, set(inputs or ()))


def error(model, inputs=None, **fields) -> str:
    with pytest.raises(InvalidRequest) as exc:
        build(model, inputs, **fields)
    return str(exc.value)


# ── defaults ───────────────────────────────────────────────────────────────

def test_text_only_request_gets_all_defaults(model):
    job = build(model)
    assert job["mode"] == "t2v"
    assert (job["width"], job["height"], job["fps"], job["num_frames"]) == (64, 48, 8, 9)
    assert isinstance(job["seed"], int)
    assert job["loras"] == [{"name": "speed", "scale": None}]


def test_model_defaults_win_over_engine_defaults(model):
    model.video.defaults.size = "128x64"
    model.video.defaults.fps = 16
    model.video.defaults.num_inference_steps = 4
    job = build(model)
    assert (job["width"], job["height"], job["fps"], job["num_inference_steps"]) == (128, 64, 16, 4)


def test_caller_wins_over_model_defaults(model):
    model.video.defaults.size = "128x64"
    job = build(model, size="96x96", seed="7")
    assert (job["width"], job["height"], job["seed"]) == (96, 96, 7)


# ── mode ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("inputs, mode", [
    ((), "t2v"),
    (("first_frame",), "i2v"),
    (("first_frame", "last_frame"), "flf2v"),
    (("source_video",), "v2v"),
    (("source_video", "mask"), "v2v"),
    (("reference_images",), "ref2v"),
])
def test_mode_follows_from_the_inputs(model, inputs, mode):
    assert build(model, inputs)["mode"] == mode


def test_control_video_selects_control_mode(model):
    job = build(model, ("control_video", "first_frame"), control_type="depth")
    assert (job["mode"], job["control_type"]) == ("control", "depth")


def test_explicit_mode_for_ambiguous_inputs(model):
    assert build(model, ("source_video",), mode="retake")["mode"] == "retake"


def test_unsized_mode_gets_no_size_and_refuses_one(model):
    job = build(model, ("source_video",), mode="retake")
    assert job.get("width") is None and job.get("num_frames") is None
    assert "size" in error(model, ("source_video",), mode="retake", size="64x48")


@pytest.mark.parametrize("inputs, fields, hint", [
    (("last_frame",), {}, "first_frame"),
    (("first_frame",), {"mode": "t2v"}, "first_frame"),
    ((), {"mode": "i2v"}, "first_frame"),
    ((), {"mode": "dance"}, "mode"),
    (("mask",), {}, "mask"),
    (("control_video",), {}, "control_type"),
    ((), {"control_type": "depth"}, "control_reference"),
])
def test_inputs_that_do_not_fit_are_rejected(model, inputs, fields, hint):
    assert hint in error(model, inputs, **fields)


def test_mode_the_model_lacks_is_rejected_with_the_alternatives(fake_backend):
    model = ModelConfig(
        name="o", source="s", backend="fake-video", memory_gb=1, video={"family": "other"},
    )
    message = error(model, ("first_frame",))
    assert "i2v" in message and "t2v" in message


@pytest.mark.parametrize("control_type", ["pose", "normals", "layout"])
def test_control_type_needs_engine_support_and_a_configured_lora(model, control_type):
    # pose: engine lacks it. normals: unknown. layout: no LoRA configured.
    assert control_type in error(model, ("control_video",), control_type=control_type)


# ── fields ─────────────────────────────────────────────────────────────────

def test_unknown_fields_are_rejected(model):
    assert "guidance" in error(model, guidance="3")


@pytest.mark.parametrize("field", ["guidance_scale", "strength"])
def test_fields_the_mode_does_not_support_are_rejected(model, field):
    assert field in error(model, **{field: "0.5"})


def test_mode_specific_field_is_accepted_in_its_mode(model):
    assert build(model, ("source_video",), strength="0.5")["strength"] == 0.5


@pytest.mark.parametrize("fields", [
    {"prompt": ""}, {"prompt": "   "}, {"prompt": "x" * 20001},
    {"size": "65x48"}, {"size": "big"}, {"size": "2048x2048"},
    {"size": "64x48", "width": "64"}, {"width": "64"},
    {"seconds": "0"}, {"seconds": "nan"}, {"seconds": "999"},
    {"num_frames": "10"}, {"num_frames": "9", "seconds": "1"},
    {"fps": "0"}, {"fps": "100"}, {"seed": "-1"}, {"seed": "1.5"},
    {"num_inference_steps": "0"}, {"num_inference_steps": "100000"},
])
def test_bad_values_are_rejected(model, fields):
    error(model, **fields)


@pytest.mark.parametrize("seconds, frames", [("1", 9), ("2", 17), ("0.1", 1), ("2.4", 17)])
def test_seconds_snap_to_the_frame_grid(model, seconds, frames):
    assert build(model, seconds=seconds)["num_frames"] == frames


def test_width_height_are_an_alternative_to_size(model):
    job = build(model, width="96", height="64")
    assert (job["width"], job["height"]) == (96, 64)


def test_json_numbers_are_accepted(model):
    assert build(model, seconds=2, seed=3)["num_frames"] == 17


# ── source length ──────────────────────────────────────────────────────────

def _v2v(model, duration, **fields):
    fields.setdefault("prompt", "a fox")
    return build_job_fields(
        model, fields, {"source_video"}, videos={"source_video": clip(duration)}
    )


def test_default_length_shrinks_to_a_short_source(model):
    model.video.defaults.seconds = 4
    assert _v2v(model, 2.2)["num_frames"] == 17  # 2.2 s hold 18 frames at 8 fps


def test_default_length_is_kept_for_a_long_source(model):
    assert _v2v(model, 60)["num_frames"] == 9


@pytest.mark.parametrize("fields", [{"seconds": 3}, {"num_frames": 25}])
def test_explicit_length_beyond_the_source_is_rejected(model, fields):
    with pytest.raises(InvalidRequest, match="source_video"):
        _v2v(model, 2.2, **fields)


def test_source_shorter_than_the_smallest_clip_is_rejected(model):
    with pytest.raises(InvalidRequest, match="too short"):
        _v2v(model, 0.0)


# ── loras and extra params ─────────────────────────────────────────────────

def test_requested_loras_are_added_to_the_defaults(model):
    job = build(model, lora='{"name": "style", "scale": 0.7}')
    assert job["loras"] == [
        {"name": "speed", "scale": None}, {"name": "style", "scale": 0.7},
    ]


def test_a_requested_default_lora_overrides_its_scale(model):
    job = build(model, lora='[{"name": "speed", "scale": 1}]')
    assert job["loras"] == [{"name": "speed", "scale": 1.0}]


@pytest.mark.parametrize("lora", [
    "nope", '{"name": "missing"}', '{"scale": 1}', '{"name": "style", "path": "/etc/x"}',
    '[{"name": "style"}, {"name": "style"}]', '{"name": "style", "scale": "big"}',
])
def test_bad_lora_values_are_rejected(model, lora):
    error(model, lora=lora)


def test_extra_params_are_typed_and_allow_listed(model):
    assert build(model, extra_params='{"behavior": "ok"}')["extra_params"] == {"behavior": "ok"}
    error(model, extra_params='{"shell": "rm"}')
    error(model, extra_params='{"behavior": 3}')
    error(model, extra_params="[1]")


@pytest.mark.parametrize("field", ["prompt", "negative_prompt"])
def test_text_with_a_null_byte_is_refused(model, field):
    # It could not be passed to an engine, and would only fail after downloads.
    assert field in error(model, **{field: "a\x00b"})
