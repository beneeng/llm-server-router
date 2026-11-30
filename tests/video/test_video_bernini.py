"""The bernini engine (Bernini-R 14B through bernini-r-mlx) and the small
command line we wrap around its Python functions."""
from __future__ import annotations

import subprocess
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest
from PIL import Image

from conftest import clip
from mlx_server.backends import BACKENDS
from mlx_server.config import ModelConfig
from mlx_server.video.downloads import Download
from mlx_server.video.engines import bernini_main
from mlx_server.video.media import probe
from mlx_server.video.request import InvalidRequest, build_job_fields
from mlx_server.video.schema import JobInputs, JobRequest

REPO = "mlx-community/Bernini-R-int4"
FILES = {"source_video": "source_video.mp4"}


@pytest.fixture(autouse=True)
def env_python(monkeypatch):
    monkeypatch.setattr(BACKENDS["bernini"], "python", lambda: "/env/bin/python3")


def model(**video) -> ModelConfig:
    return ModelConfig(
        name="bernini", source=REPO, backend="bernini", memory_gb=40,
        video={"family": "bernini-14b", **video},
    )


def request(inputs=(), refs: int = 0, **fields) -> JobRequest:
    m = model()
    fields.setdefault("prompt", "a fox")
    names = set(inputs) | ({"reference_images"} if refs else set())
    job = build_job_fields(
        m, fields, names, refs, videos={n: clip() for n in inputs},
    )
    files = {n: f"inputs/{FILES[n]}" for n in inputs}
    if refs:
        files["reference_images"] = [f"inputs/ref_{i}.png" for i in range(refs)]
    return JobRequest(
        id="video_" + "0" * 32, created_at=time.time(), model=m.name,
        snapshot=m.model_dump(), inputs=JobInputs(**files), **job,
    )


def argv(job: JobRequest) -> list[str]:
    return BACKENDS["bernini"].command(
        job.model_entry(), job, Path("/job"), Path("/job/output.mp4"),
        {REPO: Path("/weights"), "google/umt5-xxl": Path("/tok")},
    )


def parsed(job: JobRequest):
    """Our command line, read by the script it is meant for."""
    command = argv(job)
    assert command[:2] == ["/env/bin/python3", "-P"]
    assert command[2].endswith("engines/bernini_main.py")
    return bernini_main.parser().parse_args(command[3:])


# ── engine ─────────────────────────────────────────────────────────────────

def test_registered_with_commit_pinned_env():
    backend = BACKENDS["bernini"]
    assert (backend.kind, backend.env) == ("job", "bernini")
    pinned = {p.split(" @ ")[0]: p for p in backend.packages if "git+" in p}
    assert pinned["mlx-video"].endswith("@87db56a51758fefb748a359b90a5283bb8ba4837")
    assert pinned["bernini-r-mlx"].endswith("@9d2d5e0e913a87e90021287749af603706f7d740")


def test_default_clip():
    job = request(refs=1)
    assert (job.mode, job.width, job.height, job.fps, job.num_frames) == (
        "ref2v", 832, 480, 16, 49,
    )


@pytest.mark.parametrize("fields, hint", [
    ({"fps": 24}, "fps"), ({"num_frames": 85}, "num_frames"),
])
def test_limits(fields, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(refs=1, **fields)


@pytest.mark.parametrize("inputs, refs, extra, hint", [
    (("source_video",), 0, {"omega_video": 2.0}, "reference"),
    (("source_video",), 0, {"omega_image": 2.0}, "reference"),
    ((), 1, {"omega_video": 2.0}, "omega_video"),
    (("source_video",), 1, {"eta": 0.2}, "eta"),
])
def test_guidance_options_that_would_have_no_effect_are_refused(inputs, refs, extra, hint):
    with pytest.raises(InvalidRequest, match=hint):
        request(inputs, refs, extra_params=extra)


def test_downloads_weights_and_the_tokenizer_it_looks_up_by_name():
    job = request(refs=1)
    weights, tokenizer = BACKENDS["bernini"].downloads(job.model_entry(), job)
    assert weights == Download(REPO, "cde3acb70d220f8f4ae29cf844108bddcde0376d")
    # Unpinned on purpose: the engine asks for the default branch, offline.
    assert (tokenizer.repo, tokenizer.revision) == ("google/umt5-xxl", None)
    assert "tokenizer.json" in tokenizer.patterns
    assert not any(p.endswith(".bin") or "*" in p for p in tokenizer.patterns)


def test_command_for_a_reference_edit():
    args = parsed(request(
        ("source_video",), 2, seed=9, num_inference_steps=20, prompt="-dash",
        negative_prompt="blur", extra_params={"omega_video": 2.5, "omega_text": 5},
    ))
    assert (args.model, args.output) == (Path("/weights"), Path("/job/output.mp4"))
    assert (args.prompt, args.negative_prompt) == ("-dash", "blur")
    assert (args.width, args.height, args.frames, args.steps, args.seed) == (832, 480, 49, 20, 9)
    assert args.video == Path("/job/inputs/source_video.mp4")
    assert args.reference == [Path("/job/inputs/ref_0.png"), Path("/job/inputs/ref_1.png")]
    assert (args.omega_video, args.omega_image, args.omega_text) == (2.5, None, 5.0)


def test_command_defaults_to_forty_steps():
    assert parsed(request(refs=1)).steps == 40


@pytest.mark.parametrize("line, percent", [
    ("[bernini] step 0/40", 0), ("[bernini] step 20/40", 47.5),
    ("[bernini] step 40/40", 95), ("[bernini] loading", None),
])
def test_progress(line, percent):
    assert BACKENDS["bernini"].parse_progress(line) == percent


# ── the wrapper script ─────────────────────────────────────────────────────

def test_source_video_is_resampled_cropped_and_cut(tmp_path):
    source, prepared = tmp_path / "s.mp4", tmp_path / "p.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=size=640x360:rate=24:duration=3", "-pix_fmt", "yuv420p", str(source)],
        check=True,
    )

    bernini_main.prepare_video(source, prepared, 832, 480, frames=17)

    info = probe(prepared)
    # 17 frames at 16 fps: about the first second, not the whole source sped up.
    assert (info.width, info.height, info.frames, info.fps) == (832, 480, 17, 16)


def test_short_source_video_is_an_error(tmp_path):
    source = tmp_path / "s.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=size=64x64:rate=16:duration=0.5", "-pix_fmt", "yuv420p", str(source)],
        check=True,
    )
    with pytest.raises(SystemExit, match="17 frames"):
        bernini_main.prepare_video(source, tmp_path / "p.mp4", 64, 64, frames=17)


def test_reference_is_letterboxed_not_stretched(tmp_path):
    source, prepared = tmp_path / "r.png", tmp_path / "p.png"
    Image.new("RGB", (100, 100), (255, 0, 0)).save(source)

    bernini_main.prepare_reference(source, prepared, 200, 100)

    image = Image.open(prepared)
    assert image.size == (200, 100)
    assert image.getpixel((100, 50)) == (255, 0, 0)
    assert image.getpixel((5, 50)) == (255, 255, 255)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(64, 64)]
        self.freqs = mx.ones((4,))  # computed, never stored (like the Wan model)


def _upstream_loader(model_path, config, quantization=None, loras=None):
    """What mlx-video does: quantize if told to, then load without checking."""
    m = TinyModel()
    if quantization:
        nn.quantize(m, **quantization)
    m.load_weights(list(mx.load(str(model_path)).items()), strict=False)
    return m


def _stored(tmp_path, quantize: bool, drop: str | None = None) -> Path:
    m = TinyModel()
    if quantize:
        nn.quantize(m, bits=4, group_size=64)
    from mlx.utils import tree_flatten

    weights = {k: v for k, v in tree_flatten(m.parameters()) if k not in ("freqs", drop)}
    path = tmp_path / "w.safetensors"
    mx.save_safetensors(str(path), weights)
    return path


QUANT = {"bits": 4, "group_size": 64}


@pytest.mark.parametrize("stored_quantized, quantization", [(True, QUANT), (False, None)])
def test_loader_passes_the_pack_quantization(tmp_path, stored_quantized, quantization):
    path = _stored(tmp_path, stored_quantized)
    load = bernini_main.checked_loader(_upstream_loader, quantization)
    # The caller (bernini-r-mlx) always passes None for the quantization.
    assert load(path, None, None) is not None


@pytest.mark.parametrize("stored_quantized, quantization, drop", [
    (True, None, None),            # the upstream bug: int4 weights, plain model
    (False, QUANT, None),
    (False, None, "blocks.0.weight"),
])
def test_loader_refuses_weights_that_do_not_fit(tmp_path, stored_quantized, quantization, drop):
    path = _stored(tmp_path, stored_quantized, drop)
    load = bernini_main.checked_loader(_upstream_loader, quantization)
    with pytest.raises(RuntimeError, match="do not match"):
        load(path, None, None)


def test_every_denoising_step_is_reported(capsys):
    class Scheduler:
        def step(self, noise, t, latent):
            return latent + noise

    bernini_main.report_progress(Scheduler, total=2)
    s = Scheduler()
    first = s.step(mx.ones(1), 1.0, mx.zeros(1))
    s.step(mx.ones(1), 0.5, first)

    assert capsys.readouterr().out.splitlines() == ["[bernini] step 1/2", "[bernini] step 2/2"]


@pytest.fixture
def fake_engine_modules(monkeypatch):
    """Stand-ins for bernini_r_mlx and mlx_video, which live in the engine env."""
    calls: list[tuple] = []
    pipeline = types.ModuleType("bernini_r_mlx.pipeline_mlx")
    for name in ("r2v", "v2v", "rv2v"):
        setattr(pipeline, name, lambda *a, _n=name, **kw: calls.append((_n, a, kw)))
    package = types.ModuleType("bernini_r_mlx")
    package.pipeline_mlx = pipeline
    utils = types.ModuleType("mlx_video.models.wan_2.utils")
    utils.load_wan_model = _upstream_loader

    class Scheduler:
        def step(self, noise, t, latent):
            return latent

    scheduler = types.ModuleType("mlx_video.models.wan_2.scheduler")
    scheduler.FlowUniPCScheduler = Scheduler
    for module in (package, pipeline, utils, scheduler):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for parent in ("mlx_video", "mlx_video.models", "mlx_video.models.wan_2"):
        monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    monkeypatch.setattr(bernini_main, "prepare_video", lambda s, d, *a, **k: d.write_text("v"))
    monkeypatch.setattr(bernini_main, "prepare_reference", lambda s, d, *a: d.write_text("r"))
    return calls, utils


@pytest.mark.parametrize("video, refs, function", [
    (False, 1, "r2v"), (True, 0, "v2v"), (True, 2, "rv2v"),
])
def test_inputs_choose_the_pipeline_function(
    tmp_path, monkeypatch, fake_engine_modules, video, refs, function
):
    calls, utils = fake_engine_modules
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text('{"quantization": {"bits": 4, "group_size": 64}}')
    args = ["--model", str(tmp_path), "--prompt=p", "--width", "64", "--height", "48",
            "--frames", "9", "--steps", "3", "--seed", "1", "--output", "out.mp4",
            "--omega-text", "5"]
    if video:
        args += ["--video", "s.mp4"]
    for i in range(refs):
        args += ["--reference", f"r{i}.png"]

    bernini_main.main(args)

    [(name, positional, kwargs)] = calls
    assert name == function
    assert positional == (tmp_path, "p")
    assert kwargs["seed"] == 1 and kwargs["steps"] == 3 and kwargs["omega_TI"] == 5.0
    assert kwargs["output_path"] == "out.mp4"
    assert ("source_video" in kwargs) == video
    assert len(kwargs.get("reference_images") or []) == refs
    assert "omega_V" not in kwargs  # not given: the engine's default applies
    assert utils.load_wan_model is not _upstream_loader  # patched


@pytest.mark.parametrize("extra", [{"omega_text": -1}, {"eta": 2.0}])
def test_guidance_out_of_range(extra):
    with pytest.raises(InvalidRequest):
        request(refs=1, extra_params=extra)
