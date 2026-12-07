"""The real image env, no weights: every mflux class and keyword the image wrappers
use must exist in the installed mflux, and the installed version must be the pin.

Catches upstream API drift on a pin bump (mflux 0.24 dropped
Flux2Klein.generate_images and _encode_prompt_pair's batch_size). Opt-in,
because it needs the installed env:

    MLX_IMAGE_ENV=~/.local/share/mlx/venvs/image \
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_mflux_image_env.py -v
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from mlx_server.backends import BACKENDS, MFLUX_PIN

_ENV = os.environ.get("MLX_IMAGE_ENV")
pytestmark = pytest.mark.skipif(not _ENV, reason="set MLX_IMAGE_ENV to run")

_WRAPPER_DIR = Path(__file__).resolve().parent.parent / "mlx_server"

# Runs inside the image env. Prints one JSON report; the assertions live here.
_PROBE = r"""
import importlib, importlib.metadata, inspect, json, sys
sys.path.insert(0, sys.argv[1])
import _mflux_image_app as core
import flux3_wrapper, krea2_wrapper, moss_image_wrapper, qwen21_wrapper

def cls(path):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)

def params(fn):
    return sorted(inspect.signature(fn).parameters)

report = {"version": importlib.metadata.version("mflux"), "families": {}, "aliases": {}}
for w in (flux3_wrapper, krea2_wrapper, moss_image_wrapper, qwen21_wrapper):
    spec = w.SPEC
    args = core.build_parser(spec).parse_args(["--model", "x", "--port", "1"])
    c = cls(spec.model_class)
    report["families"][spec.label] = {
        "init": params(c.__init__), "generate": params(c.generate_image),
        "extra_fields": sorted(spec.extra_fields), "supports_edit": spec.supports_edit,
        "in_context_edit": spec.in_context_edit,
        "multi_reference": spec.max_reference_images is not None,
        "max_references": spec.max_reference_images,
        "negative_prompt": spec.supports_negative_prompt,
        "flag_kwargs": sorted({**spec.init_kwargs(args), **{k: 1 for k in ("bake_lora", "small_text_encoder")
                                                          if hasattr(args, k)}}),
    }

from mflux.models.common.config.model_config import ModelConfig
for alias in ("flux3-image-klein", "flux3-image-klein-base", "krea-2", "krea-2-raw", "moss-image", "qwen-image-2.1", "qwen-image-2.1-turbo"):
    report["aliases"][alias] = ModelConfig.from_name(alias).model_name

klein = cls("mflux.models.flux2.variants.txt2img.flux2_klein:Flux2Klein")
edit = cls("mflux.models.flux2.variants.edit.flux2_klein_edit:Flux2KleinEdit")
ideo = cls("mflux.models.ideogram4.variants.txt2img.ideogram4:Ideogram4")
import mflux.models.common.config.config as cfg
from mflux.models.flux3.latent_creator.flux3_reference_images import MAX_REFERENCES
report["flux3"] = {
    "max_references": MAX_REFERENCES,
    "txt_generate": params(cls("mflux.models.flux3.variants.txt2img.flux3_klein:Flux3Klein").generate_image),
    "edit_generate": params(cls("mflux.models.flux3.variants.edit.flux3_klein_edit:Flux3KleinEdit").generate_image),
}
report["mflux2"] = {
    "klein_generate": params(klein.generate_image),
    "encode_pair": params(klein._encode_prompt_pair),
    "edit_generate": params(edit.generate_image),
    "ideogram_generate": params(ideo.generate_image),
    "config_uses_tqdm": hasattr(cfg, "tqdm"),
}

from types import SimpleNamespace
from mflux.callbacks.callback_registry import CallbackRegistry
# mflux's real callback dispatch drives the wrappers' progress callback.
pushed = []
registry = CallbackRegistry()
registry.register(core.ProgressCallback(1, pushed.append))
config = SimpleNamespace(num_inference_steps=2, init_time_step=0)
ctx = registry.start(seed=1, prompt="p", config=config)
ctx.before_loop(None)
for t in range(2):
    ctx.in_loop(t, None, time_steps=range(2))
report["progress"] = [[e["step"], e["total"]] for e in pushed]
report["ideogram_reports_steps"] = "ctx.in_loop(" in inspect.getsource(ideo.generate_image)
import dataclasses
import _mflux_sliders as sliders
import mflux_ideogram_wrapper  # noqa: F401 - imports must work in this env
import mflux2_wrapper  # noqa: F401
from mflux.models.common.lora.mapping.lora_loader import LoRALoader

report["slider_loader"] = {name: params(getattr(LoRALoader, name)) for name in (
    "_apply_lora_with_mapping", "_build_pattern_mappings", "_get_target_module", "_replace_target_module")}
report["slider_models"] = {}
for family, path in (
    ("KREA2", "mflux.models.krea2.variants.txt2img.krea2:Krea2"),
    ("FLUX2", "mflux.models.flux2.variants.txt2img.flux2_klein:Flux2Klein"),
    ("FLUX2", "mflux.models.flux2.variants.edit.flux2_klein_edit:Flux2KleinEdit"),
    ("IDEOGRAM4", "mflux.models.ideogram4.variants.txt2img.ideogram4:Ideogram4"),
):
    spec = getattr(sliders, family)
    declared = {name for k in cls(path).__mro__ for name in getattr(k, "__annotations__", {})}
    report["slider_models"][path] = {
        "missing": sorted(set(spec.transformers) - declared),
        "targets": len(cls(spec.mapping).get_mapping()),
    }

# SeedVR2: the wrapper relies on mflux's preprocessing doing nothing at factor 1.
import tempfile
import numpy as np
from PIL import Image
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2
from mflux.models.seedvr2.variants.upscale.seedvr2_util import SeedVR2Util
pixels = np.random.default_rng(0).integers(0, 256, (80, 112, 3), np.uint8)
with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
    Image.fromarray(pixels).save(tmp, format="PNG")
    tmp.flush()
    processed, true_h, true_w = SeedVR2Util.preprocess_image(tmp.name, resolution=80)
back = np.array((processed[0].transpose(1, 2, 0) + 1) * 127.5)
report["seedvr2"] = {
    "generate": params(SeedVR2.generate_image), "init": params(SeedVR2.__init__),
    "shape": [true_h, true_w, *processed.shape], "max_diff": float(np.abs(back - pixels).max()),
    "aliases": {a: ModelConfig.from_name(a).model_name for a in ("seedvr2-3b", "seedvr2-7b")},
}
print(json.dumps(report))
"""


@pytest.fixture(scope="module")
def report() -> dict:
    python = Path(_ENV).expanduser() / "bin" / "python"
    out = subprocess.run([str(python), "-I", "-c", _PROBE, str(_WRAPPER_DIR)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_installed_mflux_is_the_pin(report):
    assert f"mflux=={report['version']}" == MFLUX_PIN
    for name in ("mflux", "mflux2", "mflux-ideogram", "krea2", "moss-image", "qwen-image-21", "flux3-klein", "seedvr2"):
        assert MFLUX_PIN in BACKENDS[name].packages


@pytest.mark.parametrize("label", ["flux3-klein", "krea2", "moss-image", "qwen-image-21"])
def test_family_accepts_every_kwarg_the_wrapper_sends(report, label):
    fam = report["families"][label]
    sent = {"seed", "prompt", "num_inference_steps", "guidance", "width", "height", *fam["extra_fields"]}
    if fam["negative_prompt"]:
        sent.add("negative_prompt")
    if fam["in_context_edit"]:  # one path or a list in `image_path`, however many references
        sent |= {"image_path", "edit_params"}
    elif fam["multi_reference"]:
        sent.add("image_paths")
    elif fam["supports_edit"]:
        sent |= {"image_path", "image_strength"}
    assert sent <= set(fam["generate"])
    init = {"model_config", "quantize", "model_path", "lora_paths", "lora_scales", *fam["flag_kwargs"]}
    assert init <= set(fam["init"])


def test_flux3_variants_match_the_unified_model(report):
    f = report["flux3"]
    assert f["max_references"] == report["families"]["flux3-klein"]["max_references"]
    shared = {"self", "seed", "prompt", "num_inference_steps", "width", "height", "guidance"}
    assert set(f["txt_generate"]) == shared
    assert set(f["edit_generate"]) == shared | {"image_paths"}


def test_progress_callback_works_with_mflux_dispatch(report):
    assert report["progress"] == [[1, 2], [2, 2]]


def test_ideogram_calls_the_step_callbacks(report):
    assert report["ideogram_reports_steps"]


def test_moss_has_no_edit_input(report):
    assert "image_path" not in report["families"]["moss-image"]["generate"]


def test_aliases_resolve(report):
    assert report["aliases"] == {
        "flux3-image-klein": "black-forest-labs/flux-3-image-klein",
        "flux3-image-klein-base": "black-forest-labs/flux-3-image-klein-base",
        "krea-2": "krea/Krea-2-Turbo",
        "krea-2-raw": "krea/Krea-2-Raw",
        "moss-image": "OpenMOSS-Team/MOSS-Image-SFT",
        "qwen-image-2.1": "Qwen/Qwen-Image-2.1",
        "qwen-image-2.1-turbo": "Qwen/Qwen-Image-2.1-Turbo",
    }


def test_mflux2_wrapper_surface(report):
    m = report["mflux2"]
    assert {"seed", "prompt", "num_inference_steps", "height", "width", "guidance",
            "image_path", "image_strength"} <= set(m["klein_generate"])
    # The negative-prompt patch replaces this method with exactly these keywords.
    assert set(m["encode_pair"]) == {"self", "prompt", "negative_prompt", "guidance"}
    assert "image_paths" in m["edit_generate"]
    assert "preset" in m["ideogram_generate"]
    assert m["config_uses_tqdm"]  # _BatchProgressTqdm hooks in there


def test_loader_internals_used_by_the_slider_bank(report):
    loader = report["slider_loader"]
    assert {"transformer", "weights", "scale", "pattern_mappings", "role", "bake_lora",
            "adapter_configs"} <= set(loader["_apply_lora_with_mapping"])
    assert loader["_build_pattern_mappings"] == ["targets"]
    assert loader["_get_target_module"] == ["target_path", "transformer"]
    assert loader["_replace_target_module"] == ["replacement_layer", "target_path", "transformer"]


def test_slider_families_match_the_model_classes(report):
    for path, model in report["slider_models"].items():
        assert model["missing"] == [] and model["targets"] > 0, path


def test_seedvr2_preprocessing_is_a_no_op_at_factor_1(report):
    r = report["seedvr2"]
    assert r["shape"] == [80, 112, 1, 3, 80, 112]   # no resize, no padding
    assert r["max_diff"] < 0.01
    assert {"seed", "image_path", "resolution"} <= set(r["generate"])
    assert "model_config" in r["init"]
    assert r["aliases"] == {"seedvr2-3b": "numz/SeedVR2_comfyUI", "seedvr2-7b": "numz/SeedVR2_comfyUI"}
