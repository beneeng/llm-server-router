"""Backend registry — the single source of truth for serving engines.

A *backend* bundles everything that makes one serving engine distinct:
  - the Python environment it runs in (`env`: the main tool venv, or an isolated
    venv whose name doubles as the `mlx install <env>` target)
  - the pip packages that env needs (`packages`)
  - the wrapper script launched as a subprocess (`wrapper`)
  - what it can do (`modalities`, `accepts_image_input`)
  - how its subprocess argv is built (`build_args` / `extra_flags`)
  - any router-side request rewriting it requires (`transform_request`)

Models reference a backend by name (`backend: mlx-vlm` in models.yaml). Adding a
new modality is a new `Backend` subclass + a wrapper file — no central dispatch
to edit. `config.py`, `manager.py`, `cli.py`, and `router.py` all read from
`BACKENDS` rather than branching on modality themselves.

Engines that run one process per request instead of a server (video) subclass
`JobBackend`; both base classes live in backend_base.py.

`manager` is imported lazily inside methods to avoid an import cycle
(config → backends → manager → config).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from .audio_backends import AceStep, Auk, MlxAudioHiggs, SeedVc, Yue2
from .backend_base import Backend, JobBackend
from .video.engines.bernini import Bernini
from .video.engines.h3 import H3
from .video.engines.ltx import Ltx
from .video.engines.mlxgen import MlxGen

if TYPE_CHECKING:
    from .config import ModelConfig


class MlxLm(Backend):
    """Text-only LLMs via mlx_lm.server (+ ThinkingBudgetProcessor patch)."""

    name = "mlx-lm"
    env = "main"
    wrapper = "mlx_lm_wrapper.py"
    modalities = frozenset({"text"})
    accepts_image_input = False

    def extra_flags(self, model: "ModelConfig") -> list[str]:
        return ["--trust-remote-code"]

    def transform_request(self, body: dict, model: "ModelConfig") -> None:
        # Pi sends enable_thinking as a top-level field (thinkingFormat="qwen"),
        # which mlx_lm.server ignores. For False we must move it into
        # chat_template_kwargs so the tokenizer actually suppresses thinking.
        # For True we leave it top-level — moving it would trigger prefill.
        if body.get("enable_thinking") is False:
            chat_kwargs = body.get("chat_template_kwargs") or {}
            chat_kwargs["enable_thinking"] = False
            body["chat_template_kwargs"] = chat_kwargs
            del body["enable_thinking"]


class MlxVlm(Backend):
    """Vision-language / thinking text models via mlx_vlm.server."""

    name = "mlx-vlm"
    metrics_path = "/v1/metrics"
    env = "main"
    wrapper = "mlx_vlm_wrapper.py"
    modalities = frozenset({"text"})
    accepts_image_input = True

    def extra_flags(self, model: "ModelConfig") -> list[str]:
        flags = ["--trust-remote-code"]
        if model.thinking:
            flags.append("--enable-thinking")
        return flags

    # Per-model cap for the on-disk APC tier. mlx-vlm defaults APC_DISK_MAX_GB
    # to 0 (unbounded) when unset, which let the cache fill the entire disk
    # (observed: 1.2TB across 7 models). LRU-evicted once a model's shard
    # directory exceeds this.
    APC_DISK_MAX_GB = 100

    def env_vars(self, model: "ModelConfig") -> dict[str, str]:
        # Automatic Prefix Caching (mlx-vlm >=0.5): hash-based, block-level KV
        # reuse across requests with LRU+refcount eviction. APC_DISK_PATH adds
        # an SSD tier so a warm cache survives this model's process being
        # stopped/evicted, not just concurrent requests within one run.
        from .manager import STATE_DIR

        return {
            "APC_ENABLED": "1",
            "APC_DISK_PATH": str(STATE_DIR / "apc" / model.name),
            "APC_DISK_MAX_GB": str(self.APC_DISK_MAX_GB),
        }

    def transform_request(self, body: dict, model: "ModelConfig") -> None:
        # mlx_vlm.server understands enable_thinking and thinking_budget natively.
        # Rename thinking_token_budget (our internal field) to thinking_budget,
        # unless MTP is active — mlx_vlm rejects thinking_budget with a draft model.
        if "thinking_token_budget" in body:
            if model.mtp:
                body.pop("thinking_token_budget")
            else:
                body["thinking_budget"] = body.pop("thinking_token_budget")
        # Per-model remap of the reasoning effort for templates with a fixed value
        # set. mlx-vlm reads it from `reasoning_effort` or `reasoning.effort` and
        # normalizes with strip().lower(), so match the same way.
        if model.reasoning_effort_map:
            remap = {k.strip().lower(): v for k, v in model.reasoning_effort_map.items()}
            holders = [(body, "reasoning_effort")]
            if isinstance(body.get("reasoning"), dict):
                holders.append((body["reasoning"], "effort"))
            for holder, key in holders:
                val = holder.get(key)
                if isinstance(val, str) and val.strip().lower() in remap:
                    holder[key] = remap[val.strip().lower()]
        # mlx_vlm does not use chat_template_kwargs — strip it so the server
        # doesn't choke on an unrecognised field.
        body.pop("chat_template_kwargs", None)


class MlxVlmDsv4(MlxVlm):
    """DeepSeek-V4 via mlx_vlm.server with DeepSeek's own prompt encoder.

    The checkpoint's chat template is a stub without tools; the wrapper swaps in
    the reference encoder and a DSML tool parser (see mlx_vlm_dsv4_wrapper.py).
    Text-only.
    """

    name = "mlx-vlm-dsv4"
    wrapper = "mlx_vlm_dsv4_wrapper.py"
    accepts_image_input = False

    def transform_request(self, body: dict, model: "ModelConfig") -> None:
        super().transform_request(body, model)
        # The stub chat template carries no tool markers, so the parser cannot
        # be inferred from it; select the DSML parser explicitly.
        if body.get("tools"):
            body.setdefault("tool_parser", "deepseek_v4_dsml")


class Mtplx(Backend):
    """Qwen3.8-Flash-Next and Inkling 2 Mini via MTPLX (native speculative decoding, isolated env).

    MTPLX is its own OpenAI-compatible server, so there is no wrapper script: the
    subprocess is `mtplx serve`, which execs into the server (the pid we track is
    the server). For Flash-Next the 29.8 GiB n-gram table is streamed from SSD by
    MTPLX itself, so resident weights stay at ~77 GB. The model must already be
    downloaded (`hf download <repo>`): a first-start download would blow the port
    timeout. Pinned because the CLI flags and the pack contract change between
    releases; after a bump run `mlx install mtplx`, an existing env is not
    upgraded on model start.
    """

    name = "mtplx"
    metrics_path = "/metrics"
    env = "mtplx"
    packages = ("mtplx==2.13.3",)
    modalities = frozenset({"text"})
    accepts_image_input = True

    # Soft cap for the persistent session cache (MTPLX's default is "auto", up to
    # 100 GB per model, written under ~/.mtplx). Same reasoning as APC_DISK_MAX_GB.
    SESSION_CACHE_MAX = "32GB"

    # MTPLX's memory guard aborts a prefill when free pages (not "available":
    # file cache does not count) are under a floor while swap/compressor grow.
    # Default floor is max(1 GiB, 2.5% RAM, wired/16) = ~6 GiB on this 128 GB Mac
    # with ~90 GB wired, which trips on healthy prefills when macOS keeps few
    # free pages. The shed floor (where idle caches are released first) stays at
    # its default of 2x abort. Lower = fewer refusals, less safety margin: MTPLX
    # documents kernel panics at ~0.01 GiB free, so keep this well above that.
    ABORT_FLOOR = "1GiB"

    # The guard's swap-growth line (shipped: 64 MiB/s, a constant, not an env var)
    # aborted a healthy prefill at ~65 MiB/s. Raised via mtplx_patch/sitecustomize.py.
    # Documented crashes swapped far slower (~16 MiB/s) but ran the compressor at
    # 170-340 MiB/s, which keeps its own, untouched rule. NET_SWAP additionally
    # nets swap growth against compressor shrinkage (compressed pages moving to
    # swap free RAM, they do not consume it); see the patch module docstring.
    SWAP_RATE_MIB_S = "128"

    def env_vars(self, model: "ModelConfig") -> dict[str, str]:
        patch_dir = str(Path(__file__).parent / "mtplx_patch")
        old = os.environ.get("PYTHONPATH")
        return {
            "MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES": self.ABORT_FLOOR,
            "MLX_MTPLX_SWAP_RATE_MIB_S": self.SWAP_RATE_MIB_S,
            "MLX_MTPLX_NET_SWAP": "1",
            "PYTHONPATH": f"{patch_dir}:{old}" if old else patch_dir,
        }

    def build_args(self, model: "ModelConfig", port: int) -> list[str]:
        from .manager import STATE_DIR

        mtplx_bin = str(Path(self.python()).parent / "mtplx")
        return [
            mtplx_bin, "serve",
            "--model", model.source,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--no-auth", "--yes",
            "--ssd-session-cache-dir", str(STATE_DIR / "mtplx-cache" / model.name),
            "--ssd-session-cache-max-size", self.SESSION_CACHE_MAX,
            *model.extra_args,
        ]

    def metrics_envelope(self, raw: dict) -> dict:
        """Map an MTPLX `/metrics` record onto the keys the store allow-lists.

        MTPLX records carry far more than we keep (including a last-user-message
        preview); only these numeric/enum fields are copied out.
        """
        peak = raw.get("peak_memory_bytes")
        calls = raw.get("tool_call_count")
        return {
            "timestamp_unix": raw.get("completed_at_s"),
            "prompt_tokens": raw.get("prompt_tokens"),
            "completion_tokens": raw.get("completion_tokens"),
            "prefill_tok_s": raw.get("prefill_tok_s"),
            "decode_tok_s": raw.get("decode_tok_s"),
            "ttft_s": raw.get("ttft_s"),
            "request_elapsed_s": raw.get("request_elapsed_s"),
            "decode_elapsed_s": raw.get("decode_elapsed_s"),
            "peak_memory_gb": peak / 1e9 if isinstance(peak, (int, float)) else None,
            "finish_reason": raw.get("finish_reason"),
            "thinking_enabled": raw.get("request_enable_thinking"),
            "tool_calls": int(calls > 0) if isinstance(calls, (int, float)) else None,
        }

    def transform_request(self, body: dict, model: "ModelConfig") -> None:
        # MTPLX reads enable_thinking / chat_template_kwargs natively (verified:
        # both forms switch reasoning off). thinking_token_budget is our internal
        # field and means nothing to it.
        body.pop("thinking_token_budget", None)


class Omlx(Backend):
    """Qwen3.8-Flash-Next via oMLX (Lightning MTP, automatic PLE mmap offload).

    oMLX is its own OpenAI-compatible server; `omlx serve` is the tracked process.
    It serves every subdirectory of a `--model-dir` and addresses a model by its
    directory name, so each router model gets a private model dir holding one
    symlink named after the alias, plus a private `--base-path` (settings, caches,
    logs). `source` is a local checkpoint dir or an HF repo id that must already be
    in the HF cache (`hf download <repo>`): a first-start download would blow the
    port timeout. The checkpoint must carry an embedded MTP head (oQ*e-mtp repos).

    oMLX is not on PyPI, so the env installs a pinned git commit. The custom Metal
    kernels (much faster than the generic fallbacks for this model family) are only
    built when OMLX_WITH_CUSTOM_KERNEL=1, which needs the Xcode Metal Toolchain
    (`xcodebuild -downloadComponent MetalToolchain`); without it the install fails
    loudly rather than silently serving slow.
    """

    name = "omlx"
    env = "omlx"
    # v0.8.5 (2026-12-04): first release with qwen4_moe (Qwen4-35B-A3B). 0.8.6rc1 is
    # avoided on purpose, its Qwen4 long-context prefill aborts (jundot/omlx #6148, #6165).
    COMMIT = "318f6c65e1ba74772233e67b0c0e1b094f5ba96c"
    # xgrammar: the Qwen4 tokenizer (trust_remote_code) imports it.
    packages = (f"omlx @ git+https://github.com/jundot/omlx@{COMMIT}", "xgrammar")
    build_env = {"OMLX_WITH_CUSTOM_KERNEL": "1"}
    modalities = frozenset({"text"})
    accepts_image_input = True

    # Cap for the paged SSD KV cache (oMLX's default is unbounded). Same reasoning
    # as APC_DISK_MAX_GB.
    SSD_CACHE_MAX = "32GB"

    # oMLX rejects a prefill when current usage + predicted KV/SDPA peak exceeds
    # (ceiling - margin). Ceiling = RAM - tier reserve (safe 16 GiB, balanced 8,
    # aggressive 4); margin = 10 % (safe) / 8 % (balanced) / 3 % (aggressive).
    # With ~71.5 GiB resident weights, "safe" left a ~73.9 GiB limit, i.e. only
    # ~2.4 GiB for KV on a 128 GB Mac, and refused healthy prompts. "balanced"
    # lifts the limit to ~84 GiB (measured peak at 24k is ~75 GiB) while still
    # leaving ~8 GiB for macOS. "aggressive" (4 GiB reserve) is deliberately
    # avoided: a locked-up Mac has needed a force-shutdown before.
    MEMORY_GUARD = "balanced"

    @staticmethod
    def checkpoint_dir(model: "ModelConfig") -> Path:
        """Resolve `source` to a local directory without touching the network."""
        local = Path(model.source).expanduser()
        if local.is_dir():
            return local.resolve()
        from huggingface_hub import snapshot_download

        try:
            return Path(snapshot_download(model.source, local_files_only=True))
        except Exception as exc:
            raise FileNotFoundError(
                f"{model.source} is not in the HF cache; run `hf download {model.source}` first"
            ) from exc

    @staticmethod
    def write_model_settings(home: Path, model: "ModelConfig") -> None:
        """Merge `model.omlx_settings` into oMLX's per-model settings file.

        oMLX has no command-line flag for trust_remote_code, MTP or the PLE offload;
        it reads them from <base-path>/model_settings.json, keyed by model id. Other
        keys oMLX itself saved there are kept.
        """
        if not model.omlx_settings:
            return
        path = home / "model_settings.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("version", 2)
        models = data.get("models")
        if not isinstance(models, dict):
            models = data["models"] = {}
        entry = models.get(model.name)
        entry = entry if isinstance(entry, dict) else {}
        models[model.name] = {**entry, **model.omlx_settings}
        home.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))

    def build_args(self, model: "ModelConfig", port: int) -> list[str]:
        from .manager import STATE_DIR

        root = STATE_DIR / "omlx" / model.name
        models_dir = root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        link = models_dir / model.name
        target = self.checkpoint_dir(model)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
        self.write_model_settings(root / "home", model)
        omlx_bin = str(Path(self.python()).parent / "omlx")
        return [
            omlx_bin, "serve",
            "--model-dir", str(models_dir),
            "--base-path", str(root / "home"),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--headless",
            "--memory-guard", self.MEMORY_GUARD,
            "--paged-ssd-cache-dir", str(root / "ssd-cache"),
            "--paged-ssd-cache-max-size", self.SSD_CACHE_MAX,
            *model.extra_args,
        ]

    def transform_request(self, body: dict, model: "ModelConfig") -> None:
        # oMLX addresses the model by its directory name (= the alias), not by source.
        body["model"] = model.name
        body.pop("thinking_token_budget", None)


class MlxVlmEmbedding(Backend):
    """Embedding models via mlx_vlm.server's /v1/embeddings.

    Deliberately not a MlxVlm subclass: `--model` would preload the checkpoint as
    a chat model, so it is passed as `--embedding-model`, and neither the prompt
    cache env vars nor the thinking transforms apply.
    """

    name = "mlx-vlm-embedding"
    env = "main"
    wrapper = "mlx_vlm_wrapper.py"
    modalities = frozenset({"embedding"})

    def build_args(self, model: "ModelConfig", port: int) -> list[str]:
        wrapper = str(Path(__file__).parent / self.wrapper)
        return [
            self.python(), wrapper,
            "--embedding-model", model.source,
            "--port", str(port),
            "--host", "127.0.0.1",
            *model.extra_args,
        ]


class MlxAudio(Backend):
    """Speech, transcription and vocal separation via mlx-audio (isolated venv)."""

    name = "mlx-audio"
    env = "audio"
    # Pinned: audio_families.py states what this release really does with each
    # argument. Auto-provisioning only creates a missing env, so a bump needs
    # `mlx install audio`.
    packages = (
        "mlx-audio==0.5.3", "mlx==0.32.2",
        "sentencepiece==0.2.3",  # imported by mlx_audio.sts, not declared by it
        "fastapi", "uvicorn[standard]", "pydantic", "numpy", "python-multipart",
    )
    wrapper = "mlx_audio_wrapper.py"
    modalities = frozenset({"audio"})
    audio_families = frozenset({"qwen3-tts", "chatterbox", "voxcpm2", "whisper", "mel-roformer"})

    def extra_flags(self, model: "ModelConfig") -> list[str]:
        return ["--family", model.audio.family] if model.audio else []


# One pin for every backend in the shared `image` env: the wrappers target this
# mflux release's model classes, and auto-provisioning only creates a missing env,
# so a bump needs `pip install` in the env plus tests/test_mflux_image_env.py.
MFLUX_PIN = "mflux==0.24.0"
_MFLUX_PACKAGES = (MFLUX_PIN, "fastapi", "uvicorn[standard]", "pydantic")


class Mflux(Backend):
    """Image generation via mflux (isolated venv)."""

    name = "mflux"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "mflux_wrapper.py"
    modalities = frozenset({"image"})


class SliderImageBackend(Backend):
    """An image engine whose wrapper applies slider LoRAs per request.

    The wrapper gets the model's sliders and then its toggles at startup (one
    `--sliders <json>` list, see _mflux_sliders.py; a toggle has a `scale` instead
    of a range), so requests name ids and never paths.
    """

    supports_sliders = True

    def extra_flags(self, model: "ModelConfig") -> list[str]:
        if not model.sliders and not model.toggles:
            return []
        specs = [{"id": i, **d.model_dump(exclude_none=True, exclude={"description", "label"})}
                 for i, d in [*model.slider_defs(), *model.toggle_defs()]]
        return ["--sliders", json.dumps(specs)]


class Mflux2(SliderImageBackend):
    """FLUX.2-klein unified image generation via mflux (isolated image venv).

    Uses Flux2KleinEdit — supports both text-to-image and image-to-image:
    - images: list[str]  base64 reference images (img2img / multi-image conditioning)
    - image_strength: float 0-1  denoising strength (None = full conditioning)
    - use_kv_cache: bool  cache reference KV states for faster n>1 batches
    Exposes /v1/images/generations and /v1/images/edits.
    Supports LoRA via --lora-paths and abliterated encoder via --model-path.
    """

    name = "mflux2"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "mflux2_wrapper.py"
    modalities = frozenset({"image"})


class MfluxIdeogram(SliderImageBackend):
    """Ideogram 4 image generation via mflux (isolated image venv).

    Text-to-image only (no img2img). Supports three quality presets:
    - V4_TURBO_12  — 12 steps, variable guidance schedule
    - V4_DEFAULT_20 — 20 steps, variable guidance schedule (default)
    - V4_QUALITY_48 — 48 steps, variable guidance schedule
    steps=12/20/48 in model defaults auto-maps to the matching preset schedule.
    Supports LoRA via --lora-paths and pre-quantized models via --model-path.
    """

    name = "mflux-ideogram"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "mflux_ideogram_wrapper.py"
    modalities = frozenset({"image"})


class Krea2Backend(SliderImageBackend):
    """Krea 2 image generation via mflux (shared image venv).

    Text-to-image plus in-context edits driven by edit toggles (Identity/General Edit
    LoRAs, `_mflux_krea2_edit.py`); there is no img2img.
    Model alias e.g. `krea-2` (Turbo) or `krea-2-raw`; both HF repos are gated.
    """

    name = "krea2"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "krea2_wrapper.py"
    modalities = frozenset({"image"})


class MossImageBackend(Backend):
    """MOSS-Image generation via mflux (shared image venv). Text-to-image only."""

    name = "moss-image"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "moss_image_wrapper.py"
    modalities = frozenset({"image"})


class Qwen21Backend(Backend):
    """Qwen-Image 2.1 (base or Turbo) via mflux (shared image venv).

    Text-to-image plus img2img edits; meant as the editing stage.
    """

    name = "qwen-image-21"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "qwen21_wrapper.py"
    modalities = frozenset({"image"})


class Flux3KleinBackend(Backend):
    """FLUX 3 Image Klein (distilled or Base) via mflux (shared image venv).

    Text-to-image plus editing with up to 10 reference images; both HF repos are gated.
    """

    name = "flux3-klein"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "flux3_wrapper.py"
    modalities = frozenset({"image"})


class SeedVR2Backend(Backend):
    """SeedVR2 3B/7B upscaling via mflux (shared image venv): /v1/images/upscale."""

    name = "seedvr2"
    env = "image"
    packages = _MFLUX_PACKAGES
    wrapper = "seedvr2_wrapper.py"
    modalities = frozenset({"image"})


class HatBackend(Backend):
    """HAT-L super-resolution via spandrel on PyTorch/MPS (isolated `upscale` venv).

    `source` is the directory with the weights (scripts/download_hat_weights.py).
    """

    name = "hat"
    env = "upscale"
    packages = ("torch==2.15.0", "torchvision==0.29.2", "spandrel==0.4.2", "numpy", "pillow",
                "fastapi", "uvicorn[standard]", "pydantic")
    wrapper = "hat_wrapper.py"
    modalities = frozenset({"image"})


BACKENDS: dict[str, Backend] = {
    b.name: b
    for b in (MlxLm(), MlxVlm(), MlxVlmDsv4(), MlxVlmEmbedding(), Mtplx(), Omlx(), MlxAudio(), Mflux(), Mflux2(), MfluxIdeogram(), Krea2Backend(), MossImageBackend(), Qwen21Backend(), Flux3KleinBackend(), SeedVR2Backend(), HatBackend(), MlxGen(), Ltx(), Bernini(), H3(), SeedVc(), MlxAudioHiggs(), AceStep(), Yue2(), Auk())
}


def installable_backends() -> list[Backend]:
    """Every backend that has an env to install, companion envs included."""
    found = list(BACKENDS.values())
    for backend in BACKENDS.values():
        if isinstance(backend, JobBackend):
            found += backend.companions
    return found
