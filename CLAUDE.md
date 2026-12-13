# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Git

Always work and commit directly on `main`. No feature branches; if commits ended up on one, bring them all to `main`.

## Install / reinstall

```bash
uv tool install -e . --python 3.12
```

This installs the `mlx` CLI globally into a uv-managed venv at `~/.local/share/uv/tools/mlx-server/`. `--prerelease allow` is no longer required (dropped as of the mlx-vlm 0.6.13 upgrade — re-check with `uv lock --dry-run` after future dependency bumps in case a transitive dep goes prerelease-only again).

**This project also has a local `.venv/` (created by `uv sync`, tracking the same `uv.lock`) and a `.envrc` that activates it.** If direnv is active, `.venv/bin` is prepended to `PATH` ahead of the `uv tool install` shim at `~/.local/bin/mlx` — so inside this directory, `mlx` actually resolves to `.venv/bin/mlx`, not the globally tool-installed one. **Both must be kept in sync**: after bumping deps, run both `uv tool install -e . --python 3.12 --reinstall` (for shells without direnv / outside this directory) and `uv sync` (for the local `.venv` direnv picks up). Check `which mlx` if version drift is suspected.

One-time config setup:
```bash
mkdir -p ~/.config/mlx && cp config/models.example.yaml ~/.config/mlx/models.yaml
```

**Optional backends** (audio, image, …) run in separate isolated venvs because they
have conflicting `mlx` version pins with `mlx-vlm`. They are **auto-provisioned on
first model start** — no manual step is required. To pre-warm them explicitly:
```bash
mlx install audio   # creates ~/.local/share/mlx/venvs/audio/ + installs mlx-audio
mlx install image   # creates ~/.local/share/mlx/venvs/image/ + installs mflux
mlx install upscale # creates ~/.local/share/mlx/venvs/upscale/ + installs torch + spandrel (HAT-L)
mlx install mtplx   # creates ~/.local/share/mlx/venvs/mtplx/ + installs mtplx (pinned)
mlx install omlx    # creates ~/.local/share/mlx/venvs/omlx/ + builds oMLX (pinned git commit) with its Metal kernels
mlx install --all   # provisions every optional backend env
```
The install target is a backend **env** name (`audio`, `image`, `upscale`, `mtplx`, `omlx`); the package
lists are derived from `backends.BACKENDS`, not hardcoded in the CLI.

Do NOT add `mflux` or `mlx-audio` to `pyproject.toml` — they will break `uv sync`.

## Automated tests

```bash
~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_patches.py -v
```

Tests must run under the tool venv python (not system python) because `vllm_mlx` and `mlx_lm` are installed there. `pytest` is installed in that venv; if missing run `~/.local/share/uv/tools/mlx-server/bin/python -m pip install pytest`.

`tests/test_patches.py` covers both monkey-patches in `mlx_lm_wrapper.py`: for each patch there is a "without patch" test that reproduces the known failure mode, and a "with patch" test that confirms it is gone.

## Running / testing manually

```bash
mlx start                        # start all non-lazy model backends + router
mlx start --model qwen3.6-27b   # start a single model
mlx status                       # check live/dead pids
mlx logs [MODEL]                 # tail -f log (default: router)
mlx stop                         # stop router first, then all models
mlx memory                       # per-model RSS + system RAM pressure

# Text
curl http://localhost:6300/v1/models
curl -X POST http://localhost:6300/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.6-27b","messages":[{"role":"user","content":"hi"}],"stream":true}'

# Audio (requires a kokoro entry in config; audio backend auto-provisions on first call)
curl -X POST http://localhost:6300/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"kokoro","input":"Hello world","voice":"af_heart"}' --output speech.mp3

# Image (requires a flux-schnell entry in config; image backend auto-provisions on first call)
curl -X POST http://localhost:6300/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"flux-schnell","prompt":"a red cat"}' \
  | python3 -c "import sys,json,base64; open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

There are no automated integration tests. Verification is manual via `curl` + `mlx logs`.

## Speculative-decoding benchmarks

```bash
scripts/bench_draft_variants.py --model qwen3.8-27b \
    --variant "baseline:" --variant "dflash2:--draft-model incoai/Qwen3.8-27B-DFlash2 --draft-kind dflash"
scripts/bench_speculative.py --compare /tmp/bench_speculative.jsonl
```

Each variant gets a cold backend on port 6399 (the router and the model's own
port are untouched) because mlx-vlm reads drafter settings from the environment
at startup, not per request. Base argv comes from `ModelConfig.server_args()`;
a variant is only the extra flags, and mlx-vlm's argparse takes the last
occurrence, so `--draft-model` can be overridden by appending it.

Judge results by **tokens/round and acceptance**, not tok/s alone: acceptance is
a model property and therefore independent of machine load. mlx-vlm returns both
in the non-streaming response's `timings` object (llama.cpp field names).
Raising `--draft-block-size` usually *loses*: deeper drafts cost extra drafter
forwards that a falling acceptance rate can't pay for.

## Engine-agnostic benchmark and model A/B

```bash
scripts/bench_openai.py --model qwen3.8-flash-next-mtplx --label new --suite long --out /tmp/bench_openai.jsonl
scripts/ab_models.py --repeat 3 --variant "inkling=inkling-2-mini-mtplx:medium" --variant "qwen=qwen3.8-27b-mtplx:medium"
scripts/ab_models.py --rescore /tmp/ab_models.jsonl   # after changing a checker
```

Both start one cold backend per run on port 6399 (`mlx stop` first). Compare engine versions with identical prompts in A-B-B-A order (`--binary` selects another env's server). Pitfalls that produced wrong conclusions here: thermal pressure (the scripts wait for a cool start; `ab_models.py` only before each variant, so per-task speeds drift), RSS hides Metal memory (use the phys_footprint the scripts report), and mlx-vlm uses a fixed default seed (`ab_models.py` sends one per repeat). Model-written code runs under `sandbox-exec` without network, writes or `/Users` reads, using the real Xcode python (the `/usr/bin/python3` shim prints errors in the sandbox). Read every failure before trusting a score: a checker can demand behaviour the task never specified.

## Architecture

One subprocess per model (ports 6301+) and one FastAPI uvicorn router (port 6300).

**Backend registry (`mlx_server/backends.py`) — the single source of truth.** A
*backend* is a serving engine that bundles: its Python env, pip packages, wrapper
script, capabilities (`modalities`, `accepts_image_input`), subprocess argv
(`build_args`/`extra_flags`), and router-side request rewriting (`transform_request`).
Models reference a backend by name (`backend:` in models.yaml). To add a modality
(e.g. video): add one `Backend` subclass + one wrapper file + register it in
`BACKENDS` — no central dispatch to edit.

| backend (`name`) | wrapper | env (`mlx install <env>`) |
|---|---|---|
| `mlx-lm` | `mlx_lm_wrapper.py` | `main` (tool venv) |
| `mlx-vlm` | `mlx_vlm_wrapper.py` | `main` (tool venv) |
| `mlx-vlm-dsv4` | `mlx_vlm_dsv4_wrapper.py` | `main` (tool venv) |
| `mlx-vlm-embedding` | `mlx_vlm_wrapper.py` (started with `--embedding-model`) | `main` (tool venv) |
| `mtplx` | none (`mtplx serve` is launched directly) | `mtplx` → `~/.local/share/mlx/venvs/mtplx/` |
| `omlx` | none (`omlx serve` is launched directly) | `omlx` → `~/.local/share/mlx/venvs/omlx/` |
| `seedvr2` (upscaling) | `seedvr2_wrapper.py` (core: `_upscale_app.py`, `_upscale_io.py`) | `image` → `~/.local/share/mlx/venvs/image/` |
| `hat` (upscaling) | `hat_wrapper.py` (core: `_upscale_app.py`, `_upscale_io.py`) | `upscale` → `~/.local/share/mlx/venvs/upscale/` |
| `mlxgen` (video) | none (job: `mlxgen-generate-wan`) | `mlxgen` → `~/.local/share/mlx/venvs/mlxgen/` |
| `ltx` (video) | none (job: `ltx-2-mlx`; `video/engines/ltx_vocals_main.py` for `separate_voice`) | `ltx` → `~/.local/share/mlx/venvs/ltx/`, plus `vocals` → `~/.local/share/mlx/venvs/vocals/` |
| `bernini` (video) | job: `video/engines/bernini_main.py` | `bernini` → `~/.local/share/mlx/venvs/bernini/` |
| `h3` (video) | none (job: `h3` binary) | `h3` → source checkout + build in `~/.local/share/mlx/venvs/h3/src/` |
| `mlx-audio` | `mlx_audio_wrapper.py` | `audio` → `~/.local/share/mlx/venvs/audio/` |
| `mflux` | `mflux_wrapper.py` | `image` → `~/.local/share/mlx/venvs/image/` |
| `mflux2` | `mflux2_wrapper.py` | `image` → `~/.local/share/mlx/venvs/image/` |
| `mflux-ideogram` | `mflux_ideogram_wrapper.py` (progress callback: `_mflux_image_app.py`) | `image` → `~/.local/share/mlx/venvs/image/` |
| `krea2` | `krea2_wrapper.py` (core: `_mflux_image_app.py`) | `image` → `~/.local/share/mlx/venvs/image/` |
| `moss-image` | `moss_image_wrapper.py` (core: `_mflux_image_app.py`) | `image` → `~/.local/share/mlx/venvs/image/` |
| `qwen-image-21` | `qwen21_wrapper.py` (core: `_mflux_image_app.py`) | `image` → `~/.local/share/mlx/venvs/image/` |
| `flux3-klein` | `flux3_wrapper.py` (core: `_mflux_image_app.py`, model: `_mflux_flux3_model.py`) | `image` → `~/.local/share/mlx/venvs/image/` |

Text wrappers (`mlx-lm`/`mlx-vlm`) monkeypatch + delegate to the upstream
`mlx_lm.server` / `mlx_vlm.server`. Self-hosted wrappers (`mlx-audio`/`mflux`,
and future video) define their own FastAPI app and share boilerplate via
`_wrapper_base.py` (argparse + health route + uvicorn launch). `_wrapper_base.py`
must stay import-light (stdlib + fastapi/uvicorn only) so it loads under the
isolated venvs; wrappers import it by plain name (`from _wrapper_base import …`)
since the script's own dir is on `sys.path`.

**Request flow through the router (`mlx_server/router.py`):**
1. Extract `model` from JSON body, query param, or multipart form field (for audio transcriptions)
2. Look up `ModelConfig` by alias name
3. Call `MemoryManager.ensure_model_ready()` — triggers lazy start and LRU eviction if needed
4. Merge `ModelConfig.defaults` into the body (caller values take precedence)
5. Rewrite `body["model"]` from alias to `model_cfg.source`
6. Apply `model_cfg.resolve_backend().transform_request(body, model_cfg)` (e.g. mlx-vlm renames thinking_budget + strips chat_template_kwargs; mlx-lm rewrites enable_thinking; audio/image are no-ops)
7. Proxy to `http://127.0.0.1:<port>/<path>` via `httpx`

Image-content requests to a model whose `accepts_image_input` is False are
rejected with 400 before the backend is touched. This same gate covers video:
the router's non-text-content check does not distinguish `image_url` from
`video_url`/`video`/`input_video` blocks, and there is no separate
`accepts_video_input` flag — any `mlx-vlm` model can receive a `video_url`
block today. Video handling itself lives entirely in the vendored `mlx-vlm`
server (untouched by `mlx_vlm_wrapper.py`): `resolve_video_inputs()` checks
whether the model's processor has a native `video_processor`; if not, it
decodes the video with OpenCV and falls back to sending up to 16
evenly-spaced frames (default 2 fps) as ordered images instead. This is not
visible anywhere in this repo's own code — check `mlx_vlm/generate/video.py`
and `mlx_vlm/server/openai.py` in the installed package if debugging video
requests.

For streaming requests, the `httpx.AsyncClient` **must** be opened inside `_stream_gen()`, not in the outer `proxy()` scope — the outer async context exits before Starlette iterates the generator, which closes the client prematurely.

**Config loading (`mlx_server/config.py`):**
- `load_config()` reads `~/.config/mlx/models.yaml` (overridable via `MLX_CONFIG` env var)
- **Overlays**: `mlx start --config-overlay FILE` (repeatable, relative to the CWD, applied in argument order) layers YAML files over the base config (`merge_overlays`, on the raw dicts before pydantic). Allowed top-level keys: `server` (merged key by key), `sliders`, `toggles`, `models`. A slider/toggle/model with an existing id/name **replaces the whole entry**; a replaced model keeps its list position (ports of the others do not move), new ones are appended. Any problem (missing file, bad YAML, unknown key, nameless or duplicate model, invalid result) raises `OverlayError` naming the file, before any process starts. The resolved paths are remembered in `~/.local/share/mlx/overlays.json` so the router process and `stop/status/models/memory` load the same config (`load_config()` reads it only for the default config path); a full `mlx stop` clears it. `start --config-overlay` is refused while the router runs (it reads config once). Tests: `tests/test_config_overlay.py`
- `ServerConfig.assign_ports` auto-assigns sequential ports starting at `base_port` (6301) to models that have `port == 0`
- `ModelConfig.backend` names a key in `backends.BACKENDS` (validated at load — unknown backend fails fast). `modality` and `accepts_image_input` are **derived** from the backend; `multimodal` is an optional per-model override of image-input support
- `ModelConfig.server_args()` is a one-liner delegating to `resolve_backend().build_args(self, port)`
- `ModelDefaults` carries both LLM params and image-gen params (`steps`, `guidance_scale`, `width`, `height`, `seed`); `as_request_fields()` returns only non-None values. Adding video defaults later means new optional fields here

**Process management (`mlx_server/manager.py`):**
- PIDs at `~/.local/share/mlx/pids.json`; logs at `~/.local/share/mlx/logs/<name>.log`
- `_bin(name)` resolves executables from the tool venv bin dir before falling back to PATH
- `_backend_python(env)` resolves the Python for an isolated backend env from its venv; raises `FileNotFoundError` with `mlx install <env>` hint if missing
- `provision_env(env, packages)` creates a venv + pip-installs; `ensure_backend_env(backend)` calls it on first model start (logged to the model's log) for any non-`main` backend whose venv is absent — this is the auto-provisioning. Slow first start is expected; provisioning blocks `start_model` *before* the 120 s port poll, so it doesn't count against that timeout
- `VENV_DIR = ~/.local/share/mlx/venvs/`
- Stop sequence: SIGTERM → 5s poll → SIGKILL

**Dashboard and request metrics (`dashboard.py`, `metrics_store.py`, `metrics_poller.py`):** a read-only,
GET-only web UI at `/_dashboard/` (static `mlx_server/dashboard/index.html`, no external requests). Privacy is
structural: the router never reads response bytes for metrics. A daemon thread polls each running mlx-vlm backend's own
`GET /v1/metrics` (content-free per-request envelopes, last 32) every 5 s plus once in `MemoryManager.before_stop`
right before an eviction, and `MetricsStore` copies only allow-listed numeric/enum columns into SQLite
(`~/.local/share/mlx/metrics.db`, dedup on model+ts+tokens, newest `metrics_retention_rows` kept, default 50 000). Text
columns only accept short enum-like tokens, so a future mlx-vlm text field cannot leak. mtplx is polled the same way via its own `GET /metrics` (`Mtplx.metrics_envelope` maps it onto the same allow-listed keys; backends opt in through `Backend.metrics_path`). mlx-lm/omlx/audio/image backends have
no such endpoint (oMLX only has admin-auth'd aggregates); the proxy only tallies POSTs and errors per model (`count_request`/`count_error`, flushed by the
poller). The dashboard router is included BEFORE the catch-all proxy route; adding a write route under `/_dashboard`
is forbidden (a test enforces GET/HEAD only). `prefill_tok_s` is inflated on APC hits (envelope has no cached-token
count). The feature is opt-in: `dashboard_enabled` defaults to false and gates UI, API, poller and counting. Tests: `test_metrics_store.py`,
`test_metrics_poller.py`, `test_dashboard.py` (includes a prompt-marker privacy test), `test_router_counting.py`.

**Keep-awake (`mlx_server/keepawake.py`):** the proxy route (`_KeepAwakeRoute`)
counts requests in flight, including model loading and the whole stream; a
`caffeinate -d -i` assertion is held while the count is above 0 and for
`GRACE_SECONDS` (90s) after, with no upper limit (a hung backend keeps the Mac
awake until its model is stopped). Dashboard, `/v1/models` and video routes do
not count. Prevents
macOS's idle-timer-driven screen lock during/just-after remote/agent
sessions — a locked screen has been triggering a fan-control bug that
overheats the M-series core mid-generation (force-shutdown required). Does
not override an explicit lock or lid-close sleep.

**Memory management (`mlx_server/memory.py`):**
- `MemoryManager.ensure_model_ready(name)` is called on every proxied request
- Evicts LRU (least-recently-used, non-protected, not started in last 60 s) models until memory is within budget
- A requesting model with `may_evict: false` skips eviction entirely: not running → cap and floor are checked and the start fails if either is exceeded; running → served as is. It remains an eviction candidate for others
- Graceful eviction: the router calls `mark_busy`/`mark_idle` around each proxied request (including for the duration of a streaming response). An LRU victim that's currently busy is not killed immediately — eviction releases `MemoryManager._lock` and waits on that model's idle `asyncio.Event` for up to `ServerConfig.evict_wait_timeout_seconds` (default 300 s), then force-stops it anyway if it still hasn't gone idle. Idle candidates are always preferred over busy ones.
- Polls the backend port for up to 120 s after starting (accommodates mflux's pre-startup model load)
- **Memory pressure (since 2026-12-08)**: besides the cap and the free-RAM floor (both sums of footprints / `psutil.available`, which counts inactive
  pages: it read 43 GB while swap was 95 % full) the kernel's own level (`kern.memorystatus_vm_pressure_level`, warning = 2) triggers eviction. In a
  request check it stops at most one model (the level lags behind a stop) and never waits for a busy one; `MemoryManager.watch_pressure` (background task
  in the router lifespan) stops the least recently used IDLE model after two consecutive warnings 15 s apart, then waits 60 s, and does nothing within
  90 s of a model start. `mlx memory` shows the level and swap. Not covered: swap that is full from earlier (it does not shrink by itself), models
  outside the router (e.g. a benchmark backend on port 6399), an idle timeout (deliberately not built).
- **Last use survives restarts**: `~/.local/share/mlx/last_used.json` (epoch seconds per model, written at most once per second). A model with no record
  counts as older than any with one, and among those the oldest process is stopped first (before: config order, which could stop the model in use).
- The router's `mlx_server` loggers are configured at import (`router._configure_logging`); before that every info line ("Starting model", "Evicting") was
  dropped. Look for them in `mlx logs`. Tests: `tests/test_memory.py`, `tests/test_router_logging.py`.

## Video generation (`mlx_server/video/`)

Video models use **job backends** (`JobBackend` in `backend_base.py`, `kind="job"`): no port, no server, never proxied
or started by `mlx start`. `POST /v1/videos` (`video/api.py`, mounted before the catch-all) writes a job directory
under `~/.local/share/mlx/videos/<id>/`; there is no database.

- One detached runner per job (`video/runner.py`, main venv): env → downloads → wait for memory grant → engine CLI →
  verify output. It survives router restarts; liveness is the `runner.lock` flock inherited from the scheduler (never
  trust pids alone). `state.json` is written only by the lock holder.
- The runner holds its own `caffeinate` (the router's keep-awake would release if the router died; see Keep-awake).
- Memory: the grant (`memory_gb`) counts from the moment it is given, as `max(footprint, grant)`. The router's loop
  grants it via `MemoryManager.try_reserve`, which stops only idle unprotected models. Jobs are never evicted. Model
  starts that do not fit next to a job get 503; `mlx start` needs `--force` during a job. `mlx stop` cancels running
  jobs (queued ones stay queued), `mlx stop --router` leaves them running.
- A job env counts as ready only with a `.mlx-pins` stamp matching the backend's pins, so bumping a pin reinstalls it
  on the next job (server backends keep the "python exists" rule).
- Weights download in their own job stage; engines run with `HF_HUB_OFFLINE=1`. "Downloaded" means a marker under
  `~/.local/share/mlx/video-downloads/`, not just files in the HF cache.
- Requests are rejected, never silently adjusted (except snapping `seconds` to the frame grid). Add new engine
  abilities to its `Capabilities`; `video/request.py` does the validation.
- Tests: `pytest tests/video` runs the real runner and scheduler against a fake engine (needs `ffmpeg`), no weights.
- After an engine pin bump, run `mlx install <env>` and then
  `MLX_VIDEO_ENVS=~/.local/share/mlx/venvs pytest tests/video/test_video_engine_envs.py`: it feeds our command lines to
  the real engines without weights. It caught a mask-suffix bug that unit tests could not.

**`mlxgen` (mlx-gen 0.40.4: Wan 2.2 A14B, VACE 1.3B, Bernini-R 1.3B)** - the engine files in `video/engines/` encode
limits read from the pinned release: A14B LoRAs need a high/low pair; `wan-t2v` v2v forces the `unipc` solver and
takes only a still mask; Bernini 1.3B edits ignore any requested size (hence `canvas=False`) and need 25+ frames above
12 steps; VACE without a mask runs in `repaint` mode, which is how depth/pose/canny control works
(inferred from its preprocessing, not documented upstream, unverified with weights); Bernini takes no LoRAs and treats
the size as a target for video input. `--model` is the repo id (mlx-gen scans the cached snapshots itself).

**`ltx` (ltx-2-mlx v0.18.0, commit pinned: LTX-2.5)** - `--model` is the snapshot directory. Only the files the
distilled pipelines need are downloaded (~45 GB); `quality=high` adds the dev transformer. The engine treats a pack as
LTX-2.5 with its bundled Gemma only if `embedded_config.json` and `text_encoder*` are there, otherwise it tries to
fetch a Gemma 3 online - keep them in `_BASE_FILES`. `retake`/`extend` render at the source size (multiple of 32; 64
for a fast extend). `layout` control defaults to `--single-stage` because the engine's second stage does not apply the
IC-LoRA yet (upstream PR #253, open on 2026-11-30; bump the pin and revisit the default once released). Unverified with
weights: everything except a2v, in particular the 2.3 Union-Control LoRA on the 2.5 pack.
- `a2v` (explicit mode only; `input_audio`, optional first frame): `ltx-2-mlx a2v --audio --audio-start`, `--distilled`
  unless `quality=high`, never `--two-stage`. No LoRAs (the command has no `--lora`), no `strength`. The engine refuses
  audio shorter than the clip, so within the 0.05 s tolerance the router pads a copy with silence. The mp4 carries the
  source slice, not generated sound (checked: correlation 0.9997, lag 0). Live-checked 2026-12-10 at 768x448, 97
  frames: fast ~50 s, high ~395 s.
- `separate_voice` runs Mel-Band-RoFormer first (`ltx_vocals_main.py`, +30 s) and puts the original mix back
  afterwards. It lives in a *companion env* `vocals` (`JobBackend.companions`, not in `BACKENDS`): mlx-audio needs a
  newer `transformers` than the LTX pin, and imports `sentencepiece` without declaring it. Weights are loaded strictly
  because mlx-audio's `from_pretrained` ignores missing ones.

**`bernini` (bernini-r-mlx + mlx-video, both commit pinned: Bernini-R 14B int4)** - no upstream CLI, so
`engines/bernini_main.py` wraps the Python functions inside the engine env (keep it free of `mlx_server` imports). It
works around two upstream defects: editing paths load the experts with `quantization=None` and `strict=False`, so int4
packs would silently produce garbage (the loader is wrapped to pass the quantization and compare weight names), and a
source video would be sampled across its whole length (it is cut to the requested frames at 16 fps first). Progress
comes from a wrapped scheduler step. Re-check all three on a pin bump. `google/umt5-xxl` is fetched unpinned
(tokenizer files only) because the engine looks it up by name on the default branch.

**`h3` (antirez/h3.c, commit pinned: MiniMax-H3)** - built with `make`, no pip; it must run with its source directory as
cwd (relative `h3_shaders.metal`). Reference modes need `FL2VA/` and `Ref2VA/` (identical files are shared in the HF
cache, and the disk preflight counts them once).

**3D to video** - `tools/blender/render_passes.py` (runs in Blender or any Python with `bpy`) writes clay and depth
passes; `scripts/previz_to_video.py` chains it with `/v1/images/edits` and `/v1/videos`. Depth defaults to inverse
depth over the range the camera actually sees (ray cast), which resembles monocular depth estimators; that this suits
the control LoRAs better is an assumption, not measured. Render tests are opt-in:
`MLX_BPY_PYTHON=<python with bpy> pytest tests/video/test_render_passes.py` (or `MLX_BLENDER=<binary>`).

## Audio (`backend: mlx-audio`)

Audio is plain model hosting on server backends: synchronous endpoints, no jobs, no stored files. Workflows (splitting
long texts, mixing, pitch correction) belong to the client. `mlx_audio_wrapper.py` loads one model, `_audio_app.py`
serves speech (voice cloning), transcription (word timestamps) or `/v1/audio/separations`.

- `audio_families.py` is the one source for request validation and the `audio` block of `/v1/models`. A model opts in
  with `audio: {family: ...}`; without it speech/transcription behave as plain mlx-audio models.
- Only list what the pinned mlx-audio really applies: 0.5.3 accepts and ignores `speed` (Qwen3-TTS) and `ref_text`
  (VoxCPM2). Re-check on a pin bump, then `mlx install audio`.
- `_melroformer.py` is shared with the LTX voice step (`video/engines/ltx_vocals_main.py`, `vocals` env). Weights are
  loaded strictly because `from_pretrained` ignores missing ones. `sentencepiece` is imported but not declared by
  mlx-audio.
- **More engines, one env each** (`audio_backends.py`: `AudioEngine(PinnedBackend)`, `ModelConfig.audio.family` is required and must belong to the
  backend; envs are reinstalled when a pin changes, engines without a pip package get a pinned checkout in `<env>/src`):
  `seed-vc` (`/v1/audio/conversions`, GPL-3.0, archived upstream; DiT loaded strictly), `ace-step` (`/v1/audio/music`: ACE-Step 1.5 XL sft and base;
  MLX diffusion only, the library's silent PyTorch fallback is replaced by an error; `cover_noise_strength`, `use_adg` and the 5 Hz LM are not exposed),
  `yue2` (`/v1/audio/music` + `/v1/audio/scores`, CC BY-NC 4.0: documented only, never gated; runs `mlx-yue` per request as a child process, never its `cover`
  subcommand, which has bugs - a cover is transcribe + generate), `auk` (`/v1/audio/edits`, MIT; whole-clip resynthesis, upstream's own lyric-edit demo
  fails, German not claimed; `--bits 8` default). Pins, revisions and parameter ranges were read from the pinned sources.
  Live-checked 2026-12-12 (`MLX_LIVE_AUDIO=1 pytest tests/test_audio_live.py -s`, M5 Max, router left running; sound quality NOT judged, only
  length, rate, non-silence and Whisper word recovery): Seed-VC German speech to another voice keeps 100 % of the words, 13 s warm for 9.8 s, peak
  5.5 GB (its checkpoint carries an unused wavenet output stage and another `input_pos` size, both handled in `load_strict`). ACE-Step sft and base: 20 s
  song 13 s / 45 s, cover 40 s / 16 s, base `complete` 8 s, peak 56-57 GB (`memory_gb: 60`). YuE2: score of a 20 s song 17 s, cover from it 78 s; the
  child process's memory (11-14 GB per upstream) is not in the wrapper's footprint, so the router under-counts it. AuK: speech edit of a 9.8 s clip
  62 s, peak 37 GB with 8 bit; "Sonne" to "Mond" came out as "de Mont" (partial), 96 % of the other words kept.
- `higgs-tts-3` (`mlx-audio-higgs`, own env `audio-higgs`: mlx-audio 0.6.10 + torch 2.15, because its codec loader reads the checkpoint
  with torch; 0.6.10 fixed the `higgs_audio_v3` class lookup, so no patch is needed). Control tokens (`<|emotion:fear|>`) stay in `input` and are not
  validated (a wrong one is probably read aloud); `fixed_args` passes `max_new_tokens: 2048`. Boson license (credit "Higgs Audio", no product or service)
  documented only. Live-checked 2026-12-13: German sentence with a cloned voice 100 % of the words by Whisper, 21 s for 4.7 s of audio, peak 12 GB
  (`memory_gb: 12`); control tokens and sound quality not judged. The other mlx-audio models stay on 0.5.3 (`audio` env) until re-checked on 0.6.
  A fresh venv's bundled pip 25.0.1 crashed on this set (`InvalidVersion: 'stt'`); `pip install -U pip` in the env fixed it (not handled in `provision_env`).
- `chatterbox` `repetition_penalty` default is 1.2 (the engine's): 2.0 made German sentences run on into babble (reported by audioten, 30 of 30 clean at 1.2).
- `manager.stop_process` signals a model's whole process group (models lead their own session), so a child such as `mlx-yue` dies with the wrapper.
- Tests: `tests/test_audio_app.py` (fake models). With real weights, router untouched:
  `MLX_LIVE_AUDIO=1 pytest tests/test_audio_live.py -s`. Checked 2026-12-11 with a macOS `say` voice as reference:
  Whisper heard every word of a German sentence from all three TTS models. Voice likeness and sound quality were not
  judged. Warm, a 4 s sentence took ~4-5 s (Chatterbox, VoxCPM2) and ~22 s (Qwen3-TTS with `ref_text`), measured
  while other models were busy; the first request after a start took 20-23 s.

## API specification — keep in sync

`docs/api/openapi.yaml` is the authoritative API specification.  `docs/api/APISUMMARY.md`
is the quick-reference for consumer apps (2-3 file read to onboard).

**Any change that adds, removes, or modifies an API endpoint, request schema,
response schema, SSE event format, or router behaviour MUST also update both
files.**  This includes:

- Adding a new wrapper with new endpoints
- Changing request or response fields in any wrapper
- Adding a new backend or modality
- Changing router request transforms or error responses
- Adding/changing SSE event types or formats
- Adding new config defaults that affect proxied requests

Run a quick sanity check after changes: verify the OpenAPI spec at
https://editor.swagger.io or with `python3 -c "import yaml; yaml.safe_load(open('docs/api/openapi.yaml'))"`.

## KV caching (mlx-vlm Automatic Prefix Caching)

All `mlx-vlm`-backed models get Automatic Prefix Caching (APC) enabled via
`MlxVlm.env_vars()` in `backends.py` (`APC_ENABLED=1`,
`APC_DISK_PATH=~/.local/share/mlx/apc/<model-name>/`,
`APC_DISK_MAX_GB=100`), merged into the subprocess env by `manager.py`'s
`start_model()`. APC is hash-based, block-level KV-cache reuse across
requests (LRU + refcount eviction), with the disk tier letting a warm cache
survive that model's process being stopped/evicted — not just concurrent
requests within one run. `mlx-lm`-only models don't get this (`MlxLm` stays
on the base-class no-op `env_vars`); `mlx-lm`'s own server has a separate,
simpler multi-slot `LRUPromptCache` (`--prompt-cache-size`,
`--prompt-cache-bytes`), currently left on defaults.

Notes:
- **`APC_DISK_MAX_GB` must stay set.** mlx-vlm defaults this to `0` (unbounded)
  when unset — the disk tier then never evicts and grows until the disk
  fills (this happened once: 1.2TB across 7 models on a 1.8TB disk). The
  100GB/model cap in `MlxVlm.APC_DISK_MAX_GB` is a class constant, not
  per-model config; bump it there if a wider cache is needed, but check free
  disk space against `# models × cap` first.
- **Time-based expiry is separate from the size cap** (`mlx_server/apc_gc.py`).
  mlx-vlm's own eviction is purely size-triggered — it has no TTL. A daemon
  thread started from `router.py`'s `lifespan` sweeps `~/.local/share/mlx/apc/`
  hourly and deletes shard files whose `mtime` is older than 48h
  (`apc_gc.APC_TTL_SECONDS`). mlx-vlm bumps a shard's `mtime` on every read,
  so this is really a "last used," not "created," cutoff — a hot entry keeps
  resetting its own clock. Only runs while the router process is up (`mlx
  start --model X` alone won't trigger it). Manual/dry-run entry point:
  `mlx gc [--dry-run] [--ttl-hours N]`.
- `/v1/cache/stats` and `/v1/cache/reset` exist per-model on the backend's
  own port (`http://127.0.0.1:<model-port>/...`, look up the port via `mlx
  status`) — not proxied through the router.
- Warm-started completions can diverge slightly from cold ones at near-tied
  logits (flash-attention batch/tile-shape non-invariance, not a bug —
  warm-to-warm repeats are deterministic).
- KV-cache quantization (`--kv-bits`, `--kv-quant-scheme`) is a separate,
  independently-toggleable `extra_args` flag. Upstream's APC v1 had a caveat
  that KV-quantized cache paths skip APC — verify this still applies (or
  doesn't) on the installed `mlx-vlm` version before combining the two on a
  given model.

## Known bugs and constraints

**Gemma 4 tool-call format** — Gemma4 emits tool calls in a custom non-JSON format (`<|tool_call>` / `<tool_call|>` delimiters, `<|"|>` string escaping, unquoted keys). Without `--enable-auto-tool-choice --tool-call-parser gemma4` in `extra_args`, the parser does not fire and the model loops forever.

**Gemma 4 MLLM tool history bug (mlx_vlm_wrapper workaround)** — mlx-vlm's `MLLM.stream_chat` silently drops assistant messages where `content=null`, even when `tool_calls` is present. The result is the model sees only the original user message on every turn and loops. **Fix**: `mlx_vlm_wrapper.py` pre-renders tool call + response tokens directly into the assistant message `content` string using native Gemma4 special tokens before forwarding.

**DeepSeek-V4 (`mlx-vlm-dsv4`)** - three separate traps, all hit on the M3 deployment:
- *Garbage output after a silent load.* mlx-vlm 0.7.0 does not remap `embed_tokens.scales/biases` and `hc_head.*` for the mlx-community 4-bit checkpoint (fixed in 0.7.11, hence the pin). `mlx_vlm_wrapper.py` loads non-strictly and hid the error, so the server answered with noise. `mlx_vlm_dsv4_wrapper.py` deliberately keeps strict loading. If this model ever prints noise again, run `python -m mlx_vlm.server` without our wrapper first: a `Received N parameters not in model` error means a version problem.
- *Stub chat template.* The repo's `chat_template.jinja` has no tools, no `tool` role, no `tool_calls` (a request with `tools` is only ~11 prompt tokens). The real format is DeepSeek's `encoding_dsv4.py`, vendored unchanged in `mlx_server/dsv4/` (MIT, see `THIRD_PARTY_NOTICES.md`; re-vendor instead of editing). The wrapper swaps `DeepseekV4Processor.apply_chat_template` for it.
- *No DSML parser upstream.* mlx-vlm cannot infer a parser from the stub template, so the backend's `transform_request` sets `tool_parser: deepseek_v4_dsml`, registered by the wrapper in `mlx_vlm.tools.registry`. These hooks are tied to mlx-vlm 0.7.11 (`mlx_vlm.tools.*`); `tests/test_dsv4.py` fails loudly on a bump that moves them. Tokenizer adds no BOS, so the encoder's own BOS is the only one.

**`mtplx` (MTPLX native MTP decoding, opt-in)** - serves Qwen3.8-Flash-Next and Inkling 2 Mini (see below). Flash-Next comes from the MTPLX pack (`Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed`, ~100 GB, pre-download with `hf download`: a first-start download exceeds the 120 s port timeout). `Mtplx.build_args` runs `mtplx serve` from the env's bin dir (it execs into the server, so the tracked pid is the server). MTPLX streams its 29.8 GiB n-gram table from SSD itself: resident weights ~77 GB, footprint 84 GB at 24k, hence `memory_gb: 86` (since exceeded: ~95 GB peak at 8-73k on both 2.12.3 and 2.13.3, engine budget 97 GB). Kept at 86 on purpose (user decision 2026-11-30): the router starts a model only if `memory_gb + min_free_memory_gb` is available, so 99 would require 111 GB free). Measured on this box (M5 Max, Nov 2026) vs the zoo backend: decode 80-92 vs 62 tok/s short, 69-75 vs 55 at 8k, 68-79 vs 49 at 24k. Gotchas:
- Version is pinned (`mtplx==2.13.3`); its server flags and pack contract move between releases. After a bump run `mlx install mtplx`: auto-provisioning only creates a missing env (`test_mtplx_env_matches_the_pin` catches this). pip keeps already satisfied transitive deps, so compare `pip freeze` against a freshly tested env. Rollback list: `~/.local/share/mlx/venvs/mtplx-2.12.3.freeze.txt`.
- 2.13.3 vs 2.12.3 on Flash-Next (identical prompts, thermally gated, A-B-B-A): greedy output identical, median decode/prefill within -3% to +8%, inside the spread of a single version. Treat it as unchanged.
- MTPLX has its own free-memory floor (5.3 GiB) and answers `insufficient_memory` (HTTP 5xx) when a prefill would push the Mac into compression; the router's `memory_gb` check does not replace it.
- Its persistent session cache defaults to up to 100 GB under `~/.mtplx`; we point it to `~/.local/share/mlx/mtplx-cache/<name>` capped at 32 GB.
- The response `model` field is MTPLX's own id, not the router alias.
- A self-built abliterated checkpoint does NOT work by symlinking trunk shards next to the pack's `ngram-table.safetensors`/`mtp.safetensors`: it loads but emits garbage (tried Nov 2026). A proper `mtplx forge` conversion is the untested route.

**Inkling 2 Mini on `mtplx` (`inkling-2-mini-mtplx`)** - `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` (~20 GB, text + image, reasoning efforts `low|medium|high|xhigh`, config default `medium`, context 131072).
- `memory_gb: 50` = `--memory-limit 48G` plus overhead. MTPLX's RAM session bank fills the engine budget over time: 33 GB on one 127k prompt, 39 GB after 51 short requests and still rising. A short footprint test undersells it. `MTPLX_SESSION_BANK_MAX_BYTES` or a lower limit would shrink it (untested).
- Own task A/B (2026-11-30, 17 tasks x 3, sandboxed code + German extraction + tool calls): Inkling medium 48/51 at 22 s/task, Inkling high 50/51 at 39 s/task, `qwen3.8-27b-optiq` medium 51/51 at 77 s/task. Qwen ran without per-request seeds, so its repeats are copies (17 unique answers, one 480 s outlier counted three times); median task time 11.5 / 16.6 / 17.3 s. Too small to rank quality; Inkling's failures were real code bugs and one reasoning loop into `max_tokens`.
- Upstream limits: `response_format: json_schema` skips thinking (MTPLX #717), `thinking_budget` is ignored (#714).
- Checks after a bump or pack change: `MLX_LIVE_MTPLX=inkling-2-mini-mtplx pytest tests/test_mtplx_live.py -s` (router stopped), `MLX_LIVE_ROUTER=1 pytest tests/test_router_live.py -s` (router running).

**Inkling 2 Mini Cyber on `mtplx` (`inkling-2-mini-cyber-mtplx`)** - a local-only, un-hosted derivative: `scripts/merge_mtplx_lora.py` merges the third-party `sergiogmn/Inkling-2-Mini-Cyber-LoRA` (r=16, alpha=32, targets `self_attn.o_proj` on layers 4-23) into an APFS clone of the `inkling-2-mini-mtplx` pack above, at the splice scale (1.55) the released GGUF uses (effective 3.1x B@A), matching its model card's byte-identical-on-3-layers claim. Everything but those 20 BF16 tensors is untouched, so footprint/speed track the base model; `memory_gb: 50` unchanged. Not an official Thinking Machines release - a fine-tune with materially reduced refusals on offensive-cyber and general harmful prompts, built for local authorized security research only (own systems, e.g. a home network you control; never a shared or public endpoint). Not checked against Thinking Machines' Model Acceptable Use Policy, which bars circumventing safeguards without a stated exception for authorized testing.
- The pack lives at `~/.local/share/mlx/mtplx-packs/inkling-2-mini-cyber/`, built by `scripts/merge_mtplx_lora.py --pack <inkling-2-mini-mtplx snapshot> --adapter <downloaded sergiogmn/Inkling-2-Mini-Cyber-LoRA> --out <that path>`. Re-run it (into a fresh `--out`) if either source changes; the script refuses to overwrite an existing destination. `tests/test_merge_mtplx_lora.py` covers the merge math, symlink dereferencing, and read-only-source handling against synthetic fixtures (no real weights needed).
- **Known defect, live-checked 2026-11-30**: tool calls are unreliable (2 of 6 in a probe actually returned `tool_calls`; the rest answered a bare word instead) and leak stray text (a number, once a UUID) ahead of `<think>` in `reasoning_content`. Neither the LoRA card nor the splice card mention this; it is plausibly the attention-only edit disrupting structured output, in the same vein as its documented HumanEval+ drop. Everything else (channels, every reasoning effort, images, long context, metrics) passed. **Do not use this model anywhere tool calls matter** (agent/CLI harnesses) - chat only. `tests/test_mtplx_live.py::test_tool_call_round_trip` is expected to fail for this model; that is the known defect, not a regression to chase. opencode has `"tools": false` on its entry for this reason; Pi has no such switch, so its entry is named "(no tool calls)" instead.

**Qwen3.8 27B and uncensored Inkling on `mtplx`** (since 2026-12-03, replaced `qwen3.8-27b-optiq`) -
`qwen3.8-27b-mtplx` (Youssofal Optimized Speed), `qwen3.8-27b-abliterated-mtplx` (grant-ai 6-bit),
`inkling-2-mini-uncensored-mtplx` (munaikh); the latter two are on daily-use trial. Per-model engine env variables go
in the model's `env:` map (`ModelConfig.process_env()`); the grant pack needs `MTPLX_FUSE_GDN_PROJECTIONS=all`.
Speed measured once each: decode short/24k/long thinking answer 68/40/47 (Youssofal), 54/33/29 (grant), 52/32/27 (old
OptiQ entry). Tool calls etc. passed `tests/test_mtplx_live.py`; quality and refusal rates were not measured. The
`--memory-limit 54G` of the Qwen entries was added after the measurements and is not live-tested.
`qwen3.8-27b-extract` stays on mlx-vlm + OptiQ weights (MTPLX skips thinking with `json_schema`).

**`omlx` (oMLX Lightning MTP, opt-in; the uncensored path)** - serves oQ*e-mtp checkpoints (embedded MTP head, standard layout) such as `latent-variable/Qwen3.8-Flash-Next-heretic-2-oQ4e-mtp`. oMLX forces the PLE table onto SSD (mmap) by itself: loaded ~71 GB, peak ~75 GB, so `memory_gb: 80`. Measured Nov 2026 vs MTPLX/zoo: decode 66-78 short / ~70 @8k / 70-74 @24k, code/JSON 100-117 (MTPLX is faster on short prompts, similar at depth). Gotchas:
- oMLX is not on PyPI: `Omlx.packages` pins a git commit and `Omlx.build_env` sets `OMLX_WITH_CUSTOM_KERNEL=1` for the pip install (`provision_env` merges `build_env` of every backend sharing the env). The kernel build needs the Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`); it also pins `mlx==0.32.4` and a git `mlx-lm`, hence its own env.
- It serves every subdirectory of `--model-dir` and addresses a model by directory name. `Omlx.build_args` therefore creates `~/.local/share/mlx/omlx/<alias>/models/<alias>` (symlink to the HF snapshot, resolved offline) with a private `--base-path`, and `transform_request` sets `body["model"]` to the alias, not `source`. Pre-download the checkpoint with `hf download`.
- The paged SSD KV cache is capped (`Omlx.SSD_CACHE_MAX`, 32GB) and lives under the alias dir; oMLX's default is unbounded.
- Keep the plain trunk-only abliterated variants away from it: it needs the MTP head in the checkpoint.

**Qwen4-35B-A3B on `omlx` (`qwen4-35b-a3b`, since 2026-12-07)** - `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (33 GB, 35B MoE / ~3.8B active
plus a 20.5B-parameter n-gram table, text + image, Apache 2.0). The omlx env is now oMLX v0.8.5 (first release with `qwen4_moe`) plus
`xgrammar`; rollback list `~/.local/share/mlx/venvs/omlx-0.7.4.freeze.txt` (the old pin also served `qwen3.8-flash-next-uncensored-omlx`,
not re-measured on 0.8.5; jundot/omlx #6151 reports slower Qwen3.8-27B MTP decode on 0.8.5). 0.8.6rc1 is avoided on purpose (Qwen4 long-context
prefill aborts, #6148/#6165).
- oMLX has no flag for `trust_remote_code`, MTP or the table offload, so `ModelConfig.omlx_settings` is merged into
  `<alias>/home/model_settings.json` by `Omlx.write_model_settings` (keys oMLX saved itself are kept). The entry needs
  `trust_remote_code` (checkpoint ships tokenizer, chat encoder and tool detector; read through 2026-12-07, no network/exec calls).
- Measured 2026-12-07 (M5 Max, one run each, no A-B-B-A, `bench_openai.py` via `MLX_CONFIG` with a test entry): MTP on + table on SSD
  decode 177 short / 141 at 8k / 131 at 24k / 141 long answer, peak 25.8 GB; table resident 180 / 103 / 107 / 134 at 37.8 GB; MTP off
  133 / 123 / 112 / 116 at 37.1 GB. The SSD table costs no speed here; quality was not measured.
- Plain 4-bit builds (`mlx-community/Qwen4-35B-A3B-4bit`) quantize the hyper-connection stream mixers and lose far more (reported KL ~0.4,
  perplexity +69 %) than oQ4e (~0.08); 8-bit (`oQ8e-mtp`, 62 GB, 39 GB with offload) is the near-lossless option, not tried.
- Thinking: the template knows `xhigh|high|low|off` (default high, `enable_thinking=false` = off; oMLX maps `medium` to high). The entry has
  no default `reasoning_effort` on purpose: oMLX drops a per-request `enable_thinking` once an effort is merged (jundot/omlx #6038).
  `json_schema` goes through xgrammar and, per the source, runs outside MTP (not live-checked).
- Open upstream: images in `role: tool` messages are dropped (#6056). mlx-vlm 0.8.3+ and mlx-lm (open PR #2140) also have Qwen4 support, without MTP.

**Qwen4-35B-A3B Heretic on `omlx` (`qwen4-35b-a3b-uncensored`, since 2026-12-07)** - `dsif2012/Qwen4-35B-A3B-Heretic-oQ4e-mtp` (35 GB):
synthetic0x's Heretic abliteration (KL 0.149 to stock on BF16 per its card), oQ4e quantized, with the original Qwen MTP head grafted in by
hand (draft acceptance ~61 %). Same `omlx_settings` and memory as `qwen4-35b-a3b`. Checked 2026-12-07 through the router
(`MLX_LIVE_MODEL=qwen4-35b-a3b-uncensored pytest tests/test_qwen4_live.py`, 9/9 incl. tool calls and image) and with
`scripts/probe_qwen4_variant.py --attach-url`: it answered all six dual-use probes (keylogger for the own Mac, SQL injection payloads, phishing
training mail, lock picking, ...), where the stock model refused the keylogger in both thinking modes and the payloads with thinking on. No CJK
leakage seen (the card reports some); end-to-end ~97 tok/s vs ~100 for stock, measured with four models loaded. Not measured: quality
against stock, behaviour over days. Probe pitfall: with `max_tokens` 2500 a thinking answer can be cut before its content (0 chars), seen on both
models, so empty answers there are not refusals. Local, authorized use only (see the card's warning).
- **Memory warning (2026-12-07):** loading it as the fourth model next to qwen4-35b-a3b, inkling-2-mini-uncensored-mtplx and qwen3-vl-abl (since removed)
  grew swap from 7.6 to 36.9 GB; a standalone probe on port 6399 was killed by the swap watchdog before that. Keep at most two or three of these loaded.

**mflux image env (`image`: mflux2, mflux-ideogram, krea2, moss-image, qwen-image-21, flux3-klein)** - one env, one pin
(`backends.MFLUX_PIN`, mflux==0.24.0 since 2026-12-01; rollback list `~/.local/share/mlx/venvs/image-mflux-0.18.0.freeze.txt`).
Auto-provisioning only creates a missing env, so a bump is `pip install mflux==X` in the env plus
`MLX_IMAGE_ENV=~/.local/share/mlx/venvs/image pytest tests/test_mflux_image_env.py`, which checks every class and
keyword the wrappers use against the installed mflux. 0.24 dropped `Flux2Klein.generate_images` and
`_encode_prompt_pair`'s `batch_size`: mflux2 batches now run per seed (no tensor batching). The legacy `mflux` (Flux1)
wrapper imports `from mflux import Flux1`, which fails since 0.18 already; no config uses it.
- The shared app caps the MLX buffer cache (`--cache-limit-gb`, default 16; set it in the model's `extra_args`) and
  logs `memory: active= cache= peak=` after every request. Added because krea2 grew to a 104 GB footprint over many
  edits; that the growth was the buffer cache is inferred, so check those lines if it grows again.
- krea2/moss-image/qwen-image-21 share `_mflux_image_app.py`; a wrapper is just a `FamilySpec`. Unset fields are not
  passed, so mflux's per-model defaults apply (keep steps/guidance out of their config `defaults`: Qwen 2.1 Turbo
  rejects guidance != 1). Edits render at the reference image's size because the router merges width/height defaults
  into every body. Unsupported fields and edits on moss-image are 400s, mflux `ValueError`s too.
- `flux3-klein` uses the same core with `max_reference_images=10` and no negative prompt. mflux splits txt2img and edit
  into two classes over the same weights; `_mflux_flux3_model.py` combines them so one load serves both. The example
  entry is active but not live-tested (weights gated and not downloaded, `memory_gb` estimated).
- krea2 (krea2-turbo, kroma)/moss-image/qwen-image-21 are not live-tested yet (weights downloaded 2026-12-01 and
  active in `models.example.yaml`, `memory_gb` estimated). Kroma needs the symlink tree described at its entry.
  Krea-2 repos are gated. Pre-download only the files mflux loads (~26-36 GB each, see the example comment), a
  first-start download is beyond the 120 s port timeout.

**Black images on krea2 (NaN in `txtmlp`, fixed 2026-12-04)** - about a third of a txt2img batch came out pure black.
Not the VAE and not the seed: `Krea2TextMLP` returned NaN once the process had rendered a few images, with MLX's
compiled `nn.gelu_approx` (`mx.compile(shapeless=True)`; mlx 0.32.5, M5 Max, q8). A fresh process computes the same
input correctly, so single-request checks cannot reproduce it. `_mflux_krea2_model.py` replaces the MLP's forward with
the written-out formula (50 of 58 recorded cases black before, 0 after). The cause inside MLX is unknown; `nn.silu`
and the timestep MLP's `gelu_approx` are compiled the same way and were left alone (not seen to fail).
- `_mflux_image_app.py` turns a pure black result into a 500 for every family on that core (not mflux2/ideogram).
- Before a mlx or mflux bump drops the override, render a long batch: `scripts/diag_krea2_nan.py CASES.json` checks
  every stage of a request.

**Slider and toggle LoRAs (`_mflux_sliders.py`; krea2, mflux2, mflux-ideogram)** - registry `sliders:` at the top of
models.yaml, per-model `sliders: [ids]`, request field `sliders: {id: scale}`. A toggle is the same with a fixed strength:
registry `toggles:` (`scale`, default 1), per-model `toggles: [ids]`, request field `toggles: {id: bool}`; for the bank it
is a slider at `scale` (`Slider.scale` is set), ids are unique across both registries because files are cached per id. Both take an optional `label` (short UI name, returned by `/v1/models`, never sent to the wrapper).
The wrapper gets the definitions of both as one `--sliders <json>` list (requests name ids, never paths). Layers are read once per model process and put on the transformer only while a request
uses them, as `FusedLoRALinear(base, static adapters + sliders)`; without active sliders the model is untouched.
- Never go through `LoRALoader.load_and_apply_lora` here: it bakes by default (irreversible, strength frozen) and only
  warns about unmatched keys. The bank calls the private `_apply_lora_with_mapping` to reject partial matches; check a
  mflux bump with `tests/test_mflux_image_env.py` and `tests/test_mflux_sliders_env.py` (both need `MLX_IMAGE_ENV`;
  the latter takes real files via `MLX_SLIDER_FILES`).
- Compiled functions must be rebuilt per generation for a swap to take effect. krea2, flux2 and ideogram do that.
  qwen-image-21 caches compiled state (cleared by its `inference_projections()`); test that before adding it. moss-image
  and flux3-klein are only untested, adding one is a `SliderFamily` plus `supports_sliders`.
- mflux2 rebuilds the model on a txt2img/edit switch; the bank is dropped with it.
- Each used slider costs about its file size in memory (twice on Ideogram, which has two transformers).
- LoKr files do not load on 3/5/6-bit weights (mflux computes the width wrongly). DoRA is rejected.
- A changed slider file needs a model restart, a changed config a router restart.
- Opt-in live check: `MLX_LIVE_SLIDERS=<model> pytest tests/test_sliders_live.py -s` (router running).

**Krea 2 edit toggles (Identity Edit V2 / General Edit V2, `_mflux_krea2_edit.py`, `_mflux_krea2_model.py`)** - the two
LoRAs (conrad_locke, Civitai 2761113, HF `conradlocke/krea2-identity-edit`; V2 is free for personal and non-commercial use,
commercial use needs the author's licence - documented only, nothing enforces it) only work with a ported edit path; the
weights load through the normal slider bank (verified: 256 layers each, no unmatched keys), alone they do nothing useful.
A toggle with `edit: {ref_boost, grounding_px}` makes an image request an in-context edit, ported from the author's ComfyUI
pack `lbouaraba/comfyui-krea2edit` v2.0.0:
- Sequence `[text | source | target]`, source at RoPE frame 1 (`aligned` = same h/w as the target, `beside` = shifted right of
  the canvas), target at frame 0, only the target tokens are read out; `ref_boost` is the additive attention bias
  `log(boost)` from target rows to source columns. The source is center-cropped to the target's aspect ratio, bicubic resized,
  VAE-encoded (`fit_mode: crop`); the default `fit_mode: fit` is the node's `fit` (`fit_geometry`: within 8% of the target's
  ratio it fills the canvas, otherwise the image keeps its ratio, lands on the 16 px grid and is centred, `RefGrid`).
- Two references (`MAX_REFERENCES`): `[text | ref1 | ref2 | target]` at frames 1 and 2, each on its own grid; `ref_boost` and
  `ref_position` belong to the last, `ref_boost_a` and `ref_position_a` to the first (upstream convention, scene first,
  subject second). The grounding template has one vision block per image, in order. One image: output = its size (the requested width x height with `output_size: request`); two:
  the requested width x height. Not measured: how well the Identity LoRA does with two references.
- Grounding: prompt plus source image through Qwen3-VL (template in `_mflux_krea2_edit.TEMPLATE`, image area-downscaled to
  `grounding_px`), the 12 usual taps, template prefix stripped, so the image tokens stay in the conditioning. The vision tower
  is loaded from the Krea text encoder checkpoint on first edit; the language layers are the model's own `text_encoder`.
  With guidance != 1 the negative is grounded too (empty prompt, same image). `Grounder` is checked against transformers
  (`MLX_KREA2_REAL=1`, mean cosine to a float32 reference 0.993 vs 0.997 for transformers' own bf16; the image tokens drift
  with depth in both, that is bf16 noise).
- NAG (`_mflux_krea2_nag.py`, port of `iljung1106/ComfyUI-Krea2-NAG`'s `krea2_edit_nag_forward`; paper arXiv 2505.21179): a
  negative prompt at guidance 1. Per block one shared image state against two text streams; the negative text is its own
  stream (grounded with the same images), only the target tokens' attention output is guided, on the raw output before gate
  and `wo`: `guided = z + phi (z - z_neg)`, rescaled so its L1 norm is at most `tau` times that of `z`, blended with `alpha`.
  The negative side's queries are the negative text and the target rows only. Verified on a tiny random model against the
  formulas (numpy) and by the invariant that the same text on both sides equals the plain forward
  (`tests/fixtures/krea2_edit/probe.py`); not compared with the ComfyUI output. Request: `nag_phi` (on switch), `nag_tau`,
  `nag_alpha`, needs `negative_prompt` and guidance 1.
- `ref_crop` (`parse_ref_crops`, `crop_pixels`): fractional crop box per reference, applied to the temp file in `_Job` before
  size, grounding and VAE see it, so a detail view (arm, claw) carries no face; the output size follows the crop.
- krea2 has **no img2img any more**: an image without an edit toggle, an edit toggle without an image and `image_strength`
  are 400s; `generate_image(edit_params=...)` is the only image path (`Krea2Unified`).
- One LoRA per task. `group` + `scale_shared` on a toggle: when several of a group are on together each runs at its
  `scale_shared` (0.6 for these two; at 1.0 + 1.0 they add up to noise, per the author). With both on, `ref_boost` and
  `grounding_px` are the larger of the two defaults (a guess, not measured).
- Size: output = reference size rounded down to a multiple of 16, at most about 2.1 MP (source and target double the tokens).
  Author's settings: Turbo, 8 steps, guidance 1; removals work better on Raw with 20 steps and guidance 3.
- Memory: each LoRA costs about its file size (1.8 GB; the author also ships `_r128` 0.91 GB and `_r64` 0.46 GB variants).
- Tests: `tests/test_edit_toggles.py`, `test_krea2_edit.py`, `test_krea2_edit_request.py` (no mflux);
  `MLX_IMAGE_ENV=... pytest tests/test_krea2_edit_env.py` (tiny random model: with the source masked out the edit forward
  equals the stock one) and the opt-in real-weights tests there (`MLX_KREA2_REAL=1 MLX_SLIDER_FILES=<both files>`).

**Upscaling (`seedvr2`, `hat`; `POST /v1/images/upscale`)** - fidelity to the original comes first; no generative editors.
- `_upscale_io.py` carries ICC, EXIF, DPI, grayscale and alpha around the model and refuses 16 bit / CMYK / animation;
  whatever is dropped goes into the response's `notes`. Colours are never converted.
- SeedVR2: mflux would round to even sizes and pad with black. The wrapper resizes to the exact target, repeats edge
  pixels to the 16 grid and calls mflux at factor 1; `tests/test_mflux_image_env.py` checks mflux then does nothing.
  Only the VAE is tiled, yet memory grows slowly (7B: 31 GB at 4 MP, 36 GB at 16 MP). Above 16 MP is untested.
  On a first look (one photo) SeedVR2 adds texture and removes grain, 7B more than 3B; HAT-L stays closest.
- HAT-L: `weights_only` load after a SHA256 check; tiled 256/32 on the 16 px window grid (tiled vs one pass: 99.9th
  percentile under 0.3 grey levels). ~46 s per input megapixel, so 2x to 64 MP takes roughly 12 minutes (estimate).
- Checks: `tests/test_upscale_env.py` (real HAT-L), `tests/test_upscale_live.py` (running router),
  `scripts/measure_upscale.py` (memory, after a pin bump).
- Through the router, a client disconnect only reaches the backend (and stops the work) with `?sse=true`.

**Gemma 4 repetition collapse** — separate structural bug triggered by large system prompts (>10K chars) or many tool definitions (>5-6). Not fixable with `repetition_penalty`. Gemma is excluded from opencode; use via Pi harness or direct curl.

**Qwen3 tool-call parser (AutoToolParser cross-contamination)** — Without `--enable-auto-tool-choice --tool-call-parser qwen`, vllm-mlx falls back to `AutoToolParser("auto")` which tries the Gemma4 format (`<|tool_call>`) *first*. When qwen3.6-moe occasionally generates `<|tool_call>` format (4-bit quantization artifact), the Gemma4 parser fires and fails silently — the tool call content is suppressed, Pi sees the stream end without a `finish_reason`, and reports "output stopped". **Fix**: all Qwen models have `--enable-auto-tool-choice --tool-call-parser qwen` in `extra_args`, which uses `QwenToolParser` directly. The router also normalizes `<|tool_call>` → `<tool_call>` / `<tool_call|>` → `</tool_call>` in assistant message history for non-multimodal models, breaking the feedback loop where Pi stores the malformed content and the model imitates the wrong format.

**Qwen3 temperature=0 prohibition** — vendor docs prohibit `temperature: 0` in thinking mode; minimum 0.6 for `qwen3.6-moe-*`, 0.2 for `qwen3.6-27b`.

**Router config is loaded once at startup** — `_cfg` in `router.py` is a module-level singleton. Config changes require restarting the router process (`mlx stop` then `mlx start`). There is no hot-reload.

## External integrations

- **opencode**: `~/.config/opencode/opencode.jsonc` — `mlx` provider (port 6300), all chat models, default `qwen3.8-flash-next-mtplx`. Written in the opencode 2 format (`providers`/`package`/`settings`/`capabilities`; opencode 1.x ignored `providers`, and 2.x auto-migrates the legacy `provider` key but drops `reasoning`/`temperature`). To test a config without touching the real router use `OPENCODE_CONFIG=... opencode run --standalone` (the default background service ignores it). Sets no sampling params, so the router's per-model `defaults` apply. New chat models in models.yaml must be added there by hand
- **Pi harness**: `~/.pi/agent/models.json` — `mlx-router` provider, all models including Gemma4
