# Task: add an audio-to-video mode ("a2v") for LTX-2.5 to the video router

You work in `~/workspace/local_llm` (the `mlx` router, port 6300). Work directly on `main`, no branches or PRs. Read `CLAUDE.md` first, especially the section "Video generation (`mlx_server/video/`)". Delete nothing outside the scope below. When finished, report what changed and what you verified. Never claim a test passed that you did not run.

A second prompt file with the same name exists in `~/workspace/imageten-2` and builds the studio side. It depends on the API contract defined in section 3 of this file. Keep that contract exactly, or tell the user where and why you deviated.

## 1. Why

The user wants to turn an existing song into a music video: cut the song into short pieces (4 to 8 s), generate a clip for every piece whose lips and motion follow the audio of that piece, then join the clips. LTX-2.5 can do this: the engine `ltx-2-mlx` has a subcommand `a2v` (audio-to-video). The audio is frozen as conditioning, the video is generated to match it, and the output carries the original waveform of the slice. The router does not expose it yet. Today `docs` and the guides say "your own audio track is not exposed (LTX)". That is true for the router, not for the engine.

## 2. What exists in the engine (verified by reading the installed package, not by running it)

Environment `~/.local/share/mlx/venvs/ltx/`, package `ltx_pipelines_mlx` 0.18.0 (the pin in `mlx_server/video/engines/ltx.py`, commit `b82b97e3...`, v0.18.0). The command is `ltx-2-mlx a2v`. Source: `.../site-packages/ltx_pipelines_mlx/cli.py` (search for `# --- a2v`, and `_cmd_a2v`), pipelines `a2vid_distilled.py`, `a2vid_two_stage.py`, `a2vid_dfr.py`.

Flags of `a2v` (read from `cli.py`; confirm with `ltx-2-mlx a2v --help`):
- `--audio / -a PATH` required. `--audio-start SECONDS` (default 0): where the slice begins inside the file. The slice length is the clip length (`-f` frames / `--frame-rate`).
- `--prompt`, `--model`, `--output`, `--seed`, `-H`, `-W`, `-f` (frames), `--frame-rate`, `--low-ram`, `--image / -i PATH [FRAME_IDX STRENGTH ...]` (I2V anchor, same syntax as `generate`), plus the common generation arguments.
- `--distilled`: "[experimental] Distilled two-stage A2V ... the input audio frozen in both stages ... costs a `generate --distilled` render". No CFG: `--cfg-scale`, `--stg-scale`, `--negative-prompt` are rejected. Its help says: with music or loud ambience, pass the isolated vocals.
- Without `--distilled`: `A2VidPipelineTwoStage` (dev model, Euler + CFG, `--cfg-scale` default 3.0, `--stage1-steps` default 30, `--stage2-steps` default 3). Needs the dev transformer files (the router already downloads them only for `quality=high`, see `_DEV_FILES`).
- `--dfr`: needs a gated detailing LoRA. Do NOT support it.
- The output video contains the original waveform of the slice, trimmed to the clip ("The output carries the original waveform" in `a2vid_distilled.py`). Check this against the produced file (sample rate, duration, that it is the source audio and not a re-synthesis) and write down what you find.

Mapping onto the router's two quality levels (see the docstring of `ltx.py`): `fast` = `a2v --distilled`, `high` = `a2v` (dev + CFG, takes `negative_prompt` and `guidance_scale`).

Related but out of scope: `lipdub` (needs an IC-LoRA and a reference video). Do not add it.

## 3. The API contract (keep exactly)

New mode `a2v` on the existing `ltx-2.5` family.

Request: `POST /v1/videos`, multipart (media only travels as file parts, as for every other mode):
- `model` = the ltx-2.5 model name, `mode` = `a2v` (explicit; never inferred, because `first_frame` + audio must not be mistaken for `i2v`)
- `prompt`, `seed`, `size`/width/height, `fps`, `seconds` (snapped to the frame grid as for the other LTX modes: frames = 8k+1), `num_inference_steps` as for `generate` (stage 1 steps)
- file part `input_audio` (required): the audio that drives the clip. Accept at least wav, mp3, flac, m4a/aac and ogg, and also the audio stream of a video container if the file has no video stream you can use. One file, given once.
- file part `input_reference` (optional, an image): the first frame (I2V anchor at frame 0, strength 1.0). With a video here the request is rejected as for other modes.
- `extra_params` (JSON, validated against the capabilities like today): `audio_start_seconds` (float, >= 0, default 0), `quality` (`fast` | `high`, as today), `low_ram`, `stage2_steps`.
- Rejected with a clear 400 (never silently adjusted): `audio_start_seconds + seconds` beyond the audio duration (allow 0.05 s tolerance like the retake check), an audio file without any audio stream, `strength`, `loras` unless you find a reason the engine accepts them in a2v (check `_add_base_args`; if `--lora` is accepted, allow `loras` like `generate`, otherwise reject), `negative_prompt` / `guidance_scale` unless `quality=high`, `direction`/`start_seconds`/`end_seconds`/`extend_seconds`/`topology`.

Capabilities (`GET /v1/videos/capabilities`): `modes.a2v` with `required: ["input_audio:audio"]`, `optional: ["input_reference:image"]` (use the naming scheme of `_CAPABILITY_NAME` in `api.py`; the new input is called `audio` in `JobInputs` and `input_audio:audio` in the capability list). `sized` stays true (size and fps are chosen). `extra_params` gains `audio_start_seconds: float`. Update `docs/api/openapi.yaml` (the mode enum at about line 1120, the explicit-modes sentence at 1125, the extra-params description at 1188, and the new upload field) and `docs/api/APISUMMARY.md` (the LTX row about line 324). The OpenAPI file is normative.

Result: a normal completed video job; the mp4 carries the audio slice as its audio track. The job status/retention/streaming paths need no change.

## 4. Implementation plan

Read before editing: `mlx_server/video/engines/ltx.py` (whole file), `video/api.py` (`_UPLOADS`, `_classify`, `_store_upload`, `_read_body`, `_CAPABILITY_NAME`), `video/request.py` (`_mode`, `_check_inputs`, `build_job_fields`, the input labels at the top), `video/schema.py` (`Mode`, `JobInputs`), `video/capabilities.py` (`INPUTS`, `ModeSpec`), `video/media.py` (`probe`, `VideoInfo`, which only understands video streams), `video/scheduler.py` and `video/reservations.py` (memory grant per mode), `tests/video/test_video_ltx.py`, `tests/video/test_video_api.py`, `tests/video/test_video_request.py`, `tests/video/test_video_engine_envs.py`.

Changes:
1. `schema.py`: add `a2v` to `Mode`; add `audio: str | None = None` to `JobInputs`.
2. `capabilities.py`: add `"audio"` to `INPUTS`.
3. `media.py`: add an audio probe (ffprobe, same hardening as `probe`: `-protocol_whitelist file`, timeout) that returns the duration and whether an audio stream exists. Keep `VideoInfo` for video; do not overload it with a lie. A container with video AND audio sent as `input_audio` is fine: the audio is extracted by the engine (check whether the engine's `load_audio` takes a video; if not, extract a wav in the runner or at upload time with ffmpeg and store that; say which you did).
4. `api.py`: add `"input_audio": ("audio", ("audio",))` to `_UPLOADS`, extend `_classify` to recognise audio formats (suffixes from ffprobe `format_name`: wav, mp3, flac, ogg, mov/mp4/m4a audio-only), add the capability name, keep the "given twice" and size/limit checks (`_MAX_INPUT_SECONDS` applies to audio too).
5. `request.py`: `a2v` is explicit-only in `_mode`; `_check_inputs` already works from `ModeSpec`; add the input label for `audio`; validate `audio_start_seconds + seconds <= audio duration` (this check needs the probed duration: pass it the way `videos` facts are passed for `retake`).
6. `engines/ltx.py`: `_CAPABILITIES.modes["a2v"] = ModeSpec(required={"audio"}, optional={"first_frame"}, fields=_CFG_FIELDS | {...})`; add `audio_start_seconds` to `extra_params`; `check_job`: `only("audio_start_seconds", "a2v")`; in `command()` map `a2v` to subcommand `a2v` and build: `--audio <file> --audio-start <s>`, `-H -W -f --frame-rate`, the `--image <file> 0 1.0` anchor for `first_frame`, `--stage1-steps` from `num_inference_steps`, `--stage2-steps`, `--distilled` when not `high`, the CFG fields only when `high`. Do not pass `--two-stage` (a2v has no such flag; its default non-distilled path is already two-stage). `progress_parser`: a2v prints tqdm bars like the other modes; decide the stage count from what you see in a real run (distilled = 2 stages, non-distilled two-stage = 2 stages) and test the parser on the real log.
7. `downloads()`: fast needs `_BASE_FILES` only, high adds `_DEV_FILES`; nothing else changes. Check that `a2v --distilled` really needs no file beyond `_BASE_FILES` (it uses `spatial_upscaler_x2_v1_0`, `audio_vae`, `vocoder`; watch the engine's file lookups). Verify with `test_video_engine_envs.py` style feeding.
8. Memory: check what `reservations.py`/the model's `memory_gb` implies for a2v; the distilled path should need the same as `generate --distilled`.
9. Tests: extend the fake engine and the existing test files in `tests/video/`: command-line shape for fast and high (assert exact argv incl. `--distilled` and the absence of `--two-stage`), capability listing, 400 cases (missing audio, audio too short for `audio_start_seconds + seconds`, no audio stream, wrong extras for the mode, `negative_prompt` without `quality=high`), upload classification (wav, mp3, an mp4 with only audio, a video-only mp4 rejected as `input_audio`), mode never inferred. Add the a2v command lines to `test_video_engine_envs.py` so the real `ltx-2-mlx a2v` parser accepts them.
10. Docs: `CLAUDE.md` video section gets one short bullet on a2v (flags, what is rejected). Update `openapi.yaml` and `APISUMMARY.md` as above. If `config/models.example.yaml` documents LTX modes, add a2v there. The user's own `~/.config/mlx/models.yaml` needs no change (a2v uses the existing `ltx-2.5` entry); say so in your report after you checked its `video:` block.

## 5. Verify with a real run (needed, the engine path is untested here)

Run only when no other generation is queued (`curl -s localhost:6300/v1/videos | head`). One generation at a time on this machine (128 GB, a parallel job makes other jobs fail with 503).

1. Make a test audio: `curl -s localhost:6300/v1/audio/speech` can produce speech (see `docs/api/APISUMMARY.md`), or use any local 10 s wav. A sung line is better than speech, but speech is enough for a smoke test.
2. Submit: `mode=a2v`, 768x448, `seconds=4`, `fps=24`, `audio_start_seconds=2`, a still of a person as `input_reference` (any generated portrait), a prompt like "A woman sings into a microphone in a dim studio, medium close-up, lips moving with the voice, static camera." `quality=fast`.
3. Check the produced mp4: frame count 97, 24 fps, an audio track whose content and duration equal the 4 s slice starting at 2 s (compare with `ffmpeg` cutting the same slice from the source; check cross-correlation or at least duration and waveform shape). Look at 5 to 8 frames and say whether the mouth moves with the audio; you cannot hear it, so say so. Whisper is available: `POST /v1/audio/transcriptions` with `-F language=<lang>` on the output mp4 should return the spoken words if the audio is intact.
4. Repeat without `input_reference`, and once with `quality=high` if the dev files are present or you may download them (30 GB; ask the user before a download of that size).
5. Report runtimes of every run.

## 6. Constraints

- Follow the existing style and the rules "requests are rejected, never silently adjusted" and "add engine abilities to its `Capabilities`".
- No new dependency in the router venv. Pin and engine version stay as they are unless a2v does not work at v0.18.0; if so, stop and report instead of bumping.
- Do not touch Wan, Bernini, H3 engines.
- Use `~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/video` for tests (see `CLAUDE.md`). Run the whole `tests/video` suite at the end and report the real result.
- No em dashes in code, comments or docs (user preference: plain `-`).
- No commit with secrets, no leftover test media in the repo.

## 7. Hand-over notes for the studio side

When done, append to your report: the exact final field names (`input_audio`, `audio_start_seconds`, capability string), the probe behaviour for video containers, any limit you found (maximum slice length, minimum slice, sample rates), and what the engine does with a slice that starts mid-sample. The studio author needs these.
