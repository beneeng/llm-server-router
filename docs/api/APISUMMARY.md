# MLX Router API — Quick Reference

**Single endpoint:** `http://localhost:6300`

The router proxies requests to model backends (LLM, VLM, TTS, STT, image gen) and runs video generation as jobs.
Every request that creates something must include a `model` field identifying which model to use.

## Model discovery

```bash
curl http://localhost:6300/v1/models
# → {"object":"list","data":[{"id":"qwen3.6-27b","object":"model","owned_by":"mlx-community"},...]}
```

## Activity (wait until the router is quiet)

```bash
curl http://localhost:6300/v1/activity
# → {"busy":false,"requests_in_flight":0,"video_jobs":0,"idle_seconds":742}

# Only image and video models count (for an agent whose own LLM runs on this router)
curl "http://localhost:6300/v1/activity?modality=image,video"

# Block until those have been quiet for 10 minutes
until curl -sf "http://localhost:6300/v1/activity?modality=image,video" | jq -e '.idle_seconds >= 600' >/dev/null; do sleep 30; done
```

`busy` covers proxied requests (including model loading and streaming) and queued or running video jobs. `idle_seconds` is 0 while busy. `modality` takes a comma-separated list of `text`, `embedding`, `audio`, `image` (includes upscaling), `video`; default is all. Asking does not count as activity. Requests sent directly to a backend port are not seen; a router restart resets the idle time.

## Chat (LLM / VLM)

```bash
curl -X POST http://localhost:6300/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.6-27b","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

| Parameter | Notes |
|-----------|-------|
| `model` | Alias from `models.yaml` |
| `messages` | Standard OpenAI format; image URLs for VLMs |
| `stream` | `true` → SSE `data: ...\n\n` |
| `thinking_token_budget` | Router renames to `thinking_budget` for mlx-vlm; stripped for MTP models |
| `reasoning_effort` | Forwarded as-is, except per-model `reasoning_effort_map` (config) rewrites listed values for mlx-vlm models, e.g. `high` → `xhigh` for Qwen3.8 whose template rejects `high` |
| `enable_thinking` | Router moves into `chat_template_kwargs` for mlx-lm; native for mlx-vlm and `mlx-vlm-dsv4` (selects `<think>` vs `</think>` mode) |
| `tools` | OpenAI function tools. For `mlx-vlm-dsv4` (DeepSeek-V4) the router adds `tool_parser: deepseek_v4_dsml` unless the caller sets one |

**DeepSeek-V4** (`backend: mlx-vlm-dsv4`, text-only): prompts are built with DeepSeek's reference encoder (the checkpoint's own chat template is a stub without tools). Tool calls come back as standard OpenAI `tool_calls` (parsed from DSML, also when streaming); reasoning is returned in `reasoning_content`. `enable_thinking: false` switches to non-thinking mode; `reasoning_effort: "high"|"max"` is forwarded to the encoder.

**`backend: mtplx`** (Qwen3.8-Flash-Next and Inkling 2 Mini, isolated env) is the MTPLX server with native speculative decoding. It accepts the same OpenAI chat fields; `enable_thinking` and `chat_template_kwargs` work natively (reasoning comes back in `reasoning_content`), tool calls are returned as standard `tool_calls`, and the internal `thinking_token_budget` is dropped by the router. The response `model` field carries MTPLX's own id (e.g. `mtplx-flash-next-optimized-speed`), not the router alias. The pack must be pre-downloaded. `reasoning_effort` is forwarded: Inkling 2 Mini takes `low|medium|high|xhigh` (`minimal`/`none` map to `low`; use `enable_thinking: false` to switch reasoning off), the model's server default comes from `--reasoning-effort` in `extra_args`. A `developer` message is treated as `system` by Inkling. Known MTPLX limits for Inkling 2 Mini: `response_format: json_schema` answers without a thinking phase, and a thinking budget is not applied.

**`backend: omlx`** (Qwen3.8-Flash-Next oQ*e-mtp checkpoints with an embedded MTP head, isolated env) is the oMLX server with Lightning MTP and automatic PLE-to-SSD offload. It accepts the same OpenAI chat fields; `enable_thinking` / `chat_template_kwargs` work natively and the router drops the internal `thinking_token_budget`. oMLX addresses the model by directory name, so the router rewrites `model` to the alias instead of `source`. The checkpoint must be pre-downloaded.

**Image input** (VLM only): Use `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` content blocks. Text-only models return 400.

**Video input** (mlx-vlm only, same gate as image input): Use `{"type":"video_url","video_url":{"url":"file:///path/to/clip.mp4"}}` content blocks. mlx-vlm decodes the video itself — native processors use it directly, others get up to 16 frames auto-sampled (2 fps default) and sent as images.

## Embeddings (`backend: mlx-vlm-embedding`)

```bash
curl -X POST http://localhost:6300/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-embedding","input":["first text","second text"]}'
```

OpenAI-compatible response (`data[i].embedding`). `input` is a string or a list of strings;
`encoding_format` is `float` (default) or `base64`. Inputs longer than the model's limit
(at most 8192 tokens) are truncated.

## Audio

`GET /v1/models` tells what an audio model does, in its `audio` block: `task`
(`speech` | `transcription` | `separation` | `conversion` | `music` | `edit`), `voice_cloning`, `languages`,
`max_input_chars`, `max_input_seconds` and `params` (type, default, min, max).
Everything is synchronous. Fields a model does not use are 400s, not ignored.

| Models | Endpoint |
|---|---|
| `qwen3-tts`, `chatterbox`, `voxcpm2`, `higgs-tts-3` | `POST /v1/audio/speech` |
| `whisper-large`, `whisper-turbo` | `POST /v1/audio/transcriptions` |
| `mel-roformer` | `POST /v1/audio/separations` |
| `seed-vc` | `POST /v1/audio/conversions` |
| `ace-step`, `ace-step-base`, `yue2` | `POST /v1/audio/music` (`yue2` also `/v1/audio/scores`) |
| `auk` | `POST /v1/audio/edits` |

### Speech and voice cloning

```bash
curl -X POST http://localhost:6300/v1/audio/speech -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen3-tts\",\"input\":\"Hallo zusammen\",\"lang_code\":\"de\",
       \"ref_audio\":\"$(base64 -i my-voice.wav)\",\"ref_text\":\"What the sample says\",
       \"response_format\":\"wav\"}" --output speech.wav
```

Returns audio bytes (`response_format`: mp3 (default), wav, flac, opus, pcm).
`ref_audio` is the base64 of a voice sample (required for `chatterbox`, max 60 s).
Long texts: split them yourself (`max_input_chars`).

| Model | Fields besides `input`, `ref_audio`, `seed` |
|---|---|
| `qwen3-tts` | `ref_text`, `lang_code`, `temperature`, `top_p`, `top_k`, `repetition_penalty` |
| `chatterbox` | `lang_code`, `exaggeration`, `cfg_weight`, `temperature`, `top_p`, `min_p`, `repetition_penalty` |
| `voxcpm2` | `cfg_value`, `inference_timesteps` (language follows the text) |
| `higgs-tts-3` | `ref_text`, `temperature`, `top_k` (language follows the text; max 800 characters). Control tokens such as `<\|emotion:fear\|>` or `<\|prosody:speed_slow\|>` belong in `input` and are passed on unchanged; the list is in the model repo's `PROMPTING.md`. Backend `mlx-audio-higgs`. Boson license: credit "Higgs Audio" by Boson AI, no product or service built on it |

A model with preset voices and no `audio` block (Kokoro) takes `voice`, `speed`,
`lang_code`, `instruct`.

### Transcription with word timestamps

```bash
curl -X POST http://localhost:6300/v1/audio/transcriptions \
  -F model=whisper-turbo -F file=@audio.mp3 -F language=de \
  -F response_format=verbose_json -F "timestamp_granularities[]=word"
```

`{"language","duration","text","segments":[{"id","start","end","text"}],"words":[{"word","start","end","probability"}]}`.
Without `response_format`: `{"text":"..."}`; `text` gives plain text. Max 1 hour.

### Vocal separation

```bash
curl -X POST "http://localhost:6300/v1/audio/separations" \
  -F model=mel-roformer -F file=@song.flac -F response_format=flac
```

`{"sample_rate","duration","format","stems":[{"name":"vocals","b64_json"},{"name":"instrumental","b64_json"}]}`.
Both stems have the input's sample rate and exact length and add up to it. Max 10
minutes. `?sse=true` streams `progress` events and ends with `done` or `error`.

### Voice conversion, music, editing

All three return `{"created","sample_rate","duration","format","b64_json","seed",...}` (`response_format`
wav|flac), accept `seed` and `?sse=true`, and reject fields a model does not take. The model's `audio.params`
and `audio.tasks` in `GET /v1/models` list the fields, defaults and ranges.

```bash
# the recording in another voice (Seed-VC, singing capable); result has the length of file
curl -X POST http://localhost:6300/v1/audio/conversions \
  -F model=seed-vc -F file=@song-vocals.wav -F reference=@target-voice.wav -F semitone_shift=0

# a song from style and lyrics (ACE-Step); duration 10-600 s
curl -X POST http://localhost:6300/v1/audio/music \
  -F model=ace-step -F task=generate -F prompt="Deutscher Pop, 100 bpm" -F lyrics="[verse]..." -F language=de -F duration=120

# the same recording in a new style (task=cover; ACE-Step keeps the structure)
curl -X POST http://localhost:6300/v1/audio/music -F model=ace-step -F file=@song.mp3 -F prompt="Jazz trio"

# instruments around a recording (ACE-Step base model, task=complete; result lies on file's sample grid)
curl -X POST http://localhost:6300/v1/audio/music -F model=ace-step-base -F task=complete -F file=@vocals.wav \
  -F prompt="Warm band" -F tracks=drums,bass,guitar

# YuE2: melody as ABC, then a cover that sings new lyrics to that melody (edit the score in between)
curl -X POST http://localhost:6300/v1/audio/scores -F model=yue2 -F file=@song.mp3
curl -X POST http://localhost:6300/v1/audio/music -F model=yue2 -F task=cover -F score="$ABC" -F prompt="Soul" -F lyrics="..."

# change words in a voice recording, keeping the voice (AuK; up to 15 s)
curl -X POST http://localhost:6300/v1/audio/edits -F model=auk -F file=@clip.wav -F old_text="sieben" -F new_text="neun"
```

Limits: ACE-Step prompt 512 and lyrics 4096 characters, file 6-600 s; YuE2 about 6 minutes of output; AuK
rewrites the whole clip (small differences everywhere; sung lyrics often do not change; only English/Mandarin
are claimed by its authors). Results of music tasks are 48 kHz stereo. Sound quality is not judged by the server.

## Image Generation

### Synchronous (all backends)

```bash
curl -X POST http://localhost:6300/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"flux2-klein-fast","prompt":"a red cat"}' \
  | python3 -c "import sys,json,base64; open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

### SSE streaming (mflux2, mflux-ideogram, krea2, moss-image, qwen-image-21, flux3-klein — append `?sse=true`)

```bash
curl -X POST "http://localhost:6300/v1/images/generations?sse=true" \
  -H "Content-Type: application/json" \
  -d '{"model":"flux2-klein-fast","prompt":"a red cat"}'
```

SSE events (each line: `data: <json>\n\n`):

| Event | Format | Backends |
|-------|--------|---------|
| progress | `{"type":"progress","step":N,"total":N,"percent":N,"eta_seconds":N}` | all |
| done | `{"type":"done","created":N,"data":[{"b64_json":"...","revised_prompt":"..."}]}` | all |
| error | `{"type":"error","message":"..."}` | all |

A request rejected before generation starts also arrives this way under `?sse=true` (HTTP 200): the router adds
`"error":{"message","type":"backend_error","code":400}` to the event, then sends `data: [DONE]`. Without SSE it is a
JSON body `{"error":{"message","type"}}`. Image backends log the reason as `[<backend>] error <status>: <message>`;
wrong JSON types are a 422 in the same shape.

### Slider and toggle LoRAs (mflux2, mflux-ideogram, krea2)

```bash
curl -s http://localhost:6300/v1/models   # entries with "sliders": [{id, min, max, trigger?, label?, description?}]
                                          # and "toggles": [{id, scale, trigger?, label?, description?}]

curl -X POST http://localhost:6300/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"krea2-turbo","prompt":"a portrait","seed":42,
       "sliders":{"krea2-detail":1.5,"krea2-realism":-1},"toggles":{"film-grain":true}}'
```

- Value = raw LoRA scale inside the slider's `min`..`max`; negative values allowed. 0 / omitted = off.
- Toggle = an optional LoRA at a fixed strength (`scale` from the config): `true` = on, `false` / omitted = off. Only
  booleans are accepted. Triggers work as for sliders; sliders and toggles combine (toggles are applied after sliders).
- Works on generations and edits, for all `n` images. OpenAI SDK clients pass it via `extra_body`.
- An active slider's `trigger` is appended to the prompt unless already there; `revised_prompt` shows the result.
  Ideogram JSON captions: write the trigger into the caption yourself (400 otherwise).
- 400: model without sliders / toggles, unknown id, out of range, not a number (not a boolean for a toggle).
  500: the configured file cannot be used.
- First use of a slider or toggle reads its file (a few seconds); it stays cached until the model restarts.

Config (`models.yaml`; restart the router after changes):

```yaml
sliders:                       # registry
  krea2-detail:
    path: ~/.local/share/mlx/loras/detail_slider.safetensors   # local file only
    min: -2
    max: 2
    trigger: xTriggerWord      # optional
    label: Detail              # optional, short name for UIs
    description: Level of detail   # optional
models:
  - name: krea2-turbo
    backend: krea2
    sliders: [krea2-detail]    # ids this model offers, in application order
    toggles: [film-grain]
toggles:                       # registry; ids are unique across sliders and toggles
  film-grain:
    path: ~/.local/share/mlx/loras/film_grain.safetensors
    scale: 0.8                 # strength while on (default 1, not 0)
    trigger: xFilmGrain        # optional
    label: Film grain          # optional, short name for UIs
    description: Film grain    # optional
```

### Ideogram 4 (mflux-ideogram backend)

```bash
curl -X POST http://localhost:6300/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"ideogram-4","prompt":"a photorealistic red cat on a rooftop at sunset"}'
  | python3 -c "import sys,json,base64; open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

| Parameter | Notes |
|-----------|-------|
| `preset` | `V4_TURBO_12` / `V4_DEFAULT_20` (default) / `V4_QUALITY_48` — takes precedence over `steps` |
| `steps` | 12/20/48 auto-map to the matching preset schedule; other values use flat guidance=7.0 |
| `negative_prompt` | Ignored (not supported by Ideogram 4 API) |

No img2img or edit support. Batch (`n>1`) generates images sequentially.

### Krea 2, MOSS-Image, Qwen-Image 2.1 (backends `krea2`, `moss-image`, `qwen-image-21`)

Config entries (`models.example.yaml`): `krea2`, `moss-image`, `qwen-image-2.1` (editing stage), `qwen-image-2.1-turbo`.
Fields that are not set (by you or the model's config defaults) use the mflux model's own defaults.

| Parameter | Backends | Notes |
|-----------|----------|-------|
| `negative_prompt` | all three | |
| `scheduler` | krea2, qwen-image-21 | validated by mflux |
| `step_cache_ratio` | moss-image, qwen-image-21 | skips transformer passes for speed |
| `teacache_ratio` | qwen-image-21 | deprecated alias of `step_cache_ratio`; both with different values = 400 |
| `uncond_skip_layers` | moss-image | list of ints, default `[22]` |
| `pid_decode`, `pid_degrade_sigma` | krea2 | PID decoder instead of the VAE decoder |

A field the backend does not take is a 400, not ignored. mflux's own checks (e.g. Qwen-Image 2.1 Turbo step/guidance
limits) come back as 400 with mflux's message (as an `error` event under SSE). `moss-image` is text-to-image only:
`images` or `/v1/images/edits` is a 400.

### FLUX 3 Image Klein (backend `flux3-klein`)

Config entry (`models.example.yaml`): `flux3-klein` (distilled, 16 steps; the Base variant defaults to 50 steps).
Text-to-image and editing with 1-10 reference images in `images` (either endpoint). An edit takes its size from the
first reference (width/height/size are ignored); references are downscaled by mflux (about 4 MP for a single one,
1 MP each for several). `guidance_scale` applies to Base only; the distilled model ignores it. `negative_prompt`,
`image_strength`, the family-specific fields above and more than 10 images are a 400. No prompt upsampling: send
detailed prompts.

### Image-to-image editing (mflux2, krea2, qwen-image-21, flux3-klein)

```bash
curl -X POST http://localhost:6300/v1/images/edits \
  -H "Content-Type: application/json" \
  -d '{"model":"flux2-klein-fast","prompt":"as an oil painting","images":["<base64>"],"image_strength":0.6}'
```

On mflux2, `/v1/images/edits` is an alias for `/v1/images/generations` with `edit_mode=true`.
On qwen-image-21, `images` alone selects editing (on either endpoint); exactly one image, and the output has its
size (width/height/size are ignored).

#### Krea 2 edits (edit toggles)

krea2 has no img2img. An edit is an **in-context edit** and needs an edit toggle (`/v1/models` shows them: a toggle
with `edit: {ref_boost, grounding_px}`; example: `identity-edit`, `general-edit`). The reference image goes into the
model as extra tokens and, together with the prompt, through Qwen3-VL.

```bash
curl -X POST http://localhost:6300/v1/images/edits \
  -H "Content-Type: application/json" \
  -d '{"model":"krea2-turbo","prompt":"full body, on a beach, red coat","images":["<base64>"],
       "toggles":{"identity-edit":true},"steps":8,"guidance_scale":1}'
```

- One LoRA per task. Both edit toggles of a `group` on together run at their `scale_shared` (0.6 each), because at
  full strength they add up to noise.
- Optional request fields (only with an edit toggle, 400 otherwise): `ref_boost` (>0, weight of the reference; default
  from the toggle, the larger one if several), `grounding_px` (0 = native; lower follows the prompt, higher keeps the
  likeness), `ref_position` (`aligned` default | `beside`, frees the layout), `fit_mode` (`fit` default | `crop`:
  how a reference of another aspect ratio meets the output; `fit` keeps its ratio and centres it, `crop` centre-crops).
  `ref_crop` (`[left, top, right, bottom]` as 0..1 fractions of the image, a list of box-or-null for two images; crops
  the reference before the edit, e.g. an arm without the face; the output size follows the crop).
  `output_size` (`reference` default | `request`): with one image the edit renders at that image's size; `request` uses
  `width` x `height` (needs both; two images always use them).
- **Two reference images** (`images` with 2 entries; at most 2): `[text | image 1 | image 2 | target]`, image i at RoPE
  frame i. `ref_boost` / `ref_position` belong to the **last** image, `ref_boost_a` (default 1) / `ref_position_a` to
  the first (the order of comfyui-krea2edit: scene first, subject second). Both go through Qwen3-VL in image order.
  `ref_boost_a` and `ref_position_a` are 400 with one image.
- **NAG** (a negative prompt for edits, which run at guidance 1): `nag_phi` (>0, the scale; switches it on, try 4),
  `nag_tau` (norm limit, default 2.5), `nag_alpha` (blend with the plain attention, 0..1, default 0.25). It uses
  `negative_prompt` (grounded with the same images) and needs `guidance_scale` 1; 400 without a negative prompt, with
  another guidance, or `nag_tau` / `nag_alpha` without `nag_phi`. About 1.5x the time per step.
- The output has the reference's size, rounded down to a multiple of 16 (not larger than ~2.1 MP, at least 16x16).
  With two images the output has the requested `width` x `height` (or the first image's size without them).
- 400: an image without an edit toggle, an edit toggle without an image, more than two images, `image_strength`,
  bad values above.

## Batch mode (all image backends: sequential)

```bash
curl -X POST http://localhost:6300/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"flux2-klein-fast","prompt":"a red cat","n":4}'
```

Images are generated one after another with seeds seed, seed+1, ... With `?sse=true`, progress events count steps across all N images; the done event contains all N images. mflux2 batches **cannot be aborted mid-generation**; krea2/moss-image/qwen-image-21/flux3-klein stop on client disconnect.

## Upscaling (`backend: seedvr2`, `backend: hat`)

Faithful upscaling of one image, no prompt. `hat-l` (HAT-L, classical super-resolution) does 2x and 4x and does not
invent texture; `seedvr2-7b` / `seedvr2-3b` (one-step restoration) take any factor and can add detail.

```bash
IMG=$(base64 -i photo.png)
echo '{"model":"hat-l","scale":4,"images":["'$IMG'"]}' | curl -s http://localhost:6300/v1/images/upscale \
  -H "Content-Type: application/json" -d @- | jq -r '.data[0].b64_json' | base64 -d > photo-4x.png
```

- Exactly one of `scale` (1-8; hat: 2 or 4) and `short_edge` (seedvr2). `seed` (default 42) is seedvr2 only.
- Response `data[0]`: `b64_json` (PNG), `width`, `height`, `source_width`, `source_height`, `notes`.
- EXIF orientation applied; other EXIF, DPI, ICC (no colour conversion), grayscale and alpha (Lanczos) are kept.
  `notes` lists what was not (e.g. XMP, an HDR gain map).
- 400: unknown fields, 16-bit / CMYK / animated input, output above the model's megapixel limit
  (example config: hat 64 MP, seedvr2 16 MP).
- `?sse=true` for progress (per tile on hat; seedvr2 has a single step). Needed for cancelling too: without it a
  disconnect does not reach the backend and the work finishes.

## Video generation (asynchronous jobs)

OpenAI Videos shape; extension field names as in vLLM-Omni; `last_frame`, `strength`, `mode` are ours.

```bash
curl http://localhost:6300/v1/videos/capabilities        # modes, inputs, sizes, LoRAs per model

# text-to-video (JSON), or with media as multipart file parts:
curl -X POST http://localhost:6300/v1/videos \
  -F model=ltx-2.5 -F prompt="the camera circles the lighthouse" \
  -F input_reference=@start.png -F last_frame=@end.png -F seconds=4

curl http://localhost:6300/v1/videos/video_ID                       # poll: status, stage, progress
curl http://localhost:6300/v1/videos/video_ID/content -o out.mp4    # ?variant=thumbnail for a JPEG
curl -X DELETE http://localhost:6300/v1/videos/video_ID             # cancel and delete
```

| Inputs | Mode |
|---|---|
| none | `t2v` |
| `input_reference` = image | `i2v` |
| `input_reference` = image + `last_frame` | `flf2v` (start and end image) |
| `input_reference` = video (+ `mask_reference`) | `v2v` |
| `input_references` (repeated images) | `ref2v` |
| `control_reference` video + `control_type` (+ image) | `control` |
| `mode=retake` / `mode=extend` + video | explicit |
| `mode=a2v` + `input_audio` (+ `input_reference` image) | explicit (audio-to-video, LTX-2.5) |

Not every model supports every mode; unsupported fields are rejected with 400.

| Model family | Modes | Notes |
|---|---|---|
| LTX-2.5 | t2v, i2v, flf2v, control (layout/depth/pose/canny), v2v (needs an IC-LoRA), retake, extend, a2v | Audio included. `retake`: `extra_params` `start_seconds`/`end_seconds`; `extend`: `extend_seconds`. Source of retake/extend: sides multiple of 32 (fast extend 64), source plus extension ≤ 481 frames. Negative prompt and guidance need `quality=high` |
| Wan 2.2 A14B i2v | i2v, flf2v | end frame experimental |
| Wan 2.2 A14B t2v | t2v, v2v (`strength`, still-image mask) | |
| Wan VACE 1.3B | t2v, ref2v, v2v (mask: image or video), control (depth/pose/canny) | |
| MiniMax-H3 | t2v, i2v, flf2v, v2v and ref2v as references | Audio; 24 fps; 22 to 362 frames |
| Bernini-R 1.3B / 14B | ref2v, v2v (+ references) | edits a video by instruction; 14B: 16 fps, ≤ 81 frames, ≤ 5 references. 1.3B: `v2v` takes no `size` (source decides), ≥ 25 frames above 12 steps |

### Audio-to-video (`a2v`): lip sync to speech or a song

```bash
curl -X POST http://localhost:6300/v1/videos \
  -F model=ltx-2.5 -F mode=a2v -F prompt="a woman sings into a microphone, medium close-up, static camera" \
  -F input_audio=@song.mp3 -F input_reference=@singer.png -F seconds=6 \
  -F 'extra_params={"audio_start_seconds": 42, "separate_voice": true}'
```

- `input_audio` (required): wav, mp3, flac, ogg, aac, or a video/m4a file (its first audio track). At most 600 s.
- `input_reference` (optional image): the first frame. It is the only way to fix who is on screen; there is no
  character-sheet input and no LoRA in this mode.
- `seconds`: clip and slice length, snapped to 8k+1 frames, at most 481 frames (20 s at 24 fps). Without it: 4 s.
- `extra_params`: `audio_start_seconds` (default 0), `separate_voice` (default false), `quality`, `low_ram`,
  `stage2_steps`. `negative_prompt` and `guidance_scale` need `quality=high`.
- `separate_voice`: for music. The isolated vocals drive the picture, the mp4 still carries the original mix.
  Instrumental passages then give little to move to.
- The mp4's audio is the source slice (48 kHz stereo AAC), not generated.
- 400 if the slice ends more than 0.05 s after the audio does.
- A whole song is a series of such jobs: cut at `audio_start_seconds`, join the clips and lay the original song over
  them (client side).

Measured on an M5 Max, 768x448, 4 s: fast ~50 s, fast with `separate_voice` ~80 s, high ~6.5 min.

Job: `status` = `queued` → `in_progress` → `completed` | `failed`; `stage` says what an in-progress job does
(`provisioning`, `downloading`, `waiting_memory`, `generating`, `postprocessing`); `error` = `{code, message}`.
One job runs at a time. The first job of a model installs its engine env and downloads its weights, which can take
hours. Finished jobs are deleted after `video_ttl_hours` (default 168).

### Control mode and 3D scenes

There is no separate 3D mode. `control` takes a **control video** that fixes camera, layout and motion, and the prompt
(plus a start image) decides the look. The video is used **as sent**: nothing extracts depth, pose or edges from
ordinary footage, so send the map matching `control_type`. Where it comes from (Blender, Unreal, another tool) does not
matter to the API.

| `control_type` | Send | LTX-2.5 | Wan VACE 1.3B |
|---|---|---|---|
| `layout` | grey clay/blocking animation | yes, needs a styled start image | no |
| `depth` | depth video, near = white | yes | yes |
| `pose` / `canny` | skeleton / edge video | yes | yes |
| start image field | | `input_reference` (optional) | not possible; give looks via `input_references` |

**3D scene to video** is a client-side helper on top of this: `scripts/previz_to_video.py` renders a Blender scene (clay + depth pass,
`tools/blender/render_passes.py`), restyles the first frame through `/v1/images/edits` (`edit_mode: true`) and submits
a `control` job:

```bash
~/.local/share/uv/tools/mlx-server/bin/python scripts/previz_to_video.py --blend scene.blend \
  --model ltx-2.5 --style-prompt "how it should look" --prompt "what happens" --out renders/shot
# --control depth works with wan-vace-1.3b too; --demo renders a built-in scene
```

A running job reserves the model's `memory_gb`: it evicts idle LLMs to fit, never interrupts a busy or protected one,
and while it runs, requests for models that do not fit next to it get 503.

## Dashboard (read-only, `GET` only)

`http://localhost:6300/_dashboard/` is a technical dashboard: settings, models, live memory, request counts and, for the
last N requests, prefill and decode tokens/s. **Never prompts or responses**: the numbers come from the mlx-vlm backends'
own content-free `/v1/metrics` (polled every 5 s, also right before an eviction) and are kept in
`~/.local/share/mlx/metrics.db`, so they survive restarts. Only mlx-vlm and mtplx models report per-request speeds (mlx-lm, omlx, audio and image do not); every model
is counted in `router_counts`. No auth, router listens on 127.0.0.1. Opt-in: set `dashboard_enabled: true` in the server config (default off, everything below returns 404).

```bash
curl http://localhost:6300/_dashboard/api/overview            # models, status, memory, router_counts
curl http://localhost:6300/_dashboard/api/config              # settings (home dir shown as ~)
curl "http://localhost:6300/_dashboard/api/requests?model=qwen3.8-27b&limit=500"   # newest first, max 5000
curl "http://localhost:6300/_dashboard/api/stats?hours=168"   # p50/p90 per prompt-size bucket
curl http://localhost:6300/_dashboard/api/cache/qwen3.8-27b   # prompt-cache counters (running models)
```

`prefill_tok_s` counts cached prompt tokens too, so it is inflated on prompt-cache hits; the first request after a model
loads is also slow (warm-up). Retention: newest `metrics_retention_rows` (default 50 000).

## Input fields injected by router (per-model defaults)

The router merges `ModelConfig.defaults` from `models.yaml` on every request.
Caller values take precedence.

**LLM defaults:** temperature, top_p, top_k, repetition_penalty, repetition_context_size, min_p, max_tokens, thinking_token_budget
**Image defaults:** steps, guidance_scale, width, height, seed

## Error responses

| Status | Meaning |
|--------|---------|
| 400 | Missing model, image on text-only model, bad request, video model on a proxy endpoint, unsupported video field, invalid `sliders` |
| 404 | Unknown model alias or video id |
| 403 / 429 / 507 | Video submit: gated repo or cross origin / queue full / not enough disk |
| 500 | Image generation failed, e.g. a configured slider file cannot be used, or (krea2, moss-image, qwen-image-21, flux3-klein) the result is pure black, a numerical failure (SSE: `error` event) |
| 503 | Backend failed to start or died during the request (stopped, evicted, crashed). A running stream ends with a `type: "error"` event (`error.type: service_unavailable`) and `[DONE]`; also a `may_evict: false` model that does not fit in memory (nothing is evicted for it) |

Non-streaming replies are the backend's decoded body with the router's own framing: the backend's
`transfer-encoding`, `content-length`, `content-encoding`, `connection`, `keep-alive`, `date` and `server`
headers are not forwarded (a chunked reply next to a content-length is rejected by Node clients); all
other backend headers are.

## For the complete spec

Read `docs/api/openapi.yaml` — it covers every endpoint, schema, and edge case.
