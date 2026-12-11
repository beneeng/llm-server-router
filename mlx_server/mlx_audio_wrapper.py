"""
Loads one mlx_audio model and serves it with `_audio_app.py`: speech (TTS, voice
cloning), transcription or vocal separation.

Deliberately does NOT import mlx_audio.server (which requires webrtcvad for its
WebSocket realtime endpoint).

With `--family` (set from `audio.family` in models.yaml) the task and the request
features come from `audio_families.py`. Without it the type is auto-detected: TTS
models expose a `sample_rate` attribute, STT models do not. Override with
--type tts|stt if that is wrong.
"""
from __future__ import annotations

import concurrent.futures
from pathlib import Path

from _audio_app import Loaded, create_app
from _wrapper_base import base_parser, serve
from audio_families import FAMILIES


def _model_dir(source: str) -> Path:
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=["*.safetensors", "*.json"]))


def load(source: str, family: str | None, forced_type: str | None) -> Loaded:
    """Must run on the thread that later does the inference."""
    import mlx.core as mx

    task = FAMILIES[family].task if family else None
    if task == "separation":
        from _melroformer import load_separator

        engine = load_separator(_model_dir(source))
    elif task == "speech":
        from mlx_audio.tts.utils import load_model

        engine = load_model(source)
    elif task == "transcription":
        from mlx_audio.stt.utils import load_model

        engine = load_model(source)
    else:
        from mlx_audio.utils import load_model

        engine = load_model(source)
        kind = forced_type or ("tts" if hasattr(engine, "sample_rate") else "stt")
        task = "speech" if kind == "tts" else "transcription"
    return Loaded(source, task, family, engine, seed=mx.random.seed)


def _after_request() -> None:
    import mlx.core as mx

    mx.clear_cache()
    gb = 1024**3
    print(f"[mlx-audio] memory: active={mx.get_active_memory() / gb:.1f}GB"
          f" peak={mx.get_peak_memory() / gb:.1f}GB", flush=True)
    mx.reset_peak_memory()


def main():
    parser = base_parser("MLX Audio wrapper server")
    parser.add_argument("--family", choices=sorted(FAMILIES), default=None)
    parser.add_argument(
        "--type", choices=["tts", "stt"], default=None,
        help="Without --family: force the model type",
    )
    args = parser.parse_args()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    print(f"Loading audio model: {args.model}", flush=True)
    loaded = executor.submit(load, args.model, args.family, args.type).result()
    print(f"Model loaded (task={loaded.task}). Starting server on {args.host}:{args.port}", flush=True)
    serve(create_app(loaded, executor, _after_request), args.host, args.port)


if __name__ == "__main__":
    main()
