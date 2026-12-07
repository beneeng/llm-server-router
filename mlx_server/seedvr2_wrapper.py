"""SeedVR2 (3B / 7B) upscaling server on mflux, runs in the `image` env.

`--model` is mflux's alias, `seedvr2-7b` or `seedvr2-3b`; the weights come from
`numz/SeedVR2_comfyUI` unquantized (pre-download them, see models.example.yaml).

mflux's own preprocessing rounds the target to even numbers and pads it with black
up to a multiple of 16, which the model then sees at the right and bottom edge. So
the image is resized to the exact target here, padded by repeating its edge pixels,
and handed to mflux at factor 1, where its resize and padding do nothing. The
result is cropped back. `softness` stays at mflux's 0 (higher blurs the input).
mflux matches the colours of the result to the input.

mflux is imported lazily so tests can drive the engine with a fake model.
"""
from __future__ import annotations

import concurrent.futures
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

import _upscale_app as core
from _wrapper_base import serve

SPEC = core.UpscaleSpec(label="seedvr2", scales=None, seeded=True)
_GRID = 16


class _Progress:
    """SeedVR2 has a single denoising step; report it and allow an abort before the decode."""

    def __init__(self, progress: Callable[[int, int], None]):
        self._progress = progress

    def call_in_loop(self, **_) -> None:
        self._progress(1, 2)


class SeedVR2Engine:
    def __init__(self, model, reset_callbacks: Callable[[], None]):
        self._model = model
        self._reset_callbacks = reset_callbacks

    def __call__(self, rgb: np.ndarray, size: tuple[int, int], seed: int,
                 progress: Callable[[int, int], None]) -> np.ndarray:
        width, height = size
        resized = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BICUBIC))
        padded = np.pad(resized, ((0, -height % _GRID), (0, -width % _GRID), (0, 0)), mode="edge")
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            Image.fromarray(padded).save(tmp, format="PNG", compress_level=1)
            tmp.flush()
            self._model.callbacks.register(_Progress(progress))
            try:
                result = self._model.generate_image(
                    seed=seed, image_path=Path(tmp.name), resolution=min(padded.shape[:2]))
            finally:
                self._reset_callbacks()
        return np.array(result.image.convert("RGB"))[:height, :width]


def main() -> None:
    parser = core.build_parser("mlx SeedVR2 upscaling server", max_megapixels=4.5)
    parser.add_argument("--cache-limit-gb", type=float, default=8, help="Cap of the MLX buffer cache in GiB")
    args = parser.parse_args()

    # The MLX thread that loads the model must also run every upscale.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def load():
        import mlx.core as mx
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2

        mx.set_cache_limit(int(args.cache_limit_gb * 2**30))
        return SeedVR2(model_config=ModelConfig.from_name(args.model))

    def log_memory() -> None:
        import mlx.core as mx

        gib = 2**30
        print(f"[seedvr2] memory: active={mx.get_active_memory() / gib:.1f}G"
              f" cache={mx.get_cache_memory() / gib:.1f}G peak={mx.get_peak_memory() / gib:.1f}G", flush=True)
        mx.reset_peak_memory()

    print(f"[seedvr2] loading {args.model}", flush=True)
    model = executor.submit(load).result()
    executor.submit(log_memory).result()

    def reset_callbacks() -> None:
        model.callbacks = type(model.callbacks)()  # a fresh, empty CallbackRegistry

    app = core.create_app(SPEC, SeedVR2Engine(model, reset_callbacks), executor, args.model,
                          max_megapixels=args.max_megapixels, after_request=log_memory)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
