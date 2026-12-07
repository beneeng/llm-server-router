"""HAT-L classical super-resolution server (PyTorch on MPS), runs in the `upscale` env.

`--model` is the directory with the x2 and x4 weights (_hat_weights.py).
float32 throughout; large images run in overlapping tiles:
  - tiles start on HAT's 16 px window grid, so each tile partitions its windows
    like a neighbouring one does,
  - the outer quarter of every overlap has weight 0 (the model lacks context
    there), the middle half cross-fades.

torch and spandrel are imported lazily so tests can drive the tiling without them.
"""
from __future__ import annotations

import concurrent.futures
from collections.abc import Callable
from pathlib import Path

import numpy as np

import _upscale_app as core
from _hat_weights import WEIGHTS, verified_path
from _wrapper_base import serve

SPEC = core.UpscaleSpec(label="hat", scales=tuple(WEIGHTS), seeded=False)
TILE = 256
OVERLAP = 32
_WINDOW = 16


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Tile origins along one axis: on the window grid, overlapping by at least `overlap`."""
    starts = [0]
    while starts[-1] + tile < length:
        last = -(-(length - tile) // _WINDOW) * _WINDOW  # the last tile reaches the edge
        starts.append(min(starts[-1] + tile - overlap, last))
    return starts


def _weight(size: int, at_start: bool, at_end: bool, overlap: int) -> np.ndarray:
    """Blend weight of one tile along one axis, in output pixels."""
    weight = np.ones(size, np.float32)
    margin, ramp = overlap // 4, max(overlap // 2, 1)
    rise = np.clip((np.arange(size, dtype=np.float32) - margin + 0.5) / ramp, 0.0, 1.0)
    if not at_start:
        weight *= rise
    if not at_end:
        weight *= rise[::-1]
    return weight


def tiled_upscale(image: np.ndarray, scale: int, run: Callable[[np.ndarray], np.ndarray], tile: int,
                  overlap: int, progress: Callable[[int, int], None]) -> np.ndarray:
    """Apply `run` (H x W x 3 float32 -> scaled) tile by tile and blend the results."""
    height, width = image.shape[:2]
    tiles = [(y, x) for y in tile_starts(height, tile, overlap) for x in tile_starts(width, tile, overlap)]
    out = np.zeros((height * scale, width * scale, 3), np.float32)
    total = np.zeros((height * scale, width * scale, 1), np.float32)
    for index, (y, x) in enumerate(tiles, 1):
        piece = image[y:y + tile, x:x + tile]
        result = run(piece)
        h, w = piece.shape[:2]
        wy = _weight(h * scale, y == 0, y + h == height, overlap * scale)
        wx = _weight(w * scale, x == 0, x + w == width, overlap * scale)
        weight = (wy[:, None] * wx[None, :])[..., None]
        out[y * scale:(y + h) * scale, x * scale:(x + w) * scale] += result * weight
        total[y * scale:(y + h) * scale, x * scale:(x + w) * scale] += weight
        progress(index, len(tiles))
    out /= total
    return out


def load_models(directory: Path, device: str) -> dict:
    """{scale: spandrel model} for every HAT-L weights file."""
    import torch
    from spandrel import ModelLoader

    models = {}
    for scale in WEIGHTS:
        state = torch.load(verified_path(directory, scale), map_location="cpu", weights_only=True)
        model = ModelLoader().load_from_state_dict(state)
        if model.architecture.id != "HAT" or model.scale != scale:
            raise ValueError(f"expected a x{scale} HAT model, got x{model.scale} {model.architecture.id}")
        models[scale] = model.eval().to(device)
    return models


def tile_runner(model, device: str) -> Callable[[np.ndarray], np.ndarray]:
    import torch

    def run(piece: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(piece.copy()).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            result = model(tensor)  # spandrel pads to the window size, crops and clamps to 0..1
        return result[0].permute(1, 2, 0).cpu().numpy()

    return run


class HatEngine:
    def __init__(self, models: dict, device: str):
        self._runners = {scale: tile_runner(model, device) for scale, model in models.items()}

    def __call__(self, rgb: np.ndarray, size: tuple[int, int], seed: int,
                 progress: Callable[[int, int], None]) -> np.ndarray:
        scale = size[0] // rgb.shape[1]
        out = tiled_upscale(rgb.astype(np.float32) / 255.0, scale, self._runners[scale],
                            TILE, OVERLAP, progress)
        return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main() -> None:
    args = core.build_parser("mlx HAT-L upscaling server", max_megapixels=64).parse_args()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def load() -> HatEngine:
        return HatEngine(load_models(Path(args.model).expanduser(), "mps"), "mps")

    def release() -> None:
        import torch

        print(f"[hat] memory: mps driver={torch.mps.driver_allocated_memory() / 2**30:.1f}G", flush=True)
        torch.mps.empty_cache()

    print(f"[hat] loading {args.model}", flush=True)
    engine = executor.submit(load).result()
    app = core.create_app(SPEC, engine, executor, args.model,
                          max_megapixels=args.max_megapixels, after_request=release)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
