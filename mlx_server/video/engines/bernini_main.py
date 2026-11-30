"""Command line for bernini-r-mlx, which only offers Python functions.

Runs inside the `bernini` engine env, so it imports nothing from mlx_server and
imports the engine only inside functions. It also fixes three things the pinned
engine does not do itself:

- editing paths load the experts without the pack's quantization and ignore
  whatever does not fit, so int4 packs would produce garbage: the loader is
  wrapped to pass the quantization and to verify the weights;
- a source video is sampled across its whole length (speeding it up), so it is
  first cut to exactly the requested frames at the model's 16 fps;
- denoising prints nothing, so every step is reported.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

FPS = 16  # fixed by the model


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bernini-R video generation and editing")
    p.add_argument("--model", type=Path, required=True, help="weight pack directory")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--video", type=Path, help="source video to edit")
    p.add_argument("--reference", type=Path, action="append", default=[])
    p.add_argument("--omega-video", type=float)
    p.add_argument("--omega-image", type=float)
    p.add_argument("--omega-text", type=float)
    p.add_argument("--eta", type=float)
    return p


def _tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        sys.exit(f"{name} not found on PATH")
    return found


def prepare_video(source: Path, target: Path, width: int, height: int, frames: int) -> None:
    """Resample to 16 fps, fill width x height (center crop) and keep the first
    `frames` frames."""
    filters = (
        f"fps={FPS},scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1"
    )
    subprocess.run(
        [_tool("ffmpeg"), "-loglevel", "error", "-y", "-protocol_whitelist", "file",
         "-i", f"file:{source}", "-vf", filters, "-frames:v", str(frames), "-an",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", f"file:{target}"],
        check=True,
    )
    probe = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", f"file:{target}"],
        check=True, capture_output=True, text=True,
    )
    available = int(probe.stdout.strip().strip(",") or 0)
    if available < frames:
        sys.exit(
            f"the source video yields only {available} frames at {FPS} fps, "
            f"but {frames} frames were requested"
        )


def prepare_reference(source: Path, target: Path, width: int, height: int) -> None:
    """Fit a reference image into the frame without distorting or cropping it."""
    from PIL import Image, ImageOps

    with Image.open(source) as image:
        ImageOps.pad(image.convert("RGB"), (width, height), color=(255, 255, 255)).save(target)


def checked_loader(original: Callable, quantization: dict | None) -> Callable:
    """Wrap mlx-video's expert loader: apply the pack's quantization and refuse
    weights that do not match the model one to one."""

    def load(model_path, config, _ignored=None, loras=None):
        import mlx.core as mx
        from mlx.utils import tree_flatten

        model = original(model_path, config, quantization, loras)
        expected = {name for name, _ in tree_flatten(model.parameters())}
        stored = set(mx.load(str(model_path)))
        unused = stored - expected
        # Rotary frequency tables are computed by the model, never stored.
        missing = {name for name in expected - stored if name != "freqs"}
        if unused or missing:
            raise RuntimeError(
                f"{Path(model_path).name}: the weights do not match the model "
                f"(quantization: {quantization}). Unused: {sorted(unused)[:5]}, "
                f"missing: {sorted(missing)[:5]}"
            )
        return model

    return load


def report_progress(scheduler_cls: type, total: int) -> None:
    """Print a line after every denoising step."""
    import mlx.core as mx

    original = scheduler_cls.step
    done = 0

    def step(self, *args, **kwargs):
        nonlocal done
        result = original(self, *args, **kwargs)
        mx.eval(result)  # the work of this step happens here, not later
        done += 1
        print(f"[bernini] step {done}/{total}", flush=True)
        return result

    scheduler_cls.step = step


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not args.video and not args.reference:
        sys.exit("give --video, --reference, or both")

    source = None
    if args.video:
        source = Path("prepared_source.mp4")
        prepare_video(args.video, source, args.width, args.height, args.frames)
    references = []
    for index, reference in enumerate(args.reference):
        prepared = Path(f"prepared_reference_{index}.png")
        prepare_reference(reference, prepared, args.width, args.height)
        references.append(str(prepared))

    print("[bernini] loading engine", flush=True)
    import mlx_video.models.wan_2.scheduler as scheduler
    import mlx_video.models.wan_2.utils as utils
    from bernini_r_mlx import pipeline_mlx

    config = args.model / "config.json"
    quantization = json.loads(config.read_text()).get("quantization") if config.exists() else None
    utils.load_wan_model = checked_loader(utils.load_wan_model, quantization)
    report_progress(scheduler.FlowUniPCScheduler, args.steps)

    options = {
        "width": args.width, "height": args.height, "num_frames": args.frames,
        "steps": args.steps, "seed": args.seed, "output_path": str(args.output),
    }
    if args.negative_prompt is not None:
        options["negative_prompt"] = args.negative_prompt
    for key, value in (
        ("omega_V", args.omega_video), ("omega_I", args.omega_image),
        ("omega_TI", args.omega_text), ("eta", args.eta),
    ):
        if value is not None:
            options[key] = value
    if references:
        options["reference_images"] = references
    if source is None:
        function = pipeline_mlx.r2v
    else:
        options["source_video"] = str(source)
        function = pipeline_mlx.rv2v if references else pipeline_mlx.v2v

    function(args.model, args.prompt, **options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
