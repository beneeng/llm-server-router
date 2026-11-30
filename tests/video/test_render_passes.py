"""tools/blender/render_passes.py: argument handling here; real renders opt-in.

    MLX_BPY_PYTHON=/path/to/python-with-bpy pytest tests/video/test_render_passes.py
    # or MLX_BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

from mlx_server.video.media import probe

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "blender" / "render_passes.py"


def _load():
    spec = importlib.util.spec_from_file_location("render_passes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # must not need bpy
    return module


@pytest.mark.parametrize("argv", [
    ["blender", "-b", "x.blend", "--python", "render_passes.py", "--", "--out", "o"],
    ["render_passes.py", "--", "--out", "o"],
    ["render_passes.py", "--out", "o"],
])
def test_arguments_are_read_after_the_double_dash(argv):
    args = _load().parse_args(argv)
    assert (args.out, args.frames, args.fps, args.size) == (Path("o"), 97, 24, (768, 448))
    assert args.depth == "inverse"


@pytest.mark.parametrize("bad", [
    ["--out", "o", "--size", "big"], ["--out", "o", "--frames", "0"],
    ["--out", "o", "--near", "5", "--far", "2"], [],
])
def test_bad_arguments_are_refused(bad):
    with pytest.raises(SystemExit):
        _load().parse_args(["render_passes.py", *bad])


# ── real renders ───────────────────────────────────────────────────────────

def _command(args: list[str]) -> list[str] | None:
    if python := os.environ.get("MLX_BPY_PYTHON"):
        return [python, str(SCRIPT), "--", *args]
    if blender := os.environ.get("MLX_BLENDER"):
        return [blender, "-b", "--factory-startup", "--python-exit-code", "1",
                "--python", str(SCRIPT), "--", *args]
    return None


needs_blender = pytest.mark.skipif(
    _command([]) is None, reason="set MLX_BPY_PYTHON or MLX_BLENDER to render"
)


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("render")
    command = _command(["--demo", "--out", str(out), "--frames", "9", "--size", "192x128"])
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return out


def _frame(video: Path, index: int, target: Path) -> Image.Image:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(video),
         "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", str(target)], check=True,
    )
    return Image.open(target).convert("RGB")


@needs_blender
@pytest.mark.parametrize("name", ["clay.mp4", "depth.mp4"])
def test_passes_have_the_requested_shape(demo, name):
    info = probe(demo / name)
    assert (info.width, info.height, info.frames, info.fps) == (192, 128, 9, 24)


@needs_blender
def test_first_frame_matches_the_clay_pass(demo, tmp_path):
    still = Image.open(demo / "first_frame.png").convert("RGB")
    assert still.size == (192, 128)
    first = _frame(demo / "clay.mp4", 0, tmp_path / "f.png")
    assert max(ImageStat.Stat(ImageChops.difference(still, first)).mean) < 6


@needs_blender
def test_clay_shows_shaded_geometry_that_the_camera_moves_around(demo, tmp_path):
    first = _frame(demo / "clay.mp4", 0, tmp_path / "a.png")
    last = _frame(demo / "clay.mp4", 8, tmp_path / "b.png")
    assert ImageStat.Stat(first.convert("L")).stddev[0] > 10  # not a flat image
    assert max(ImageStat.Stat(ImageChops.difference(first, last)).mean) > 2


@needs_blender
def test_depth_is_grey_and_near_is_bright(demo, tmp_path):
    image = _frame(demo / "depth.mp4", 0, tmp_path / "d.png")
    red, green, blue = ImageStat.Stat(image).mean
    assert abs(red - green) < 2 and abs(green - blue) < 2
    grey = image.convert("L")
    # The ground runs from the camera into the distance: the bottom edge is near.
    near = ImageStat.Stat(grey.crop((0, 118, 192, 128))).mean[0]
    far = ImageStat.Stat(grey.crop((0, 0, 192, 10))).mean[0]
    assert near > far + 40
    assert grey.getextrema()[1] > 150


@needs_blender
def test_inverse_depth_spreads_the_foreground_more_than_linear(demo, tmp_path):
    out = tmp_path / "linear"
    command = _command(
        ["--demo", "--out", str(out), "--frames", "9", "--size", "192x128", "--depth", "linear"]
    )
    subprocess.run(command, check=True, capture_output=True, timeout=600)

    inverse = _frame(demo / "depth.mp4", 0, tmp_path / "i.png").convert("L")
    linear = _frame(out / "depth.mp4", 0, tmp_path / "l.png").convert("L")

    # The middle distance is much darker with inverse depth: it keeps the
    # brightness range for what is close.
    middle = (0, 55, 192, 75)
    assert ImageStat.Stat(inverse.crop(middle)).mean[0] < (
        ImageStat.Stat(linear.crop(middle)).mean[0] - 25
    )
