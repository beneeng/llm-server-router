"""Render a Blender scene into the control videos a video model can follow.

Writes into --out:
  clay.mp4         grey, studio-lit animation (for LTX "layout" control)
  depth.mp4        camera depth, near = white (for "depth" control). Inverse
                   depth by default, like the output of monocular depth
                   estimators; --depth linear for plain distance
  first_frame.png  first clay frame, to be restyled into the start image

Run inside Blender, or with the `bpy` module:

  blender -b scene.blend --python render_passes.py -- --out renders
  blender -b --factory-startup --python render_passes.py -- --demo --out renders
  python render_passes.py -- --blend scene.blend --out renders

Animate at the frame rate you render at: frame rate does not retime keyframes.
Nothing is saved back into the .blend file. Needs ffmpeg.
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _size(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must be WIDTHxHEIGHT, got {value!r}") from None
    if width < 16 or height < 16:
        raise argparse.ArgumentTypeError("size is too small")
    return width, height


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: list[str]) -> argparse.Namespace:
    """`argv` is sys.argv; Blender passes script arguments after `--`."""
    argv = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser(prog="render_passes.py", description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--blend", type=Path, help="open this file (bpy module use)")
    scene.add_argument("--demo", action="store_true", help="render a built-in example scene")
    parser.add_argument("--frames", type=_positive, default=97)
    parser.add_argument("--fps", type=_positive, default=24)
    parser.add_argument("--size", type=_size, default=(768, 448))
    parser.add_argument("--depth", choices=["inverse", "linear"], default="inverse")
    parser.add_argument("--near", type=float, help="depth shown as white (default: automatic)")
    parser.add_argument("--far", type=float, help="depth shown as black (default: automatic)")
    args = parser.parse_args(argv)
    if args.near is not None and args.far is not None and args.near >= args.far:
        parser.error("--near must be smaller than --far")
    return args


# ── scene ──────────────────────────────────────────────────────────────────

def build_demo(bpy, frames: int) -> None:
    """Boxes and a sphere on a ground plane, circled by the camera."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=40)
    for location, size in (((0, 0, 1), 2.0), ((2.6, 1.2, 0.6), 1.2), ((-2.4, 1.8, 1.5), 1.0)):
        bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    bpy.context.object.scale.z = 3.0
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, location=(-1.8, -2.0, 0.8))

    target = bpy.data.objects.new("target", None)
    target.location = (0, 0, 1)
    scene.collection.objects.link(target)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    track = camera.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    for frame in range(1, frames + 1):
        angle = math.radians(-110 + 70 * (frame - 1) / max(frames - 1, 1))
        camera.location = (10 * math.cos(angle), 10 * math.sin(angle), 4.0)
        camera.keyframe_insert("location", frame=frame)
    scene.frame_start, scene.frame_end = 1, frames


def depth_range(bpy, frames: list[int], columns: int = 48, rows: int = 27) -> tuple[float, float]:
    """Nearest and farthest surface the camera actually sees, by casting a grid
    of rays through the picture on up to ten frames of the clip."""
    scene = bpy.context.scene
    samples = frames[:: max(len(frames) // 10, 1)] + frames[-1:]
    depths: list[float] = []
    for frame in samples:
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera
        matrix = camera.matrix_world.normalized()
        to_camera = matrix.inverted()
        forward = -matrix.col[2].to_3d()
        top_right, bottom_right, bottom_left, top_left = camera.data.view_frame(scene=scene)
        for row in range(rows):
            v = (row + 0.5) / rows
            left, right = top_left.lerp(bottom_left, v), top_right.lerp(bottom_right, v)
            for column in range(columns):
                point = matrix @ left.lerp(right, (column + 0.5) / columns)
                if camera.data.type == "ORTHO":
                    origin, direction = point, forward
                else:
                    origin = matrix.translation
                    direction = (point - origin).normalized()
                hit, location, *_ = scene.ray_cast(depsgraph, origin, direction)
                if hit and (depth := -(to_camera @ location).z) > 0:
                    depths.append(depth)
    if not depths:
        raise SystemExit("the camera sees no surface")
    depths.sort()
    near, far = depths[len(depths) // 200], depths[-1]  # ignore the closest 0.5 %
    return near, max(far, near * 1.01)


# ── passes ─────────────────────────────────────────────────────────────────

def setup_clay(bpy) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "SINGLE"
    shading.single_color = (0.6, 0.6, 0.6)
    shading.show_shadows = True
    shading.show_cavity = True
    scene.world = scene.world or bpy.data.worlds.new("world")
    scene.world.color = (0.25, 0.25, 0.25)
    scene.view_settings.view_transform = "Standard"


def setup_depth(bpy, near: float, far: float, inverse: bool) -> None:
    """Give every mesh a material that emits its distance (near white)."""
    scene = bpy.context.scene
    material = bpy.data.materials.new("depth")
    if material.node_tree is None:
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    camera = nodes.new("ShaderNodeCameraData")
    distance = camera.outputs["View Z Depth"]
    if inverse:  # 1/z: nearest is the largest value
        reciprocal = nodes.new("ShaderNodeMath")
        reciprocal.operation = "DIVIDE"
        reciprocal.inputs[0].default_value = 1.0
        links.new(distance, reciprocal.inputs[1])
        distance = reciprocal.outputs[0]
        bounds = (("From Min", 1 / far), ("From Max", 1 / near), ("To Min", 0.0), ("To Max", 1.0))
    else:
        bounds = (("From Min", near), ("From Max", far), ("To Min", 1.0), ("To Max", 0.0))
    remap = nodes.new("ShaderNodeMapRange")
    remap.clamp = True
    for name, value in bounds:
        remap.inputs[name].default_value = value
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(distance, remap.inputs["Value"])
    links.new(remap.outputs["Result"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        if not obj.material_slots:
            obj.data.materials.append(material)
        for slot in obj.material_slots:
            slot.material = material

    world = bpy.data.worlds.new("black")
    if world.node_tree is None:
        world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0, 0, 0, 1)
    scene.world = world
    scene.render.engine = "BLENDER_EEVEE"
    # "Raw" writes the values unchanged: no tone mapping of the distances.
    scene.view_settings.view_transform = "Raw"


def render_sequence(bpy, directory: Path, frames: list[int]) -> None:
    scene = bpy.context.scene
    for index, frame in enumerate(frames, start=1):
        scene.frame_set(frame)
        scene.render.filepath = str(directory / f"{index:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[render_passes] {directory.name} {index}/{len(frames)}", flush=True)


def encode(directory: Path, fps: int, target: Path) -> None:
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-y", "-framerate", str(fps),
         "-i", str(directory / "%04d.png"), "-c:v", "libx264", "-crf", "14",
         "-pix_fmt", "yuv420p", str(target)],
        check=True,
    )


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    import bpy

    if args.demo:
        build_demo(bpy, args.frames)
    elif args.blend:
        bpy.ops.wm.open_mainfile(filepath=str(args.blend.resolve()))
    scene = bpy.context.scene
    if scene.camera is None:
        raise SystemExit("the scene has no active camera")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    scene.render.resolution_x, scene.render.resolution_y = args.size
    scene.render.resolution_percentage = 100
    scene.render.fps, scene.render.fps_base = args.fps, 1.0
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "IMAGE"
    settings.file_format, settings.color_mode = "PNG", "RGB"
    scene.render.film_transparent = False
    frames = list(range(scene.frame_start, scene.frame_start + args.frames))
    if frames[-1] > scene.frame_end:
        print(
            f"[render_passes] warning: the scene ends at frame {scene.frame_end}; "
            "later frames repeat whatever the animation holds there",
            flush=True,
        )

    near, far = args.near, args.far
    if near is None or far is None:
        auto_near, auto_far = depth_range(bpy, frames)
        near = auto_near if near is None else near
        far = auto_far if far is None else far
    print(f"[render_passes] depth range {near:.2f} .. {far:.2f}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        clay, depth = Path(tmp) / "clay", Path(tmp) / "depth"
        clay.mkdir()
        depth.mkdir()
        setup_clay(bpy)
        render_sequence(bpy, clay, frames)
        shutil.copy(clay / "0001.png", out / "first_frame.png")
        encode(clay, args.fps, out / "clay.mp4")
        setup_depth(bpy, near, far, args.depth == "inverse")  # last: replaces materials
        render_sequence(bpy, depth, frames)
        encode(depth, args.fps, out / "depth.mp4")
    print(f"[render_passes] wrote clay.mp4, depth.mp4, first_frame.png to {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv)
