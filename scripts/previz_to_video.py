#!/usr/bin/env python3
"""From a rough 3D scene to a finished clip, through the local router.

  1. ask the video model for its frame rate, frame grid and size
  2. render the scene in Blender (clay and depth pass)
  3. restyle the first clay frame with an image model (or use your own)
  4. submit the control video as a /v1/videos job, wait, download

Example (router running, models from config/models.example.yaml):

  scripts/previz_to_video.py --blend scene.blend --model ltx-2.5 \\
      --image-model flux2-klein-hifi \\
      --style-prompt "a lighthouse on a rocky coast at dusk, photographic" \\
      --prompt "waves break against the rocks as the camera circles the lighthouse" \\
      --out renders/lighthouse

`--control layout` (default) follows the clay animation, `--control depth` the
depth pass (also works with wan-vace-1.3b).

Run with the tool venv python (needs httpx):
  ~/.local/share/uv/tools/mlx-server/bin/python scripts/previz_to_video.py ...
"""
from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

RENDER_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "blender" / "render_passes.py"
_APP = "/Applications/Blender.app/Contents/MacOS/Blender"
_PASSES = {"layout": "clay.mp4", "depth": "depth.mp4"}
POLL_SECONDS = 5.0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    scene = p.add_mutually_exclusive_group(required=True)
    scene.add_argument("--blend", type=Path, help="Blender file with an animated camera")
    scene.add_argument("--demo", action="store_true", help="use the built-in example scene")
    p.add_argument("--out", type=Path, required=True, help="directory for renders and result")
    p.add_argument("--model", required=True, help="video model alias")
    p.add_argument("--prompt", required=True, help="what happens in the clip")
    p.add_argument("--control", choices=sorted(_PASSES), default="layout")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--style-prompt", help="how the first frame should look")
    start.add_argument("--first-frame", type=Path, help="use this start image instead")
    p.add_argument("--image-model", default="flux2-klein-hifi")
    p.add_argument("--seconds", type=float)
    p.add_argument("--size", help="WIDTHxHEIGHT (default: the model's)")
    p.add_argument("--seed", type=int)
    p.add_argument("--field", action="append", default=[], metavar="NAME=VALUE",
                   help="extra form field for POST /v1/videos, e.g. lora='{...}'")
    p.add_argument("--router", default="http://127.0.0.1:6300")
    tool = p.add_mutually_exclusive_group()
    tool.add_argument("--blender", help="Blender executable")
    tool.add_argument("--bpy-python", help="a Python with the bpy module, instead of Blender")
    p.add_argument("--render-only", action="store_true", help="stop after rendering")
    return p


def _checked(response: httpx.Response) -> httpx.Response:
    if response.status_code >= 400:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text
        sys.exit(f"{response.request.method} {response.request.url.path} failed "
                 f"({response.status_code}): {message}")
    return response


def _render_command(args: argparse.Namespace, options: list[str]) -> list[str]:
    if args.bpy_python:
        source = ["--demo"] if args.demo else ["--blend", str(args.blend)]
        return [args.bpy_python, str(RENDER_SCRIPT), "--", *source, *options]
    blender = args.blender or shutil.which("blender") or (_APP if Path(_APP).exists() else None)
    if blender is None:
        sys.exit("Blender not found: install it (brew install --cask blender) "
                 "or pass --blender / --bpy-python")
    scene = ["--factory-startup"] if args.demo else [str(args.blend)]
    demo = ["--demo"] if args.demo else []
    return [blender, "-b", *scene, "--python-exit-code", "1",
            "--python", str(RENDER_SCRIPT), "--", *demo, *options]


def _frames(capabilities: dict, seconds: float, fps: float) -> int:
    grid = capabilities["frames"]
    steps = max(round((seconds * fps - grid["offset"]) / grid["step"]), 0)
    highest = (grid["max"] - grid["offset"]) // grid["step"]
    return grid["offset"] + min(steps, highest) * grid["step"]


def _wait(client: httpx.Client, video_id: str) -> dict:
    last = None
    while True:
        job = _checked(client.get(f"/v1/videos/{video_id}")).json()
        state = (job["status"], job.get("stage"), job.get("progress"))
        if state != last:
            print(f"{job['status']}  {job.get('stage') or ''}  {job.get('progress', 0)}%",
                  flush=True)
            last = state
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(POLL_SECONDS)


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    args = _parser().parse_args(argv)
    client = client or httpx.Client(base_url=args.router, timeout=httpx.Timeout(30, read=3600))

    # Everything that can be wrong is checked before the render starts.
    caps = _checked(client.get("/v1/videos/capabilities", params={"model": args.model})).json()
    mode = caps["modes"].get("control")
    if mode is None or args.control not in caps["control_types"]:
        sys.exit(f"model {args.model} cannot do {args.control!r} control; "
                 f"available: {caps['control_types'] or 'none'}")
    styled = bool(args.style_prompt or args.first_frame)
    start_field = next(
        (field for field in ("input_reference", "input_references")
         if f"{field}:image" in mode["optional"]),
        None,
    )
    if not args.render_only:
        if args.control == "layout" and not styled:
            sys.exit("layout control needs a styled first frame: give --style-prompt "
                     "or --first-frame (without one the result stays grey)")
        if styled and start_field is None:
            sys.exit(f"model {args.model} takes no start image in control mode")

    fps = caps["default_fps"]
    frames = _frames(caps, args.seconds or caps["default_seconds"], fps)
    size = args.size or caps["default_size"]
    width, height = (int(v) for v in size.split("x"))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    options = ["--out", str(out), "--frames", str(frames), "--fps", str(int(fps)), "--size", size]
    subprocess.run(_render_command(args, options), check=True)
    if args.render_only:
        print(f"rendered into {out}")
        return 0

    start = args.first_frame
    if args.style_prompt:
        print(f"styling the first frame with {args.image_model} ...", flush=True)
        reply = _checked(client.post("/v1/images/edits", json={
            "model": args.image_model,
            "prompt": args.style_prompt,
            "images": [base64.b64encode((out / "first_frame.png").read_bytes()).decode()],
            "edit_mode": True,
            "width": width,
            "height": height,
        })).json()
        start = out / "styled_first_frame.png"
        start.write_bytes(base64.b64decode(reply["data"][0]["b64_json"]))

    fields = {
        "model": args.model, "prompt": args.prompt, "control_type": args.control,
        "num_frames": str(frames), "size": size,
    }
    if args.seed is not None:
        fields["seed"] = str(args.seed)
    for extra in args.field:
        name, _, value = extra.partition("=")
        fields[name] = value
    control = out / _PASSES[args.control]
    files = [("control_reference", (control.name, control.read_bytes()))]
    if start is not None:
        files.append((start_field, (Path(start).name, Path(start).read_bytes())))

    video_id = _checked(client.post("/v1/videos", data=fields, files=files)).json()["id"]
    print(f"job {video_id} submitted (it keeps running if you stop this script)", flush=True)
    job = _wait(client, video_id)
    if job["status"] == "failed":
        print(f"failed: {job['error']['code']}: {job['error']['message']}")
        return 1
    result = _checked(client.get(f"/v1/videos/{video_id}/content"))
    (out / "video.mp4").write_bytes(result.content)
    print(f"done: {out / 'video.mp4'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
