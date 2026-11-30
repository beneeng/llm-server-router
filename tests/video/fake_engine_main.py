"""Stand-in for an engine CLI. Writes a real, tiny mp4 unless told otherwise."""
import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--behavior", default="ok")
p.add_argument("--repo", action="append", default=[])
args = p.parse_args()
out = Path(args.output)


def progress(step: int, total: int = 4) -> None:
    # tqdm style: carriage returns, no newline
    sys.stderr.write(f"\rprogress {step}/{total}")
    sys.stderr.flush()


def write_video() -> None:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=size=64x48:rate=8:duration=1", "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )


print(f"cwd={Path.cwd()}", flush=True)
for repo in args.repo:
    print(f"using {repo}", flush=True)
b = args.behavior
if b == "fail":
    print("loading model", flush=True)
    print("ValueError: the engine exploded", flush=True)
    sys.exit(3)
if b in ("hang", "stubborn", "silent"):
    if b == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    progress(1)
    (out.parent / "engine.ready").write_text("1")
    while True:
        time.sleep(0.05)
        if b != "silent":
            progress(1)
if b == "no-output":
    sys.exit(0)
if b == "garbage":
    out.write_text("this is not a video")
    sys.exit(0)
if b == "slow":
    progress(1)
    while not (out.parent / "continue").exists():
        time.sleep(0.05)
for step in range(1, 5):
    progress(step)
write_video()
print("\ndone", flush=True)
