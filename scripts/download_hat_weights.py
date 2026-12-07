#!/usr/bin/env python3
"""Download the official HAT-L x2/x4 weights and verify them (see mlx_server/_hat_weights.py).

    scripts/download_hat_weights.py [DIRECTORY]   # default ~/.local/share/mlx/upscalers/hat-l
"""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

from _hat_weights import WEIGHTS, sha256_of  # noqa: E402

URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "~/.local/share/mlx/upscalers/hat-l").expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for weights in WEIGHTS.values():
        path = directory / weights.filename
        if path.is_file() and sha256_of(path) == weights.sha256:
            print(f"{weights.filename}: already there")
            continue
        part = path.with_suffix(".part")
        print(f"{weights.filename}: downloading")
        with urllib.request.urlopen(URL.format(weights.drive_id)) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f)
        actual = sha256_of(part)
        if actual != weights.sha256:
            sys.exit(f"{weights.filename}: SHA256 is {actual}, expected {weights.sha256}. Kept as {part}.")
        part.rename(path)
        print(f"{weights.filename}: ok")


if __name__ == "__main__":
    main()
