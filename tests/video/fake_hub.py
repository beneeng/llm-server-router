"""In-memory stand-in for the Hugging Face hub, driven by files in a directory
so that a runner subprocess sees the same state as the test."""
from __future__ import annotations

import sys
from pathlib import Path

from mlx_server.video.downloads import Download, Hub, HubError

_FETCH = '''
import pathlib, sys, time
root, name, behavior = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
print("downloading " + name, flush=True)
if behavior == "fail":
    print("403 you shall not pass", flush=True)
    sys.exit(1)
if behavior == "hang":
    (root / "download.ready").write_text("1")
    time.sleep(600)
(root / "cached" / name).mkdir(parents=True, exist_ok=True)
'''


class FakeHub(Hub):
    def __init__(
        self, root: Path, size: int = 1000, free: int = 10**15,
        gated: tuple[str, ...] = (), offline: bool = False,
    ) -> None:
        self.root = Path(root)
        self.size = size
        self.free = free
        self.gated = gated
        self.offline = offline

    def _name(self, d: Download) -> str:
        suffix = "".join(c for c in "".join(d.patterns) if c.isalnum())
        return d.repo.replace("/", "--") + (f"--{suffix}" if suffix else "")

    def cached(self, d: Download) -> Path | None:
        path = self.root / "cached" / self._name(d)
        return path if path.exists() else None

    # Per pattern set, for tests about files that several downloads share.
    files: dict[tuple[str, ...], list[tuple[str, int]]] = {}

    def remote_files(self, d: Download) -> list[tuple[str, int]]:
        if self.offline:
            raise HubError("unavailable", "no network")
        if d.repo in self.gated:
            raise HubError("gated", f"{d.repo} is gated")
        return self.files.get(d.patterns, [(f"{d.repo}:{d.patterns}", self.size)])

    def free_bytes(self) -> int:
        return self.free

    def fetch_argv(self, d: Download) -> list[str]:
        behavior = self.root / "fetch-behavior"
        return [
            sys.executable, "-c", _FETCH, str(self.root), self._name(d),
            behavior.read_text() if behavior.exists() else "ok",
            "mlx_server.video.downloads",  # as in the real command line
        ]
