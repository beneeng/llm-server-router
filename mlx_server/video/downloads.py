"""Weight downloads: bookkeeping, preflight, and the fetch subprocess.

Weights are fetched on first use. A repo counts as present only after a
complete fetch has been recorded here (the HF cache alone cannot tell a partial
snapshot from a complete one without asking the network).

`python -m mlx_server.video.downloads <state dir> <json>` runs one fetch; the
job runner uses it as a child process so a download can be cancelled.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import HfApi, constants, snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
from huggingface_hub.utils import filter_repo_objects

from .store import write_atomic

# Kept free beyond the downloads: outputs, temporary files, and macOS itself.
RESERVE_BYTES = 10 * 10**9


class HubError(Exception):
    """code: gated | not_found | unavailable"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PreflightError(Exception):
    """code: insufficient_disk | gated | not_found | unavailable"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Download:
    repo: str
    revision: str | None = None
    patterns: tuple[str, ...] = ()  # empty: the whole repo


class Hub:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir)

    def _marker(self, d: Download) -> Path:
        key = json.dumps(asdict(d), sort_keys=True)
        return self.state_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def cached(self, d: Download) -> Path | None:
        """The local snapshot directory, if a complete fetch is still intact."""
        try:
            record = json.loads(self._marker(d).read_text())
            snapshot = Path(record["snapshot"])
            if all((snapshot / name).exists() for name in record["files"]):
                return snapshot
        except (OSError, ValueError, KeyError):
            pass
        return None

    def remote_files(self, d: Download) -> list[tuple[str, int]]:
        """(content id, bytes) of every file of a download; identical files share
        an id and are transferred once. Also verifies that we may download."""
        api = HfApi()
        try:
            api.auth_check(d.repo)
            info = api.model_info(d.repo, revision=d.revision, files_metadata=True)
        except GatedRepoError as exc:
            raise HubError(
                "gated",
                f"{d.repo} is gated. Accept its licence at https://huggingface.co/{d.repo} "
                "and log in with `hf auth login`.",
            ) from exc
        except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
            raise HubError("not_found", f"{d.repo} (revision {d.revision}) was not found.") from exc
        except Exception as exc:
            raise HubError("unavailable", f"Could not query {d.repo}: {exc}") from exc
        files = filter_repo_objects(
            info.siblings, allow_patterns=list(d.patterns) or None, key=lambda s: s.rfilename,
        )
        return [(f.lfs.sha256 if f.lfs else f.blob_id, f.size or 0) for f in files]

    def free_bytes(self) -> int:
        """Free space on the filesystem that holds the HF cache."""
        path = Path(constants.HF_HUB_CACHE)
        while not path.exists():
            path = path.parent
        return shutil.disk_usage(path).free

    def fetch_argv(self, d: Download) -> list[str]:
        return [
            sys.executable, "-m", "mlx_server.video.downloads",
            str(self.state_dir), json.dumps(asdict(d)),
        ]

    def fetch(self, d: Download) -> Path:
        snapshot = Path(snapshot_download(
            d.repo, revision=d.revision, allow_patterns=list(d.patterns) or None,
        ))
        files = sorted(
            str(p.relative_to(snapshot)) for p in snapshot.rglob("*") if p.is_file()
        )
        self.state_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(self._marker(d), json.dumps(
            {**asdict(d), "snapshot": str(snapshot), "files": files}
        ))
        return snapshot


def preflight(hub: Hub, downloads: Sequence[Download]) -> None:
    """Raise PreflightError unless everything missing can be fetched and fits."""
    missing = [d for d in downloads if hub.cached(d) is None]
    wanted: dict[str, int] = {}
    present: set[str] = set()
    for d in downloads if missing else ():
        try:
            files = hub.remote_files(d)
        except HubError as exc:
            if d in missing:
                raise PreflightError(exc.code, str(exc)) from exc
            continue  # already here; only needed to recognise shared files
        if d in missing:
            wanted.update(files)
        else:
            present.update(key for key, _ in files)
    needed = sum(size for key, size in wanted.items() if key not in present)
    free = hub.free_bytes()
    if free < needed + RESERVE_BYTES:
        raise PreflightError(
            "insufficient_disk",
            f"Not enough disk space: {needed / 1e9:.1f} GB to download plus "
            f"{RESERVE_BYTES / 1e9:.0f} GB reserve, but only {free / 1e9:.1f} GB free.",
        )


def parse_argv(argv: Sequence[str]) -> tuple[Path, Download]:
    state_dir, spec = argv
    data = json.loads(spec)
    return Path(state_dir), Download(data["repo"], data["revision"], tuple(data["patterns"]))


def main(argv: Sequence[str]) -> int:
    state_dir, download = parse_argv(argv)
    print(f"[mlx] downloading {download.repo}", flush=True)
    path = Hub(state_dir).fetch(download)
    print(f"[mlx] {download.repo} ready at {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
