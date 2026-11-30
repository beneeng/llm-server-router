"""Download bookkeeping and the disk/access preflight."""
from __future__ import annotations

import pytest

from fake_hub import FakeHub
from mlx_server.video import downloads
from mlx_server.video.downloads import Download, Hub, PreflightError, preflight

GB = 10**9


def test_nothing_to_download_needs_only_the_reserve(tmp_path):
    preflight(FakeHub(tmp_path, free=downloads.RESERVE_BYTES), [])
    with pytest.raises(PreflightError) as exc:
        preflight(FakeHub(tmp_path, free=downloads.RESERVE_BYTES - 1), [])
    assert exc.value.code == "insufficient_disk"


def test_missing_repos_add_up(tmp_path):
    hub = FakeHub(tmp_path, size=40 * GB, free=downloads.RESERVE_BYTES + 79 * GB)
    preflight(hub, [Download("a/one")])
    with pytest.raises(PreflightError, match="80.0 GB"):
        preflight(hub, [Download("a/one"), Download("a/two")])


def test_cached_repos_cost_nothing_and_need_no_network(tmp_path):
    (tmp_path / "cached" / "a--one").mkdir(parents=True)
    hub = FakeHub(tmp_path, size=40 * GB, free=downloads.RESERVE_BYTES, offline=True)
    preflight(hub, [Download("a/one")])


@pytest.mark.parametrize("kwargs, code", [
    ({"gated": ("a/one",)}, "gated"),
    ({"offline": True}, "unavailable"),
])
def test_unreachable_repos_are_reported_at_once(tmp_path, kwargs, code):
    with pytest.raises(PreflightError) as exc:
        preflight(FakeHub(tmp_path, **kwargs), [Download("a/one")])
    assert exc.value.code == code


# ── the real hub, with the network calls replaced ──────────────────────────

def _fake_snapshot(monkeypatch, tmp_path, files=("a.bin", "sub/b.bin")):
    calls: list[dict] = []
    snapshot = tmp_path / "snapshot"

    def snapshot_download(repo, **kw):
        calls.append({"repo": repo, **kw})
        for name in files:
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        return str(snapshot)

    monkeypatch.setattr(downloads, "snapshot_download", snapshot_download)
    return calls, snapshot


def test_a_repo_counts_as_cached_only_after_a_complete_fetch(monkeypatch, tmp_path):
    calls, snapshot = _fake_snapshot(monkeypatch, tmp_path)
    hub = Hub(tmp_path / "state")
    d = Download("org/w", revision="abc", patterns=("*.bin",))
    assert hub.cached(d) is None

    assert hub.fetch(d) == snapshot

    assert hub.cached(d) == snapshot
    assert calls == [{"repo": "org/w", "revision": "abc", "allow_patterns": ["*.bin"]}]


def test_revision_and_patterns_are_part_of_the_identity(monkeypatch, tmp_path):
    _fake_snapshot(monkeypatch, tmp_path)
    hub = Hub(tmp_path / "state")
    hub.fetch(Download("org/w", revision="abc"))
    assert hub.cached(Download("org/w", revision="def")) is None
    assert hub.cached(Download("org/w", revision="abc", patterns=("x",))) is None


def test_deleted_files_make_a_repo_uncached_again(monkeypatch, tmp_path):
    _, snapshot = _fake_snapshot(monkeypatch, tmp_path)
    hub = Hub(tmp_path / "state")
    d = Download("org/w")
    hub.fetch(d)
    (snapshot / "sub" / "b.bin").unlink()
    assert hub.cached(d) is None


def test_remote_size_counts_only_matching_files(monkeypatch, tmp_path):
    class Sibling:
        def __init__(self, name, size):
            self.rfilename, self.size = name, size

    class Api:
        def auth_check(self, repo):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            assert files_metadata
            return type("Info", (), {"siblings": [
                Sibling("model.safetensors", 100), Sibling("README.md", 5),
                Sibling("FL2VA/dit.bin", 7),
            ]})()

    monkeypatch.setattr(downloads, "HfApi", Api)
    hub = Hub(tmp_path)
    assert hub.remote_size(Download("o/r")) == 112
    assert hub.remote_size(Download("o/r", patterns=("*.safetensors", "FL2VA/*"))) == 107


def test_fetch_argv_round_trips_through_the_module(tmp_path):
    hub = Hub(tmp_path / "state")
    argv = hub.fetch_argv(Download("o/r", revision="abc", patterns=("a", "b")))
    assert argv[1:3] == ["-m", "mlx_server.video.downloads"]
    assert downloads.parse_argv(argv[3:]) == (
        tmp_path / "state", Download("o/r", revision="abc", patterns=("a", "b")),
    )
