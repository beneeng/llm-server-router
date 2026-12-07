"""Tests for graceful eviction in mlx_server/memory.py.

MemoryManager.ensure_model_ready() evicts LRU models under memory pressure.
These tests verify: (1) an idle model is preferred over a busy one, (2) a
busy model is waited on rather than killed immediately, (3) waiting is bounded
by evict_wait_timeout_seconds and falls back to a force-stop.

No real subprocess/psutil calls are made — manager.py and the RSS/available
memory functions are monkeypatched with in-memory fakes.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_memory.py -v
"""
from __future__ import annotations

import asyncio

import pytest

from mlx_server import memory as memory_mod
from mlx_server.config import ModelConfig, ServerConfig
from mlx_server.memory import MemoryManager


@pytest.fixture(autouse=True)
def _calm_machine(monkeypatch):
    """The kernel's real memory pressure must not leak into these tests."""
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: 1)


def _cfg(*names: str, evict_wait_timeout_seconds: float = 5.0) -> ServerConfig:
    models = [ModelConfig(name=n, source=f"src-{n}", backend="mlx-lm") for n in names]
    return ServerConfig(
        max_total_memory_gb=10.0,
        min_free_memory_gb=0.0,
        evict_wait_timeout_seconds=evict_wait_timeout_seconds,
        models=models,
    )


def _patch_pressure(
    monkeypatch,
    alive: dict[str, int],
    stopped: list[str],
    pressure_names: set[str],
) -> None:
    """Fake out manager.py + RSS lookups. "Over cap" stays true for as long as
    any model in `pressure_names` is still alive; goes away once they're gone."""

    def fake_load_pids() -> dict[str, int]:
        return dict(alive)

    def fake_is_alive(pid: int) -> bool:
        return pid in alive.values()

    def fake_stop_process(name: str) -> bool:
        stopped.append(name)
        alive.pop(name, None)
        return True

    def fake_total_rss(cfg: ServerConfig) -> float:
        return 999.0 if (pressure_names & alive.keys()) else 0.0

    def fake_available() -> float:
        return 0.0 if (pressure_names & alive.keys()) else 999.0

    monkeypatch.setattr(memory_mod, "_load_pids", fake_load_pids)
    monkeypatch.setattr(memory_mod, "_is_alive", fake_is_alive)
    monkeypatch.setattr(memory_mod, "stop_process", fake_stop_process)
    monkeypatch.setattr(memory_mod, "_total_model_rss_gb", fake_total_rss)
    monkeypatch.setattr(memory_mod, "_available_memory_gb", fake_available)


async def _run_enforce(mgr: MemoryManager, requesting: str = "requester") -> None:
    async with mgr._lock:
        await mgr._enforce_memory_cap(requesting, projected_additional_gb=0.0)


def test_prefers_idle_victim_over_busy(monkeypatch):
    """Both an idle and a busy model are evictable candidates: the idle one is
    killed and the busy one is never touched or waited on."""
    alive = {"a": 1001, "b": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"b"})

    cfg = _cfg("a", "b")
    mgr = MemoryManager(cfg)
    mgr._touch("a")
    mgr._touch("b")
    mgr.mark_busy("a")  # busy for the whole test

    asyncio.run(_run_enforce(mgr))

    assert stopped == ["b"]
    assert "a" in alive


def test_waits_for_busy_model_then_evicts(monkeypatch):
    """The sole evictable candidate is busy: eviction waits until it goes idle
    and only stops it afterwards, not before."""
    alive = {"a": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"a"})

    cfg = _cfg("a", evict_wait_timeout_seconds=5.0)
    mgr = MemoryManager(cfg)
    mgr._touch("a")
    mgr.mark_busy("a")

    async def scenario() -> None:
        task = asyncio.create_task(_run_enforce(mgr))
        await asyncio.sleep(0.05)
        assert stopped == [], "should still be waiting, not force-stopped early"
        mgr.mark_idle("a")
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(scenario())

    assert stopped == ["a"]


def test_timeout_falls_back_to_force_stop(monkeypatch):
    """If the busy model never finishes, it's force-stopped once
    evict_wait_timeout_seconds elapses rather than waiting forever."""
    alive = {"a": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"a"})

    cfg = _cfg("a", evict_wait_timeout_seconds=0.05)
    mgr = MemoryManager(cfg)
    mgr._touch("a")
    mgr.mark_busy("a")  # never marked idle

    asyncio.run(asyncio.wait_for(_run_enforce(mgr), timeout=2.0))

    assert stopped == ["a"]


def test_evicts_running_model_the_router_never_saw(monkeypatch):
    """A model started outside the router's request path (`mlx start --model X`,
    or still running from before a router restart) is not in the in-memory LRU.
    It must still be evictable, otherwise a second model can never be loaded and
    the request fails with "Not enough free memory"."""
    alive = {"a": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"a"})

    cfg = _cfg("a", "requester")
    mgr = MemoryManager(cfg)
    # "a" is deliberately never _touch()ed: only the requester went through the router.
    mgr._touch("requester")

    asyncio.run(_run_enforce(mgr))

    assert stopped == ["a"]


def test_untracked_model_is_evicted_before_a_tracked_one(monkeypatch):
    """A model with no recorded router use is older than any that has one."""
    alive = {"seen": 1001, "unseen": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"seen", "unseen"})

    cfg = _cfg("seen", "unseen", "requester")
    mgr = MemoryManager(cfg)
    mgr._touch("seen")
    mgr._touch("requester")

    asyncio.run(_run_enforce(mgr))

    assert stopped[0] == "unseen"


def test_before_stop_hook_runs_before_the_victim_is_stopped(monkeypatch):
    """The metrics poller gets a last look at the backend before it disappears."""
    alive = {"a": 1001}
    order: list[str] = []
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"a"})

    mgr = MemoryManager(_cfg("a", "requester"))
    mgr._touch("a")
    mgr._touch("requester")
    mgr.before_stop = lambda name: order.append(f"hook:{name}:stopped={bool(stopped)}")

    asyncio.run(_run_enforce(mgr))

    assert order == ["hook:a:stopped=False"]
    assert stopped == ["a"]


def test_failing_before_stop_hook_does_not_block_eviction(monkeypatch):
    alive = {"a": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"a"})

    mgr = MemoryManager(_cfg("a", "requester"))
    mgr._touch("a")
    mgr._touch("requester")

    def boom(name: str) -> None:
        raise RuntimeError("backend already gone")

    mgr.before_stop = boom
    asyncio.run(_run_enforce(mgr))

    assert stopped == ["a"]


# ── may_evict: false ─────────────────────────────────────────────────────────
# For small side models (e.g. a permission judge): their requests must never push
# another model out of RAM. If there is no room, the request fails instead.


def _side_model_setup(
    monkeypatch,
    alive: dict[str, int],
    *,
    available_gb: float = 100.0,
    total_gb: float = 0.0,
    may_evict: bool = False,
) -> tuple[MemoryManager, list[str], list[str]]:
    """A 10 GB cap / 12 GB floor router with a big model "big" and a 5 GB model
    "side". Memory readings are fixed; starts and stops are recorded."""
    started: list[str] = []
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    monkeypatch.setattr(memory_mod, "_available_memory_gb", lambda: available_gb)
    monkeypatch.setattr(memory_mod, "_total_model_rss_gb", lambda cfg: total_gb)

    def fake_start(model: ModelConfig) -> int:
        started.append(model.name)
        alive[model.name] = 2000 + len(started)
        return alive[model.name]

    async def port_ready(port: int, timeout: float = 120.0) -> bool:
        return True

    monkeypatch.setattr(memory_mod, "start_model", fake_start)
    cfg = ServerConfig(
        max_total_memory_gb=10.0,
        min_free_memory_gb=12.0,
        models=[
            ModelConfig(name="big", source="src-big", backend="mlx-lm", memory_gb=8),
            ModelConfig(name="side", source="src-side", backend="mlx-lm", memory_gb=5, may_evict=may_evict),
        ],
    )
    mgr = MemoryManager(cfg)
    monkeypatch.setattr(mgr, "_async_wait_for_port", port_ready)
    return mgr, started, stopped


def test_may_evict_defaults_to_true():
    assert ModelConfig(name="m", source="s", backend="mlx-lm").may_evict is True


def test_side_model_is_refused_instead_of_evicting_under_the_floor(monkeypatch):
    alive = {"big": 1001}
    mgr, started, stopped = _side_model_setup(monkeypatch, alive, available_gb=16.0)

    with pytest.raises(RuntimeError, match="may_evict"):
        asyncio.run(mgr.ensure_model_ready("side"))

    assert (started, stopped) == ([], [])


def test_side_model_is_refused_instead_of_evicting_over_the_cap(monkeypatch):
    """Plenty of free RAM, but loading would exceed max_total_memory_gb."""
    alive = {"big": 1001}
    mgr, started, stopped = _side_model_setup(monkeypatch, alive, total_gb=8.0)

    with pytest.raises(RuntimeError, match="may_evict"):
        asyncio.run(mgr.ensure_model_ready("side"))

    assert (started, stopped) == ([], [])


def test_running_side_model_serves_under_pressure_without_evicting(monkeypatch):
    alive = {"big": 1001, "side": 1002}
    mgr, started, stopped = _side_model_setup(monkeypatch, alive, available_gb=1.0, total_gb=99.0)

    asyncio.run(mgr.ensure_model_ready("side"))

    assert (started, stopped) == ([], [])


def test_side_model_starts_when_it_fits(monkeypatch):
    alive = {"big": 1001}
    mgr, started, stopped = _side_model_setup(monkeypatch, alive, available_gb=17.0, total_gb=5.0)

    asyncio.run(mgr.ensure_model_ready("side"))

    assert (started, stopped) == (["side"], [])


def test_other_models_can_still_evict_a_side_model(monkeypatch):
    alive = {"side": 1002}
    mgr, _, stopped = _side_model_setup(monkeypatch, alive)
    # Over the cap for as long as "side" is alive.
    monkeypatch.setattr(memory_mod, "_total_model_rss_gb", lambda cfg: 5.0 if "side" in alive else 0.0)

    asyncio.run(mgr.ensure_model_ready("big"))

    assert stopped == ["side"]


def test_model_with_may_evict_still_evicts_on_request(monkeypatch):
    alive = {"big": 1001, "side": 1002}
    mgr, _, stopped = _side_model_setup(monkeypatch, alive, available_gb=1.0, may_evict=True)

    asyncio.run(mgr.ensure_model_ready("side"))

    assert stopped == ["big"]


# ── use times across restarts, memory pressure ────────────────────────────────

def test_use_times_survive_a_restart_and_decide_who_is_stopped(monkeypatch, tmp_path):
    """After a router restart the least recently USED model goes first, not the one
    listed first in the config."""
    state = tmp_path / "last_used.json"
    alive = {"first_in_config": 1001, "used_long_ago": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"first_in_config", "used_long_ago"})
    cfg = _cfg("first_in_config", "used_long_ago", "requester")

    before = MemoryManager(cfg, state_file=state)
    before._touch("used_long_ago")
    before._lru["used_long_ago"] -= 3600  # an hour earlier
    before._save_last_use(force=True)
    before._touch("first_in_config")
    before._save_last_use(force=True)

    after = MemoryManager(cfg, state_file=state)  # the restarted router
    after._touch("requester")
    asyncio.run(_run_enforce(after))

    assert stopped[0] == "used_long_ago"


def test_models_without_a_record_go_by_process_age_not_config_order(monkeypatch):
    alive = {"started_later": 1001, "started_first": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names={"started_later", "started_first"})
    started = {1001: 200.0, 1002: 100.0}
    monkeypatch.setattr(memory_mod, "_process_started", lambda pid: started.get(pid, 0.0))
    mgr = MemoryManager(_cfg("started_later", "started_first", "requester"))
    mgr._touch("requester")

    asyncio.run(_run_enforce(mgr))

    assert stopped[0] == "started_first"


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", '{"a": "yesterday"}', '{"gone": 5}'])
def test_unusable_state_file_is_ignored(tmp_path, content):
    state = tmp_path / "last_used.json"
    state.write_text(content)
    mgr = MemoryManager(_cfg("a"), state_file=state)
    assert list(mgr._lru) == []


def test_touch_writes_the_state_file(tmp_path):
    state = tmp_path / "sub" / "last_used.json"
    mgr = MemoryManager(_cfg("a", "b"), state_file=state)
    mgr._touch("a")
    assert set(__import__("json").loads(state.read_text())) == {"a"}


def test_memory_pressure_stops_one_idle_model_even_within_the_budget(monkeypatch):
    alive = {"a": 1001, "b": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())  # budget is fine
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: 2)  # and stays "warning"
    mgr = MemoryManager(_cfg("a", "b", "requester"))
    mgr._touch("a")
    mgr._touch("b")
    mgr._touch("requester")

    asyncio.run(_run_enforce(mgr))

    # one model per request: the level lags behind a stop, looping would take both
    assert stopped == ["a"]


def test_memory_pressure_does_not_hold_a_request_for_a_busy_model(monkeypatch):
    alive = {"busy": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: 2)
    mgr = MemoryManager(_cfg("busy", "requester"))
    mgr._touch("busy")
    mgr._touch("requester")
    mgr.mark_busy("busy")

    asyncio.run(asyncio.wait_for(_run_enforce(mgr), timeout=1.0))  # would wait 5 s otherwise

    assert stopped == []


def test_relieve_pressure_stops_the_idle_lru_model(monkeypatch):
    alive = {"a": 1001, "b": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: 2)
    mgr = MemoryManager(_cfg("a", "b"))
    mgr._touch("a")
    mgr._touch("b")

    assert asyncio.run(mgr.relieve_pressure_once()) == "a"
    assert stopped == ["a"]


def test_relieve_pressure_leaves_a_busy_model_alone(monkeypatch):
    alive = {"a": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: 4)
    mgr = MemoryManager(_cfg("a"))
    mgr._touch("a")
    mgr.mark_busy("a")

    assert asyncio.run(mgr.relieve_pressure_once()) is None
    assert stopped == []


def test_relieve_pressure_does_nothing_on_a_calm_machine(monkeypatch):
    alive = {"a": 1001}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    mgr = MemoryManager(_cfg("a"))
    mgr._touch("a")

    assert asyncio.run(mgr.relieve_pressure_once()) is None
    assert stopped == []


def test_relieve_pressure_waits_while_a_model_is_still_starting(monkeypatch):
    import time

    alive = {"a": 1001, "fresh": 1002}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: 2)
    mgr = MemoryManager(_cfg("a", "fresh"))
    mgr._touch("a")
    mgr._started_at["fresh"] = time.monotonic()  # the load itself causes the pressure

    assert asyncio.run(mgr.relieve_pressure_once()) is None
    assert stopped == []


def test_the_watch_acts_only_on_sustained_pressure_and_then_cools_down(monkeypatch):
    alive = {"a": 1001, "b": 1002, "c": 1003}
    stopped: list[str] = []
    _patch_pressure(monkeypatch, alive, stopped, pressure_names=set())
    levels = iter([2, 1, 2, 2, 2, 2, 2, 2])  # one warning, calm, then sustained
    monkeypatch.setattr(memory_mod, "_pressure_level", lambda: next(levels, 2))
    monkeypatch.setattr(memory_mod, "_WATCH_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(memory_mod, "_WATCH_COOLDOWN_SECONDS", 30.0)
    mgr = MemoryManager(_cfg("a", "b", "c"))
    for name in alive:
        mgr._touch(name)

    async def run():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(mgr.watch_pressure(), timeout=0.5)

    asyncio.run(run())

    # the lone first warning did nothing; the sustained one stopped exactly one model
    # and the cooldown kept the rest of them running
    assert stopped == ["a"]

