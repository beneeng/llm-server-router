"""
mlx — personal MLX LLM server CLI

Commands:
  mlx start    [--model NAME] [--config-overlay FILE]...
                                start all models (or one) + router; overlays layer over models.yaml
  mlx stop     [--model NAME]   stop all (or one); stops router first on full stop
  mlx status                    show table of all processes
  mlx logs     [MODEL]          tail the log for a model (default: router)
  mlx models                    list models from config
  mlx install  <env> | --all    create isolated venv(s) for optional backends
  mlx gc       [--dry-run]      prune APC disk-cache shards older than 48h
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .backend_base import PinnedBackend
from .backends import installable_backends
from .config import (
    OverlayError,
    clear_overlays,
    load_config,
    parse_listen_address,
    save_overlays,
)
from .video import service as video_service
from .video.reservations import job_reservations
from .video.retention import sweep as sweep_videos
from .manager import (
    ROUTER_NAME,
    ProcessStatus,
    _is_alive,
    _load_pids,
    env_lock,
    provision_env,
    start_model,
    start_router,
    status_all,
    stop_process,
)

app = typer.Typer(help="Manage local MLX LLM processes", add_completion=False)
console = Console()


# ── helpers ────────────────────────────────────────────────────────────────────

def _status_color(ps: ProcessStatus) -> str:
    return "[green]running[/green]" if ps.alive else "[red]stopped[/red]"


def _wait_for_port(port: int, timeout: float = 30.0) -> bool:
    """Poll until something binds to port, or timeout."""
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _cancel_jobs(model: Optional[str] = None) -> list[str]:
    """Cancel running video jobs (queued ones stay queued for the next start)."""
    stopped = video_service.default_scheduler().stop_all(model=model)
    for job_id in stopped:
        console.print(f"  cancelled video job [cyan]{job_id}[/cyan]")
    return stopped


# ── commands ───────────────────────────────────────────────────────────────────

@app.command()
def start(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Start only this model"),
    router: bool = typer.Option(False, "--router", help="Start only the router"),
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Wait for ports to be ready"),
    listen: Optional[str] = typer.Option(None, "--listen", "-l",
        help="Bind to host[:port], e.g. 0.0.0.0 or 127.0.0.1:6300"),
    force: bool = typer.Option(False, "--force",
        help="Start model servers even though a video job holds memory"),
    config_overlay: list[Path] = typer.Option([], "--config-overlay",
        help="YAML file layered over models.yaml; repeatable, later ones win. A slider, toggle "
             "or model with the same id/name is replaced completely. Remembered until a full "
             "`mlx stop`."),
) -> None:
    """Start model servers and the router."""
    overlays = [p.expanduser().resolve() for p in config_overlay]
    try:
        # No flag: load_config() falls back to the overlays remembered by an earlier start.
        cfg = load_config(overlays=overlays) if overlays else load_config()
    except OverlayError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    if overlays:
        pid = _load_pids().get(ROUTER_NAME)
        if pid and _is_alive(pid):
            console.print(
                "[red]The router is running and reads its config only at startup. "
                "Run `mlx stop` first, then start with --config-overlay.[/red]"
            )
            raise typer.Exit(1)
        save_overlays(overlays)
    if listen:
        host, port = parse_listen_address(listen)
        cfg.host = host
        if port is not None:
            cfg.port = port

    if router:
        pid = start_router(cfg)
        console.print(f"  [cyan]{ROUTER_NAME}[/cyan]  pid={pid}  port={cfg.port}")
        if wait:
            if _wait_for_port(cfg.port):
                console.print(f"  [green]✓[/green] router ready at http://{cfg.host}:{cfg.port}")
            else:
                console.print(f"  [yellow]⚠[/yellow] router port {cfg.port} not responding — check logs")
        return

    targets = [
        m for m in cfg.models
        if (model is None or m.name == model) and (model is not None or not m.lazy)
    ]
    if model and not targets:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)
    if model and targets[0].is_job:
        console.print(
            f"[red]{model} is a video model without a server; submit jobs to POST /v1/videos.[/red]"
        )
        raise typer.Exit(1)
    targets = [m for m in targets if not m.is_job]

    # This path bypasses the router's memory manager, which protects running jobs.
    jobs = job_reservations(video_service.default_store()) if targets else []
    if jobs and not force:
        held = ", ".join(f"{j.job_id} ({j.model}, {j.effective_gb:.0f} GB)" for j in jobs)
        console.print(
            f"[red]A video job holds memory: {held}. Starting a model now can push the Mac "
            "into swap. Wait, cancel the job, or repeat with --force.[/red]"
        )
        raise typer.Exit(1)

    for m in targets:
        pid = start_model(m)
        console.print(f"  [cyan]{m.name}[/cyan]  pid={pid}  port={m.port}")
        if wait:
            if _wait_for_port(m.port):
                console.print(f"  [green]✓[/green] {m.name} ready")
            else:
                console.print(f"  [yellow]⚠[/yellow] {m.name} port {m.port} not responding after 30s — check logs")

    # Only start the router when starting all models (not when --model is given)
    if model is None:
        pid = start_router(cfg)
        console.print(f"  [cyan]{ROUTER_NAME}[/cyan]  pid={pid}  port={cfg.port}")
        if wait:
            if _wait_for_port(cfg.port):
                console.print(f"  [green]✓[/green] router ready at http://{cfg.host}:{cfg.port}")
            else:
                console.print(f"  [yellow]⚠[/yellow] router port {cfg.port} not responding — check logs")


@app.command()
def stop(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Stop only this model"),
    router: bool = typer.Option(False, "--router", help="Stop only the router"),
) -> None:
    """Stop model servers and the router."""
    try:
        cfg = load_config()
    except OverlayError as exc:
        # A remembered overlay vanished or broke: stop everything the base config knows.
        console.print(f"[yellow]{exc}\n  stopping with the base config only[/yellow]")
        cfg = load_config(overlays=[])

    if router:
        if stop_process(ROUTER_NAME):
            console.print(f"  stopped [cyan]{ROUTER_NAME}[/cyan]")
        else:
            console.print(f"  [yellow]{ROUTER_NAME} was not running[/yellow]")
        return

    if model is None:
        # Stop router first so it stops accepting traffic
        if stop_process(ROUTER_NAME):
            console.print(f"  stopped [cyan]{ROUTER_NAME}[/cyan]")
        _cancel_jobs()
        for m in cfg.models:
            if stop_process(m.name):
                console.print(f"  stopped [cyan]{m.name}[/cyan]")
        clear_overlays()
    else:
        target = cfg.model_by_name(model)
        if target is None:
            console.print(f"[red]Unknown model: {model}[/red]")
            raise typer.Exit(1)
        if target.is_job:
            if not _cancel_jobs(model):
                console.print(f"  [yellow]{model} has no running job[/yellow]")
        elif stop_process(model):
            console.print(f"  stopped [cyan]{model}[/cyan]")
        else:
            console.print(f"  [yellow]{model} was not running[/yellow]")


@app.command()
def status() -> None:
    """Show the state of all processes."""
    cfg = load_config()
    statuses = status_all(cfg)

    table = Table(show_header=True, header_style="bold")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("PID", justify="right")
    table.add_column("Port", justify="right")
    table.add_column("Log")

    for ps in statuses:
        table.add_row(
            ps.name,
            _status_color(ps),
            str(ps.pid) if ps.pid else "—",
            str(ps.port) if ps.port else "—",
            str(ps.log) if ps.log else "—",
        )
    console.print(table)


@app.command()
def logs(
    model: Optional[str] = typer.Argument(None, help="Model name (default: router)"),
) -> None:
    """Tail the log file for a model or the router."""
    from .manager import LOG_DIR, _log_path

    name = model or ROUTER_NAME
    log = _log_path(name)
    if not log.exists():
        console.print(f"[yellow]No log yet at {log}[/yellow]")
        raise typer.Exit(1)

    try:
        subprocess.run(["tail", "-f", str(log)])
    except KeyboardInterrupt:
        pass


@app.command(name="memory")
def memory_cmd() -> None:
    """Show per-model memory usage and system memory pressure."""
    import psutil
    from .manager import _is_alive, _load_pids
    from .memory import _proc_rss_bytes

    cfg = load_config()
    pids = _load_pids()
    vm = psutil.virtual_memory()

    table = Table(show_header=True, header_style="bold")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("PID", justify="right")
    table.add_column("Est. GB", justify="right")
    table.add_column("RSS (GB)", justify="right")
    table.add_column("Protected")

    jobs = job_reservations(video_service.default_store())
    total_gb = 0.0
    for m in cfg.models:
        pid = pids.get(m.name)
        alive = bool(pid and _is_alive(pid))
        rss_gb = 0.0
        if alive and pid:
            try:
                rss_gb = _proc_rss_bytes(pid) / 1e9
                total_gb += rss_gb
            except psutil.NoSuchProcess:
                alive = False
        for job in (j for j in jobs if j.model == m.name):
            alive, rss_gb = True, job.footprint_gb * 1024**3 / 1e9
            total_gb += rss_gb
        table.add_row(
            m.name,
            "[green]running[/green]" if alive else "[red]stopped[/red]",
            str(pid) if pid else "—",
            f"{m.memory_gb:.0f}" if m.memory_gb else "?",
            f"{rss_gb:.2f}" if alive else "—",
            "✓" if m.protected else "",
        )

    total_ram_gb = vm.total / 1e9
    free_gb = vm.available / 1e9
    used_gb = (vm.total - vm.available) / 1e9
    wired_gb = getattr(vm, "wired", 0) / 1e9

    cap = cfg.max_total_memory_gb
    cap_str = f" / {cap:.1f} GB cap" if cap else ""
    floor = cfg.min_free_memory_gb

    console.print(table)
    console.print(f"\nModels RSS : [bold]{total_gb:.2f} GB[/bold]{cap_str}")
    console.print(
        f"System RAM : {used_gb:.1f} GB used  |  wired {wired_gb:.1f} GB"
        f"  |  free {free_gb:.1f} GB  |  total {total_ram_gb:.0f} GB  ({vm.percent:.0f}% used)"
    )

    try:
        out = subprocess.check_output(["memory_pressure"], timeout=3, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "pressure" in line.lower() or "free percentage" in line.lower():
                console.print(f"Pressure   : {line.strip()}")
                break
    except Exception:
        pass

    from .memory import _pressure_level

    swap = psutil.swap_memory()
    level = {1: "normal", 2: "[yellow]warning[/yellow]", 4: "[red]critical[/red]"}.get(_pressure_level(), "?")
    console.print(f"Kernel     : memory pressure {level}  |  swap {swap.used / 1e9:.1f} / {swap.total / 1e9:.1f} GB")

    if cap and total_gb > cap:
        console.print(f"[yellow]Over cap by {total_gb - cap:.2f} GB — eviction pending on next request[/yellow]")
    if free_gb < floor:
        console.print(f"[red]Free RAM {free_gb:.1f} GB below floor {floor:.1f} GB — new model starts will be refused[/red]")


@app.command(name="gc")
def gc_cmd(
    dry_run: bool = typer.Option(False, "--dry-run", help="Report what would be deleted without deleting"),
    ttl_hours: float = typer.Option(48.0, "--ttl-hours", help="Age threshold in hours"),
) -> None:
    """Prune APC disk-cache shard files older than --ttl-hours (default 48h),
    and video jobs older than the configured `video_ttl_hours`.

    Runs automatically once an hour while the router is up; this is a manual
    on-demand / dry-run entry point into the same sweep.
    """
    from .apc_gc import sweep_once

    removed, freed_bytes = sweep_once(ttl_seconds=ttl_hours * 3600, dry_run=dry_run)
    verb = "Would remove" if dry_run else "Removed"
    console.print(f"{verb} {removed} shard file(s), {freed_bytes / 1e9:.2f} GB")

    jobs, job_bytes = sweep_videos(
        video_service.default_store(), load_config().video_ttl_hours * 3600, dry_run=dry_run
    )
    console.print(f"{verb} {jobs} video job(s), {job_bytes / 1e9:.2f} GB")


def _installable_envs() -> dict[str, list[str]]:
    """Map each optional backend env → the union of packages backends declare for it.

    Derived from the registry so a new backend is installable with no edits here.
    `main` (the tool venv, installed by `uv tool install`) is excluded.
    """
    envs: dict[str, list[str]] = {}
    for b in installable_backends():
        if b.env == "main":
            continue
        pkgs = envs.setdefault(b.env, [])
        for p in b.packages:
            if p not in pkgs:
                pkgs.append(p)
    return envs


@app.command(name="install")
def install_backend(
    env: Optional[str] = typer.Argument(None, help="Backend env to install, e.g. 'audio' or 'image'"),
    all_: bool = typer.Option(False, "--all", help="Install every optional backend env"),
) -> None:
    """Create isolated venv(s) for optional backends.

    Optional backends (audio, image, ...) have Python dependencies that conflict
    with the main LLM stack (mflux pins an older mlx than mlx-vlm requires). Each
    runs in its own venv under ~/.local/share/mlx/venvs/<env>/ so the conflicts
    never surface. These are also auto-provisioned on first model start — this
    command just pre-warms them.

    \b
    Examples:
      mlx install audio   # installs mlx-audio (Kokoro TTS, Whisper STT, ...)
      mlx install image   # installs mflux (FLUX.1-schnell, FLUX.1-dev, ...)
      mlx install --all   # installs every optional backend env
    """
    envs = _installable_envs()

    if all_:
        targets = list(envs)
    elif env is None:
        console.print(f"[red]Specify a backend env or --all. Available: {list(envs)}[/red]")
        raise typer.Exit(1)
    elif env not in envs:
        console.print(f"[red]Unknown backend env '{env}'. Available: {list(envs)}[/red]")
        raise typer.Exit(1)
    else:
        targets = [env]

    for name in targets:
        console.print(f"Installing backend env [cyan]{name}[/cyan]: {' '.join(envs[name])}")
        pinned = next(
            (b for b in installable_backends() if b.env == name and isinstance(b, PinnedBackend)), None)
        with env_lock(name):
            if pinned is not None:
                pinned.provision()  # also writes the pin stamp
            else:
                provision_env(name, envs[name])
        console.print(f"[green]✓[/green] {name} ready.")


@app.command(name="models")
def list_models() -> None:
    """List models defined in the config."""
    cfg = load_config()

    table = Table(show_header=True, header_style="bold")
    table.add_column("Name")
    table.add_column("Backend")
    table.add_column("Modality")
    table.add_column("Source")
    table.add_column("Port", justify="right")
    table.add_column("Lazy")
    table.add_column("Defaults (temp / top_p / top_k / rep_pen / ctx / max_tok / think_budget)")

    for m in cfg.models:
        d = m.defaults
        if m.modality == "image":
            defaults_str = f"steps={d.steps} / guidance={d.guidance_scale} / {d.width}x{d.height} / seed={d.seed}"
        elif m.modality == "audio":
            defaults_str = f"temp={d.temperature} / top_p={d.top_p} / top_k={d.top_k}"
        else:
            defaults_str = f"{d.temperature} / {d.top_p} / {d.top_k} / {d.repetition_penalty} / {d.repetition_context_size} / {d.max_tokens} / {d.thinking_token_budget}"
        table.add_row(
            m.name,
            m.backend,
            m.modality,
            m.source,
            str(m.port) if m.port else "—",
            "✓" if m.lazy else "",
            defaults_str,
        )
    console.print(table)
