# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""The stats pane: model, server and system panels, refreshed every second.

Keys: q ends the session (stops llm-server, shows the outro); d detaches from tmux.
"""

from __future__ import annotations

import select
import subprocess
import sys
import termios
import tty
from contextlib import contextmanager
from pathlib import Path

import psutil
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import metrics
from .model import ModelInfo
from .paths import PI_ACP_CLI, PI_CLI
from .server import get_json
from .session import finish
from .util import read_json

GIB = 2**30


def gib(n: float) -> str:
    return f"{n / GIB:.1f} GiB"


def kv(rows: list[tuple[str, str]], title: str, style: str = "cyan") -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    for key, value in rows:
        table.add_row(key, value)
    return Panel(table, title=title, title_align="left", border_style=style)


def yes(flag: bool) -> str:
    return "yes" if flag else "no"


def bar(percent: float, width: int = 20) -> str:
    filled = max(0, min(width, round(percent / 100 * width)))
    return "█" * filled + "░" * (width - filled) + f" {percent:5.1f}%"


def model_panel(run: dict) -> Panel:
    info = ModelInfo(**run["info"])
    pre = run.get("preflight", {})
    arch = (
        f"{info.layers} layers ({info.attention_layers} attention), KV heads {info.kv_heads}, "
        f"head {info.head_dim}"
        if info.layers
        else "unknown (no Hugging Face config in the cache)"
    )
    rows = [
        ("Model", f"{info.name}  [dim]{info.hf_id}[/]"),
        ("Size", f"{info.params or '?'}, {info.compression}, {gib(info.disk_bytes)} on disk"),
        ("Arch", arch),
        ("Context", f"{info.context:,} tokens x batch {info.batch}"),
        ("KV cache", f"≈ {gib(info.kv_cache_bytes())} at full context" if info.layers else "?"),
        ("Fits", f"≈ {gib(pre.get('estimate', 0))} of ≈ {gib(pre.get('limit', 0))} (GPU limit)"),
        ("Bundle", f"metadata {info.metadata_version}, prefill graph {yes(info.prefill_graph)}, "
         f"drafter {yes(info.drafter)}"),
        ("Serving", run.get("server", "")),
    ]  # fmt: skip
    rows += [("Warning", f"[yellow]{w}[/]") for w in pre.get("warnings", [])]
    return kv(rows, "Model")


def server_panel(port: int) -> Panel:
    ready = get_json(port, "/ready")
    stats = get_json(port, "/v1/stats")
    if ready is None and stats is None:
        return kv(
            [("Status", "[yellow]loading or stopped[/] (see the server pane)")],
            "llm-server",
            "yellow",
        )
    rows = []
    if ready:
        cache = ready.get("cache", {})
        if (ready.get("device_memory") or {}).get("refusing"):
            status = "[red]refusing requests: memory is short[/]"
        else:
            status = "[green]busy[/]" if ready.get("busy") else "[green]ready[/]"
        rows.append(("Status", status))
        if batching := ready.get("batching"):
            rows.append(
                (
                    "Batch",
                    f"{batching.get('active', 0)} active of "
                    f"{batching.get('concurrent_requests', 1)}, {batching.get('queued', 0)} queued",
                )
            )
        if mem := ready.get("device_memory"):
            mb = 2**20
            rows.append(
                (
                    "GPU memory",
                    f"Metal {gib(mem.get('metal_allocated_mb', 0) * mb)} of "
                    f"{gib(mem.get('recommended_mb', 0) * mb)} recommended, footprint "
                    f"{gib(mem.get('footprint_mb', 0) * mb)}",
                )
            )
        if est := ready.get("estimated_memory"):
            kv_mb = est.get("batch_kv_cache_mb") or est.get("kv_cache_mb", 0)
            rows.append(("KV cache", f"{gib(kv_mb * 2**20)} (server estimate)"))
        if cache:
            used, total = cache.get("used_tokens", 0), cache.get("max_tokens", 0)
            rows.append(
                ("Prefix cache", f"{used:,} / {total:,} tokens ({cache.get('utilization', 0):.0%})")
            )
    if stats:
        s = stats.get
        lookups = s("prefix_hits", 0) + s("prefix_misses", 0)
        tools = "".join(f"  {t['name']}×{t['count']}" for t in (s("top_tools") or [])[:4])
        rows += [
            ("Requests", f"{s('total_requests', 0):,}"),
            (
                "Tokens",
                f"{s('total_prompt_tokens', 0):,} prompt, {s('total_gen_tokens', 0):,} generated",
            ),
            ("Prefill", f"{s('avg_prefill_tok_per_sec', 0):,.0f} tok/s (avg)"),
            ("Decode", f"{s('avg_decode_tok_per_sec', 0):,.1f} tok/s (avg)"),
            ("Prefix hits", f"{s('prefix_hit_rate', 0):.0%} ({s('prefix_hits', 0)} / {lookups})"),
            ("Tool calls", f"{s('total_tool_calls', 0):,}{tools}"),
        ]
    return kv(rows, f"llm-server :{port}", "green")


class SystemSampler:
    def __init__(self, port: int, power: metrics.PowerSampler | None) -> None:
        self.server = metrics.ProcessGroup(metrics.server_matcher(port))
        self.agent = metrics.ProcessGroup(metrics.script_matcher(PI_CLI, PI_ACP_CLI))
        self.power = power
        psutil.cpu_percent(None)

    def panel(self) -> Panel:
        server, agent = self.server.sample(), self.agent.sample()
        vm = psutil.virtual_memory()
        gpu = metrics.gpu_stats()
        not_running = "[dim]not running[/]"
        used = gib(vm.total - vm.available)
        rows = [
            (
                "llm-server",
                f"{gib(server.footprint)}, CPU {server.cpu:.0f}%" if server.count else not_running,
            ),
            (
                "pi / pi-acp",
                f"{gib(agent.footprint)}, CPU {agent.cpu:.0f}%" if agent.count else not_running,
            ),
            ("Memory", f"{used} / {gib(vm.total)} used, pressure {metrics.memory_pressure()}"),
            ("CPU", bar(psutil.cpu_percent(None))),
            ("GPU", f"{bar(gpu.device)}  {gib(gpu.in_use)} in use" if gpu else "[dim]n/a[/]"),
        ]
        if self.power is None:
            rows.append(("Neural Engine", "[dim]N/A (run with --sudo-metrics)[/]"))
        elif p := self.power.latest:
            rows.append(("Neural Engine", f"{p.neural_engine_mw / 1e3:.2f} W"))
            rows.append(("Power", f"GPU {p.gpu_mw / 1e3:.1f} W, CPU {p.cpu_mw / 1e3:.1f} W"))
        else:
            rows.append(
                ("Neural Engine", f"[dim]{self.power.error or 'waiting for powermetrics...'}[/]")
            )
        return kv(rows, "System", "magenta")


def xcode_panel(run: dict) -> Panel:
    text = Text.from_markup(
        "Once per machine: [bold]Xcode > Settings > Intelligence[/], add a custom agent with\n"
        f"  Executable: [bold]{run['acp_bin']}[/]\n"
        "Xcode starts pi through that adapter on demand; pi reaches the model while this runs."
    )
    return Panel(text, title="Xcode", title_align="left", border_style="blue")


@contextmanager
def raw_keys():
    if not sys.stdin.isatty():
        yield
        return
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    try:
        yield
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


def read_key(timeout: float) -> str | None:
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if ready else None


def start_power_sampler() -> metrics.PowerSampler | None:
    """Ask for the sudo password here: sudo caches it per terminal, and this pane is one."""
    print("--sudo-metrics: powermetrics needs sudo.", flush=True)
    if subprocess.run(["sudo", "-v"]).returncode != 0:
        return None
    sampler = metrics.PowerSampler()
    sampler.start()
    return sampler


def run_dashboard(run_file: Path) -> None:
    run = read_json(run_file)
    power = start_power_sampler() if run.get("sudo_metrics") else None
    system = SystemSampler(run["port"], power)
    footer = Text("q end the session (stops llm-server)   d detach", style="dim")

    def render() -> Group:
        parts = [model_panel(run), server_panel(run["port"]), system.panel()]
        if run.get("mode") == "xcode":
            parts.append(xcode_panel(run))
        return Group(*parts, footer)

    # The alternate screen redraws in place, so a pane shorter than the panels does not scroll.
    with raw_keys(), Live(render(), screen=True, auto_refresh=False) as live:
        while True:
            key = read_key(1.0)
            if key == "q":
                live.stop()
                finish(run_file, "stopped from the stats pane")
                return
            if key == "d":
                subprocess.run(["tmux", "detach-client"])
            live.update(render(), refresh=True)
