# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""How a session ends: when pi exits, or `q` in the stats pane.

The finishing pane snapshots llm-server's numbers, closes every other pane (stopping llm-server)
and writes an outro. A session started from outside tmux is then destroyed, and the launcher
prints the outro in the original terminal. Inside tmux, the finishing pane stays as the only pane
and shows the outro until Enter, then closes (switching the client back to its previous session).
"""

from __future__ import annotations

import contextlib
import io
import os
import shlex
import subprocess
import time
from collections import deque
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .server import get_json, is_up
from .util import read_json, write_json


def outro_path(run_file: Path) -> Path:
    return run_file.with_suffix(".outro")


def duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {secs:02d}s"


def tail(path: Path, lines: int = 5) -> list[str]:
    if not path.is_file():
        return []
    with path.open(errors="replace") as f:
        return [line.rstrip() for line in deque(f, maxlen=lines)]


def render_outro(run: dict, stats: dict | None, server_stopped: bool, reason: str) -> str:
    """The outro as text with terminal colors, so it prints the same in a pane or a shell."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("Ended", reason)
    table.add_row("Duration", duration(time.time() - run.get("started", time.time())))
    table.add_row("llm-server", "stopped" if server_stopped else "[red]still running[/]")
    if stats:
        s = stats.get
        lookups = s("prefix_hits", 0) + s("prefix_misses", 0)
        table.add_row(
            "Requests", f"{s('total_requests', 0):,}, {s('total_tool_calls', 0):,} tool calls"
        )
        table.add_row(
            "Tokens",
            f"{s('total_prompt_tokens', 0):,} prompt, {s('total_gen_tokens', 0):,} generated",
        )
        table.add_row(
            "Speed",
            f"prefill {s('avg_prefill_tok_per_sec', 0):,.0f} tok/s, "
            f"decode {s('avg_decode_tok_per_sec', 0):,.1f} tok/s (averages)",
        )
        table.add_row("Prefix hits", f"{s('prefix_hit_rate', 0):.0%} of {lookups}")
    else:
        table.add_row("Stats", "[dim]llm-server was not answering[/]")
    log_lines = tail(Path(run["log"])) if run.get("log") else []
    parts = [table]
    if log_lines:
        parts += [
            Text(f"\nLast lines of {run['log']}:", style="bold"),
            Text("\n".join(log_lines), style="dim"),
        ]
    if run.get("mode") == "pi" and run.get("command"):
        pi_args = [a for a in run.get("pi_args", []) if a not in ("--continue", "-c")]
        resume = shlex.join([*pi_args, "--continue"])
        parts.append(Text(f"\nResume: {run['command']} -- {resume}", style="bold"))
    console = Console(record=True, force_terminal=True, width=100, file=io.StringIO())
    console.print(Panel(Group(*parts), title=f"{run.get('name', '')} session", title_align="left"))
    return console.export_text(styles=True)


def tmux(*args: str) -> None:
    subprocess.run(["tmux", *args], capture_output=True)


def finish(run_file: Path, reason: str) -> None:
    run = read_json(run_file)
    port = run["port"]
    stats = get_json(port, "/v1/stats")  # before the server goes away

    me = os.environ.get("TMUX_PANE", "")
    if me:
        tmux("kill-pane", "-a", "-t", me)  # the other panes; llm-server gets SIGHUP
    deadline = time.monotonic() + 15
    while is_up(port) and time.monotonic() < deadline:
        time.sleep(0.5)

    report = render_outro(run, stats, not is_up(port), reason)
    outro_path(run_file).write_text(report)
    write_json(run_file, run | {"ended": time.time()})

    session = run.get("session", "")
    if run.get("attach") == "outside":
        tmux("kill-session", "-t", f"={session}")  # the launcher prints the outro
        return
    print(report, flush=True)
    with contextlib.suppress(EOFError):
        input("Press Enter to close.")
    if run.get("attach") == "window":
        tmux("kill-window", "-t", me)
    else:
        tmux("switch-client", "-l")  # back to the session you came from
        tmux("kill-session", "-t", f"={session}")
