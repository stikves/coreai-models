# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""The tmux layout: one session per model, panes for the agent, the stats and the server log.

Outside tmux the app creates the session and attaches (`new-session -A` semantics: an existing
session is reattached). Inside tmux it never nests: it creates the session detached on the same
server and switches the client to it (`prefix L` goes back), or with `--window` it adds a window to
the current session instead.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


def inside_tmux() -> bool:
    return bool(os.environ.get("TMUX"))


def session_name(model_name: str) -> str:
    """tmux target names cannot hold '.' or ':'."""
    return "coreai-" + re.sub(r"[^A-Za-z0-9_-]+", "-", model_name)


def log_pipe(pane: str, log: Path) -> list[str]:
    """`tmux *args` that append everything the pane shows to `log`, from now on."""
    return ["pipe-pane", "-o", "-t", pane, f"cat >> {shlex.quote(str(log))}"]


def has_session(name: str) -> bool:
    return (
        subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True).returncode
        == 0
    )


def run_tmux(args: list[str]) -> str:
    """Run `tmux *args`. tmux exits 0 even when it cannot start its server (a socket it may not
    create, for one), so a pane-creating command that prints no pane id is an error too."""
    done = subprocess.run(["tmux", *args], capture_output=True, text=True)
    out = done.stdout.strip()
    if done.returncode != 0 or ("-P" in args and not out):
        raise RuntimeError(f"tmux {args[0]} failed: {done.stderr.strip() or 'no output'}")
    return out


@dataclass(frozen=True)
class Pane:
    title: str
    command: str


@dataclass(frozen=True)
class Layout:
    """The first pane fills the left (the top with two panes); the others stack on the right."""

    session: str
    window: str
    panes: list[Pane]
    in_current_session: bool = False  # --window inside tmux

    def create(self, tmux: Callable[[list[str]], str]) -> dict[str, str]:
        """Make the window and its panes. Panes are addressed by id, so a user's base-index or
        pane-base-index setting does not matter. `tmux(args)` runs `tmux *args` and returns stdout.
        Returns each pane's id by title."""
        cols, rows = shutil.get_terminal_size((200, 50))
        first, *rest = self.panes
        new_pane = ["-P", "-F", "#{pane_id}"]
        if self.in_current_session:
            main = tmux(["new-window", *new_pane, "-n", self.window, first.command])
        else:
            main = tmux(
                ["new-session", "-d", *new_pane, "-s", self.session, "-n", self.window,
                 "-x", str(cols), "-y", str(rows), first.command]
            )  # fmt: skip
        for option, value in (
            ("remain-on-exit", "on"),
            ("pane-border-status", "top"),
            ("pane-border-format", " #{pane_title} "),
        ):
            tmux(["set-option", "-w", "-t", main, option, value])
        tmux(["select-pane", "-t", main, "-T", first.title])
        if len(rest) == 1:  # two panes, stacked
            splits = [("-v", "35%", main)]
        else:  # three panes: main on the left, two stacked on the right
            splits = [("-h", "45%", main), ("-v", "25%", None)]  # stats get most of the height
        ids = {first.title: main}
        previous = main
        for (direction, size, parent), pane in zip(splits, rest, strict=True):
            pane_id = tmux(
                [
                    "split-window",
                    direction,
                    "-l",
                    size,
                    *new_pane,
                    "-t",
                    parent or previous,
                    pane.command,
                ]
            )
            tmux(["select-pane", "-t", pane_id, "-T", pane.title])
            ids[pane.title] = previous = pane_id
        tmux(["select-pane", "-t", main])
        return ids

    def attach_command(self) -> list[str] | None:
        """How to show it: None when the new window is already current."""
        if self.in_current_session:
            return None
        if inside_tmux():
            return ["tmux", "switch-client", "-t", f"={self.session}"]
        return ["tmux", "attach-session", "-t", f"={self.session}"]
