# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""llm-server: its command line, and the endpoints the app reads."""

from __future__ import annotations

import json
import shlex
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ServerConfig:
    """The llm-server options the app controls; `describe()` is the stats pane's Serving line."""

    port: int = 8080
    concurrent: str = "1"  # --concurrent-requests: a number or "auto" (the bundle's max batch)
    prefill_graph: str = "auto"  # auto | on | off
    variant: str = "auto"  # auto | coreai-pipelined | coreai-sequential | static-shape
    chunk_size: int | None = None
    no_thinking: bool = False
    # Reply cap for requests without max_tokens (llm-server's own default is 512); pi sends its own.
    max_tokens: int | None = None
    # More llm-server options from --server-args, as given (the launcher's own flags are refused).
    extra: tuple[str, ...] = ()

    def args(self, binary: Path, bundle: Path, model_name: str) -> list[str]:
        cmd = [
            str(binary),
            "--model", str(bundle),
            "--port", str(self.port),
            "--server-model-name", model_name,
            "--concurrent-requests", self.concurrent,
            "--prefill-graph", self.prefill_graph,
            "--variant", self.variant,
        ]  # fmt: skip
        if self.chunk_size:
            cmd += ["--chunk-size", str(self.chunk_size)]
        if self.max_tokens:
            cmd += ["--max-tokens", str(self.max_tokens)]
        if self.no_thinking:
            cmd.append("--no-thinking")
        cmd += list(self.extra)
        return cmd

    def shell(
        self,
        binary: Path,
        bundle: Path,
        model_name: str,
        exited: Path | None = None,
        ready: Path | None = None,
    ) -> str:
        """The pane command. llm-server runs on the pane's own terminal, so its output is
        line-buffered; the app copies the pane to the log with tmux pipe-pane. It touches
        `exited` when the server process ends, for any reason. With `ready`, it waits (up to 5 s)
        for that file before it starts llm-server: the app creates it once the pipe is attached,
        so the first lines are logged too. The command runs under /bin/sh, whatever the user's
        login shell is."""
        server = shlex.join(self.args(binary, bundle, model_name))
        steps = []
        if exited is not None:
            marker = shlex.quote(str(exited))
            # Ctrl-C reaches the shell too (same process group): the trap writes the marker and
            # exits, which also ends the wait for `ready`.
            steps.append(f"trap {shlex.quote(f'touch {marker}; exit')} INT")
        if ready is not None:
            flag = shlex.quote(str(ready))
            steps.append(
                f"i=0; while [ ! -e {flag} ] && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done"
            )
        steps.append(server)
        if exited is not None:
            steps.append(f"touch {marker}")
        return shlex.join(["/bin/sh", "-c", "; ".join(steps)])

    def describe(self) -> str:
        lane = (
            f"batched lane, {self.concurrent} concurrent"
            if self.concurrent != "1"
            else "single request"
        )
        reasoning = "off (enable_thinking false)" if self.no_thinking else "template default"
        parts = [
            lane,
            f"prefill graph {self.prefill_graph}",
            f"engine {self.variant}",
            f"reasoning {reasoning}",
        ]
        if self.chunk_size:
            parts.append(f"chunk {self.chunk_size}")
        if self.max_tokens:
            parts.append(f"replies up to {self.max_tokens:,} tokens")
        if self.extra:
            parts.append("also " + shlex.join(self.extra))
        return ", ".join(parts)


# llm-server flags the launcher sets itself, and the launcher option to use instead (None: fixed).
LAUNCHER_FLAGS = {
    "--model": "--bundle", "--port": "--port", "--server-model-name": None,
    "--concurrent-requests": "--batch", "--max-tokens": "--max-reply",
    "--prefill-graph": "--prefill-graph", "--variant": "--variant",
    "--chunk-size": "--chunk-size", "--no-thinking": "--thinking off",
    "--replay": None, "--replay-output": None, "--replay-concurrent": None,
}  # fmt: skip


def server_extra_args(values: list[str], no_thinking: bool) -> list[str]:
    """--server-args strings split into arguments; raises ValueError for a flag the launcher
    sets, or a reasoning default that contradicts the session's reasoning setting: "none" needs
    reasoning off (llm-server would turn it off without the stats pane knowing), any other value
    needs it on."""
    extra = [token for value in values for token in shlex.split(value)]
    for i, token in enumerate(extra):
        flag, _, inline = token.partition("=")
        if flag in LAUNCHER_FLAGS:
            own = LAUNCHER_FLAGS[flag]
            raise ValueError(
                f"--server-args {flag}: " + (f"use {own}" if own else "the launcher sets it")
            )
        if flag == "--default-reasoning-effort":
            effort = inline or (extra[i + 1] if i + 1 < len(extra) else "")
            if effort.strip().lower() == "none":
                if not no_thinking:
                    raise ValueError(
                        "--server-args --default-reasoning-effort none: reasoning is on for this "
                        "session; use --thinking off"
                    )
            elif no_thinking:
                raise ValueError(
                    "--server-args --default-reasoning-effort: reasoning is off for this session "
                    "(--thinking off, or auto for this model); add --thinking on"
                )
    return extra


# llm-server is local: never route it through a proxy from the environment or system settings.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_json(port: int, path: str, timeout: float = 2) -> dict | None:
    """GET a JSON endpoint; None when the server does not answer. A 503 from /ready (refusing
    requests while memory is short) still carries the JSON body, so it is returned too."""
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with _OPENER.open(url, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except ValueError:
            return None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def is_up(port: int) -> bool:
    """llm-server loads the model before it serves HTTP, so any answer means it is ready."""
    try:
        _OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2).close()
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError):
        return False
    return True


def wait_ready(port: int, timeout: float, exited: Path | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_up(port):
            return True
        if exited is not None and exited.exists():
            return False
        time.sleep(1)
    return False
