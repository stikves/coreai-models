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
        self, binary: Path, bundle: Path, model_name: str, log: Path, exited: Path | None = None
    ) -> str:
        """The pane command: the server's output on screen and appended to the log (earlier
        sessions stay in it, each after a header line the app writes). It touches `exited` when
        the server process ends, for any reason."""
        server = shlex.join(self.args(binary, bundle, model_name))
        command = f"{server} 2>&1 | tee -a {shlex.quote(str(log))}"
        if exited is not None:
            command += f"; touch {shlex.quote(str(exited))}"
        return command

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
    sets, or a reasoning default that contradicts --no-thinking (llm-server would exit)."""
    extra = [token for value in values for token in shlex.split(value)]
    for token in extra:
        flag = token.split("=", 1)[0]
        if flag in LAUNCHER_FLAGS:
            own = LAUNCHER_FLAGS[flag]
            raise ValueError(
                f"--server-args {flag}: " + (f"use {own}" if own else "the launcher sets it")
            )
        if no_thinking and flag == "--default-reasoning-effort":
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
