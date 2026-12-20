# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import shlex
import subprocess
import threading
from pathlib import Path

import pytest

from coreai_agentic import app, cli
from coreai_agentic.server import ServerConfig, server_extra_args


def test_server_args_for_the_batched_lane():
    config = ServerConfig(
        port=9090,
        concurrent="auto",
        prefill_graph="off",
        chunk_size=512,
        no_thinking=True,
        max_tokens=8192,
    )
    args = config.args(Path("/b/llm-server"), Path("/e/m"), "m")
    assert args[:5] == ["/b/llm-server", "--model", "/e/m", "--port", "9090"]
    assert args[args.index("--concurrent-requests") + 1] == "auto"
    assert args[-5:] == ["--chunk-size", "512", "--max-tokens", "8192", "--no-thinking"]
    assert config.describe().startswith("batched lane, auto concurrent")
    assert "replies up to 8,192 tokens" in config.describe()
    assert "reasoning off" in config.describe()
    assert "reasoning template default" in ServerConfig().describe()


def test_pi_arguments_after_double_dash(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        app, "start", lambda mode, args, pi_args: seen.update(mode=mode, args=args, pi=pi_args)
    )
    cli.main(["pi", "--model", "smollm3-3b", "--batch", "4", "--", "--thinking", "off"])
    assert seen["mode"] == "pi" and seen["pi"] == ["--thinking", "off"]
    assert seen["args"].batch == 4 and seen["args"].port == 8080


def test_server_extra_args_split_and_refuse_launcher_flags():
    assert server_extra_args(["--request-timeout 600", "--prefix-cache-mb=4096"], False) == [
        "--request-timeout", "600", "--prefix-cache-mb=4096"]  # fmt: skip
    with pytest.raises(ValueError, match="use --max-reply"):
        server_extra_args(["--max-tokens 9"], False)
    with pytest.raises(ValueError, match="use --bundle"):
        server_extra_args(["--model=/x"], False)
    with pytest.raises(ValueError, match="--thinking on"):
        server_extra_args(["--default-reasoning-effort high"], True)
    assert server_extra_args(["--default-reasoning-effort high"], False)[-1] == "high"


def test_extra_args_go_last_and_show_in_describe():
    config = ServerConfig(extra=("--verbose",))
    assert config.args(Path("/b"), Path("/m"), "m")[-1] == "--verbose"
    assert config.describe().endswith("also --verbose")


def test_server_extra_args_none_follows_the_reasoning_setting():
    assert server_extra_args(["--default-reasoning-effort none"], True) == [
        "--default-reasoning-effort", "none"]  # fmt: skip
    assert server_extra_args(["--default-reasoning-effort=NONE"], True) == [
        "--default-reasoning-effort=NONE"]  # fmt: skip
    with pytest.raises(ValueError, match="use --thinking off"):
        server_extra_args(["--default-reasoning-effort none"], False)
    with pytest.raises(ValueError, match="use --thinking off"):
        server_extra_args(["--default-reasoning-effort=none"], False)
    with pytest.raises(ValueError, match="add --thinking on"):
        server_extra_args(["--default-reasoning-effort=high"], True)


def test_pane_command_runs_llm_server_on_the_pane_terminal():
    command = ServerConfig().shell(Path("/b/llm-server"), Path("/e/m"), "m")
    assert shlex.split(command)[:2] == ["/bin/sh", "-c"]  # not the login shell
    # The pane is the terminal (no pipe, no tee): tmux.log_pipe copies it to the log.
    assert "tee" not in command and "2>&1" not in command


def test_shell_touches_the_exit_marker_when_the_server_ends():
    command = ServerConfig().shell(
        Path("/b/llm-server"), Path("/e/m"), "m", Path("/r/s.server-exited")
    )
    script = shlex.split(command)[2]
    # Ctrl-C reaches the shell as well as llm-server: the trap writes the marker and the shell
    # goes on to the touch after the server.
    assert script.startswith("trap 'touch /r/s.server-exited; exit' INT; /b/llm-server ")
    assert script.endswith("; touch /r/s.server-exited")


def test_pane_command_waits_for_the_log_ready_marker():
    command = ServerConfig().shell(
        Path("/b/llm-server"), Path("/e/m"), "m", Path("/r/s.server-exited"), Path("/r/s.log-ready")
    )
    script = shlex.split(command)[2]
    wait = "while [ ! -e /r/s.log-ready ] && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done"
    assert f"i=0; {wait}; /b/llm-server " in script  # the wait comes before llm-server
    assert ServerConfig().shell(Path("/b/llm-server"), Path("/e/m"), "m").count("while") == 0


def test_the_pane_command_starts_the_server_only_once_ready_exists(tmp_path):
    # A stand-in for llm-server: it records whether the ready marker was there when it started.
    binary = tmp_path / "fake-llm-server"
    seen, ready = tmp_path / "seen", tmp_path / "ready"
    binary.write_text(f"#!/bin/sh\n[ -e {ready} ] && echo ready > {seen} || echo early > {seen}\n")
    binary.chmod(0o755)
    command = ServerConfig().shell(
        binary, Path("/e/m"), "m", tmp_path / "s.server-exited", tmp_path / "ready"
    )
    threading.Timer(0.5, (tmp_path / "ready").touch).start()
    assert subprocess.run(shlex.split(command), timeout=30).returncode == 0
    assert (tmp_path / "seen").read_text() == "ready\n"
    assert (tmp_path / "s.server-exited").exists()  # and the marker when it ends
