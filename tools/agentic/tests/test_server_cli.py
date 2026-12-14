# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
from pathlib import Path

from coreai_agentic import app, cli
from coreai_agentic.server import ServerConfig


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
    assert "| tee -a /l/x.log" in config.shell(
        Path("/b/llm-server"), Path("/e/m"), "m", Path("/l/x.log")
    )


def test_pi_arguments_after_double_dash(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        app, "start", lambda mode, args, pi_args: seen.update(mode=mode, args=args, pi=pi_args)
    )
    cli.main(["pi", "--model", "smollm3-3b", "--batch", "4", "--", "--thinking", "off"])
    assert seen["mode"] == "pi" and seen["pi"] == ["--thinking", "off"]
    assert seen["args"].batch == 4 and seen["args"].port == 8080
