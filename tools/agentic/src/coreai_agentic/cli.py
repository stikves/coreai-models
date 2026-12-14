# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""coreai-agentic: run coding agents against a local llm-server.

    setup  [--update|--rebuild|--check]   clone and build pi, pi-acp and llm-server
    pi     --model NAME [...] [-- PI_ARGS]   tmux: pi | stats | llm-server
    xcode  --model NAME [...]              tmux: stats (with the Xcode link) | llm-server

Xcode -> (ACP) -> pi-acp -> pi --mode rpc -> llm-server (OpenAI API on 127.0.0.1).
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    pi_args: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, pi_args = argv[:split], argv[split + 1 :]

    if argv[:1] == ["setup"]:  # setup.py has its own parser
        from .setup import main as setup_main

        setup_main(argv[1:])
        return

    parser = argparse.ArgumentParser(prog="coreai-agentic", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    from .app import add_model_args

    sub.add_parser("setup", help="Clone and build pi, pi-acp and llm-server", add_help=False)
    for mode, text in (("pi", "pi in the terminal"), ("xcode", "pi inside Xcode through ACP")):
        add_model_args(sub.add_parser(mode, help=f"Serve a model with {text}, in tmux"))

    p = sub.add_parser("stats", help=argparse.SUPPRESS)
    p.add_argument("--run-file", type=Path, required=True)
    p = sub.add_parser("agent", help=argparse.SUPPRESS)
    p.add_argument("--run-file", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--timeout", type=float, default=600)

    args = parser.parse_args(argv)
    if pi_args and args.command != "pi":
        parser.error("arguments after -- go to pi; only `pi` takes them")
    if args.command in ("pi", "xcode"):
        from .app import start

        # The outro's resume hint: the same command, without --restart.
        rest = [a for a in argv[1:] if a != "--restart"]
        args.command_line = shlex.join([f"tools/agentic/{args.command}.py", *rest])
        start(args.command, args, pi_args)
    elif args.command == "stats":
        from .dashboard import run_dashboard

        run_dashboard(args.run_file)
    elif args.command == "agent":
        from .agents import run_agent

        run_agent(args.run_file, args.model, args.port, args.timeout, pi_args)


if __name__ == "__main__":
    main()
