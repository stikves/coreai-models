# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""The app: check, export, describe, then lay out llm-server, the agent and the stats in tmux."""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import tmux
from .agents import (
    DEFAULT_MAX_REPLY,
    default_context,
    known_issues,
    pi_context_error,
    reply_limit,
    serve_without_thinking,
    thinking_warning,
    write_pi_models,
)
from .model import ModelRequest, chat_template, describe, ensure_export, preflight
from .paths import LOGS, PI_ACP_BIN, RUN
from .server import ServerConfig, is_up, server_extra_args
from .session import outro_path
from .setup import XCODE_AGENTS, build_server, checks, print_checks, xcode_version
from .util import log, read_json, write_json


def entry(*args: str) -> str:
    """A pane command that runs this package with the same interpreter."""
    return shlex.join([sys.executable, "-m", "coreai_agentic.cli", *args])


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="Registry short name, e.g. muse-glimmer-30b")
    p.add_argument(
        "--context", type=int, help="Export with this max context (--max-context-length)"
    )
    p.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Batched lane: export with --attention-mask batched --dynamic-batch-size N, "
        "and serve N requests at once",
    )
    p.add_argument(
        "--bundle", type=Path, help="Serve this exported bundle instead of exports/<name>"
    )
    p.add_argument("--port", type=int, default=8080, help="llm-server port (default: 8080)")
    p.add_argument("--prefill-graph", choices=["auto", "on", "off"], default="auto")
    p.add_argument(
        "--variant",
        choices=["auto", "coreai-pipelined", "coreai-sequential", "static-shape"],
        default="auto",
    )
    p.add_argument("--chunk-size", type=int, help="llm-server prefill chunk size")
    p.add_argument(
        "--server-args",
        action="append",
        default=[],
        metavar="ARGS",
        help="More llm-server options as one quoted string, e.g. "
        "--server-args='--request-timeout 600 --prefix-cache-mb 4096' (repeatable)",
    )
    p.add_argument(
        "--thinking",
        choices=["auto", "on", "off"],
        default="auto",
        help="llm-server reasoning: auto turns it off for pi on models that need it (agents.py)",
    )
    # Old command lines: --no-thinking is --thinking off.
    p.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_const",
        const="off",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--max-reply",
        type=int,
        default=DEFAULT_MAX_REPLY,
        help=f"Most tokens in one reply (default: {DEFAULT_MAX_REPLY}; 0: the whole context)",
    )
    p.add_argument(
        "--timeout", type=float, default=600, help="Seconds the agent waits for llm-server"
    )
    p.add_argument(
        "--sudo-metrics",
        action="store_true",
        help="Also sample powermetrics (Neural Engine, power)",
    )
    p.add_argument(
        "--window", action="store_true", help="Inside tmux: open a window, not a new session"
    )
    p.add_argument(
        "--restart", action="store_true", help="Replace a running session for this model"
    )


def start(mode: str, args: argparse.Namespace, pi_args: list[str] | None = None) -> None:
    """`pi.py` / `xcode.py`: everything up to handing the terminal to tmux."""
    if args.batch < 1:
        sys.exit("--batch must be 1 or more")
    if args.max_reply < 0:
        sys.exit("--max-reply must be 0 (the whole context) or more")
    items = checks()
    if not all(c.ok for c in items):
        print_checks(items)
        sys.exit("Not ready: run tools/agentic/setup.sh")
    if mode == "xcode" and (xcode_version() or (0,))[:2] < XCODE_AGENTS:
        sys.exit("xcode.py needs Xcode 27.2+ (custom agents in Settings > Intelligence)")

    req = ModelRequest(
        args.model, default_context(mode, args.context, args.bundle), args.batch, args.bundle
    )
    no_thinking = serve_without_thinking(req.model, mode, args.thinking)
    if no_thinking and args.thinking == "auto":
        log(f"reasoning off for {req.model} with tools (--thinking on to keep it)")
    try:
        extra = server_extra_args(args.server_args, no_thinking)
    except ValueError as e:
        sys.exit(f"error: {e}")
    # An explicit --context too small for pi: refuse before exporting (bundles are checked below).
    if mode == "pi" and req.context and (error := pi_context_error(req.context)):
        sys.exit(f"error: {error}")
    session = tmux.session_name(req.name) + ("-xcode" if mode == "xcode" else "")
    if tmux.has_session(session) and not args.window:
        if not args.restart:
            log(f"Session {session} is already running, attaching (--restart to replace it)")
            show(tmux.Layout(session, "coreai", []), existing_run_file(session, args.port))
            return
        stop_session(session, args.port)

    # Another of our sessions on this port (say, the same model with other options)?
    holders = [s for s in sessions_on_port(args.port) if s != session]
    if holders and not args.restart:
        sys.exit(
            f"Port {args.port} is used by {', '.join(holders)}: end it (q in its stats pane), "
            "pass --restart to replace it, or pick another --port"
        )
    for holder in holders:
        log(f"Stopping {holder}, which uses port {args.port}")
        stop_session(holder, args.port)

    bundle = ensure_export(req)
    info = describe(req.name, bundle)
    if mode == "pi" and (error := pi_context_error(info.context)):
        sys.exit(f"error: {error}")
    pre = preflight(info)
    warnings = list(pre.warnings)
    if warning := thinking_warning(no_thinking, chat_template(bundle)):
        warnings.append(warning)
    warnings += known_issues(req.model, info.hf_id)
    for warning in warnings:
        log(f"warning: {warning}")
    if pre.errors:
        sys.exit("\n".join(f"error: {e}" for e in pre.errors))

    if is_up(args.port):
        sys.exit(f"Port {args.port} already serves an API; stop that server or pass --port")
    write_pi_models(req.name, info, args.port, args.max_reply)
    log("PI Agent is ready")
    server_bin = build_server()

    config = ServerConfig(
        port=args.port,
        # The bundle decides: "auto" serves as many requests at once as it was exported for.
        concurrent="auto" if info.batch > 1 else "1",
        prefill_graph=args.prefill_graph,
        variant=args.variant,
        chunk_size=args.chunk_size,
        no_thinking=no_thinking,
        # the default for requests without max_tokens; pi sends its own, clamped to the context
        max_tokens=reply_limit(info, args.max_reply),
        extra=tuple(extra),
    )
    LOGS.mkdir(parents=True, exist_ok=True)
    server_log = LOGS / f"llm-server-{args.port}.log"
    run_file = run_file_for(session, args.port)
    # The server pane touches this when llm-server ends, for any reason (wait_ready stops on it).
    server_exited = run_file.with_suffix(".server-exited")
    # Created once the server pane is copied to the log; llm-server waits for it (see shell()).
    log_ready = run_file.with_suffix(".log-ready")
    run = {
        "mode": mode,
        "name": req.name,
        "port": args.port,
        "info": info.to_dict(),
        "preflight": {
            "estimate": pre.estimate_bytes,
            "limit": pre.limit_bytes,
            "warnings": warnings,
        },
        "server": config.describe(),
        "log": str(server_log),
        "server_exited": str(server_exited),
        "sudo_metrics": args.sudo_metrics,
        "acp_bin": str(PI_ACP_BIN),
        "session": session,
        # How the client got here decides how the session ends (session.finish).
        "attach": "window" if args.window and tmux.inside_tmux() else
                  "switch" if tmux.inside_tmux() else "outside",
        "command": getattr(args, "command_line", ""),
        "pi_args": pi_args or [],
        "started": time.time(),
    }  # fmt: skip
    outro_path(run_file).unlink(missing_ok=True)
    server_exited.unlink(missing_ok=True)
    log_ready.unlink(missing_ok=True)
    with server_log.open("a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {session}: {run['command']}\n")
    run["log_offset"] = server_log.stat().st_size  # the stats pane shows only what follows
    write_json(run_file, run)  # the panes read it

    server_pane = tmux.Pane(
        "llm-server", config.shell(server_bin, bundle, req.name, server_exited, log_ready)
    )
    stats_pane = tmux.Pane("stats", entry("stats", "--run-file", str(run_file)))
    if mode == "pi":
        agent = entry(
            "agent", "--run-file", str(run_file), "--model", req.name,
            "--port", str(args.port), "--timeout", str(args.timeout),
        )  # fmt: skip
        if pi_args:
            agent += " -- " + shlex.join(pi_args)
        panes = [tmux.Pane("pi", agent), stats_pane, server_pane]
    else:
        panes = [stats_pane, server_pane]

    in_current = args.window and tmux.inside_tmux()
    layout = tmux.Layout(session, session if in_current else "coreai", panes, in_current)
    log(f"Starting llm-server at port {args.port}")
    log("Starting PI Agent" + (", and linking to Xcode" if mode == "xcode" else ""))
    pane_ids = layout.create(tmux.run_tmux)
    # llm-server writes to its pane's terminal; the pane's output goes to the log from here on.
    # It starts only once log_ready exists, so a failed pipe is logged and the server starts anyway.
    try:
        tmux.run_tmux(tmux.log_pipe(pane_ids["llm-server"], server_log))
    except RuntimeError as e:
        log(f"warning: llm-server's output is not copied to {server_log}: {e}")
    log_ready.touch()
    show(layout, run_file)


def run_file_for(session: str, port: int) -> Path:
    """This launch's run file (its server-exited marker sits beside it). Keyed by session and
    port, so two --window launches of one model on different ports keep their own files."""
    return RUN / f"{session}-{port}.json"


def existing_run_file(session: str, port: int) -> Path:
    """The run file of a running session, whatever its port; else this launch's."""
    for run_file in sorted(RUN.glob(f"{session}-*.json")):
        if read_json(run_file).get("session") == session:
            return run_file
    return run_file_for(session, port)


def sessions_on_port(port: int) -> list[str]:
    """Our live tmux sessions whose llm-server uses `port`, from their run files."""
    names = []
    for run_file in sorted(RUN.glob("*.json")):
        run = read_json(run_file)
        name = run.get("session") or run_file.stem
        if run.get("port") == port and not run.get("ended") and tmux.has_session(name):
            names.append(name)
    return names


def stop_session(name: str, port: int) -> None:
    """Kill a session; its llm-server gets SIGHUP. Wait for it to let go of the port."""
    subprocess.run(["tmux", "kill-session", "-t", f"={name}"])
    deadline = time.monotonic() + 15
    while is_up(port) and time.monotonic() < deadline:
        time.sleep(0.5)


def show(layout: tmux.Layout, run_file: Path) -> None:
    """Put the session on screen.

    From outside tmux the launcher stays attached: when the session ends it prints the outro the
    finishing pane wrote; when you detach (`d`) the session keeps running; and when the terminal
    goes away (closing the tab sends SIGHUP) the session is ended with it.
    """
    attach = layout.attach_command()
    if attach is None:
        return
    if tmux.inside_tmux():
        os.execvp("tmux", attach)  # switch-client returns at once; the outro shows in the pane

    def hang_up(*_: object) -> None:
        subprocess.run(["tmux", "kill-session", "-t", f"={layout.session}"])
        os._exit(0)

    signal.signal(signal.SIGHUP, hang_up)
    subprocess.run(attach)
    outro = outro_path(run_file)
    if outro.exists():
        print(outro.read_text(), end="")
        outro.unlink()
    elif tmux.has_session(layout.session):
        port = read_json(run_file).get("port", "?")
        log(f"Detached: {layout.session} keeps running (llm-server on port {port}).")
        log("Run the same command to reattach; q in its stats pane ends it.")
