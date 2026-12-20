# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import json
from pathlib import Path

import pytest

from coreai_agentic import app, cli
from coreai_agentic.model import Preflight


@pytest.fixture
def stubbed(tmp_path, monkeypatch, make_bundle):
    """start() with every outside effect replaced: no checks, export, build, tmux or exec."""
    bundle = make_bundle("exports/m-b4", batch=4)
    calls = {"tmux": [], "exec": [], "attach": [], "pi_models": []}
    ids = iter(f"%{i}" for i in range(10))

    def fake_tmux(args):
        calls["tmux"].append(args)
        return next(ids) if "-P" in args else ""

    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setattr(app, "checks", lambda: [])
    monkeypatch.setattr(app, "xcode_version", lambda: (27, 2))
    monkeypatch.setattr(app.tmux, "has_session", lambda name: False)
    monkeypatch.setattr(app.tmux, "run_tmux", fake_tmux)
    monkeypatch.setattr(app, "ensure_export", lambda req: bundle)
    monkeypatch.setattr(app, "preflight", lambda info: Preflight([], [], 1, 2))
    monkeypatch.setattr(app, "is_up", lambda port: False)
    monkeypatch.setattr(app, "write_pi_models", lambda *a: calls["pi_models"].append(a))
    monkeypatch.setattr(app, "build_server", lambda: Path("/b/llm-server"))
    monkeypatch.setattr(app, "RUN", tmp_path / "run")
    monkeypatch.setattr(app, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(app.os, "execvp", lambda file, argv: calls["exec"].append(argv))
    monkeypatch.setattr(app.subprocess, "run", lambda argv, **kw: calls["attach"].append(argv))
    return tmp_path, calls


def args(*argv):
    parser = cli.argparse.ArgumentParser()
    app.add_model_args(parser)
    return parser.parse_args(["--model", "m", *argv])


def pane_commands(calls):
    return [c[-1] for c in calls["tmux"] if c[0] in ("new-session", "split-window")]


def test_pi_mode_lays_out_pi_stats_and_server(stubbed):
    tmp_path, calls = stubbed
    app.start("pi", args("--batch", "4", "--port", "9090"), ["--thinking", "off"])

    agent, stats, server = pane_commands(calls)
    assert "--model m-ctx32k-b4 --port 9090" in agent and agent.endswith("-- --thinking off")
    assert "stats --run-file" in stats
    assert "/b/llm-server" in server and "--concurrent-requests auto" in server
    assert "--max-tokens 16384" in server  # the server default; pi also sends max_tokens
    assert calls["attach"] == [
        ["tmux", "attach-session", "-t", "=coreai-m-ctx32k-b4"]
    ]  # waits, then outro
    assert calls["pi_models"][0][0] == "m-ctx32k-b4"

    run = json.loads((tmp_path / "run/coreai-m-ctx32k-b4.json").read_text())
    assert (run["session"], run["attach"]) == ("coreai-m-ctx32k-b4", "outside")
    assert run["info"]["batch"] == 4 and run["port"] == 9090
    assert server.endswith(".server-exited")
    assert run["server_exited"].endswith("coreai-m-ctx32k-b4.server-exited")
    log = (tmp_path / "logs/llm-server-9090.log").read_text()
    assert log.startswith("\n=== ") and "coreai-m-ctx32k-b4: " in log
    assert run["log_offset"] == len(log.encode())


def test_xcode_mode_has_no_agent_pane(stubbed):
    tmp_path, calls = stubbed
    app.start("xcode", args("--batch", "4"))
    stats, server = pane_commands(calls)
    assert "stats" in stats and "llm-server" in server
    assert json.loads((tmp_path / "run/coreai-m-b4-xcode.json").read_text())["mode"] == "xcode"


def test_unreadable_bundle_stops_before_tmux(stubbed, monkeypatch):
    _, calls = stubbed
    monkeypatch.setattr(app, "preflight", lambda info: Preflight(["metadata 0.9"], [], 1, 2))
    with pytest.raises(SystemExit, match="metadata 0.9"):
        app.start("pi", args())
    assert calls["tmux"] == []


def test_xcode_mode_needs_xcode_27_2(stubbed, monkeypatch):
    monkeypatch.setattr(app, "xcode_version", lambda: (27, 0))
    with pytest.raises(SystemExit, match="Xcode 27.2"):
        app.start("xcode", args())
    app.start("pi", args())  # pi in the terminal only needs Xcode to build llm-server


def test_thinking_flag_and_its_old_alias():
    assert args().thinking == "auto"
    assert args("--thinking", "on").thinking == "on"
    assert args("--no-thinking").thinking == "off"  # hidden alias for --thinking off


def test_negative_max_reply_is_refused(stubbed):
    with pytest.raises(SystemExit, match="--max-reply must be 0"):
        app.start("pi", args("--max-reply", "-1"))


def test_thinking_off_warns_when_the_template_ignores_it(stubbed, capsys):
    tmp_path, _ = stubbed
    tok = tmp_path / "exports/m-b4/tokenizer"
    tok.mkdir()
    (tok / "chat_template.jinja").write_text("{{ reasoning_strength }}")
    app.start("pi", args("--thinking", "off"))
    assert "does not read" in capsys.readouterr().out
    run = json.loads((tmp_path / "run/coreai-m-ctx32k.json").read_text())
    assert any("enable_thinking" in w for w in run["preflight"]["warnings"])


def test_server_args_reach_the_server_pane(stubbed):
    _, calls = stubbed
    app.start(
        "pi", args("--server-args=--request-timeout 600", "--server-args", "--verbose --top-p 0.9")
    )
    server = pane_commands(calls)[2]
    assert "--request-timeout 600 --verbose --top-p 0.9 2>&1 | tee -a" in server


def test_server_args_refuse_launcher_flags_before_export(stubbed, monkeypatch):
    monkeypatch.setattr(app, "ensure_export", lambda req: pytest.fail("exported"))
    with pytest.raises(SystemExit, match="use --max-reply"):
        app.start("pi", args("--server-args=--max-tokens 9"))


def test_xcode_refuses_pi_arguments():
    with pytest.raises(SystemExit):
        cli.main(["xcode", "--model", "m", "--", "--thinking", "off"])


def test_inside_tmux_switches_the_client(stubbed, monkeypatch):
    tmp_path, calls = stubbed
    monkeypatch.setenv("TMUX", "/tmp/tmux-501/default,1,0")
    app.start("pi", args())
    assert calls["exec"] == [["tmux", "switch-client", "-t", "=coreai-m-ctx32k"]]
    assert json.loads((tmp_path / "run/coreai-m-ctx32k.json").read_text())["attach"] == "switch"


def test_show_prints_the_outro_after_the_session(tmp_path, monkeypatch, capsys):
    run_file = tmp_path / "s.json"
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setattr(
        app.subprocess, "run", lambda argv, **kw: run_file.with_suffix(".outro").write_text("BYE\n")
    )
    app.show(app.tmux.Layout("s", "coreai", []), run_file)
    assert capsys.readouterr().out == "BYE\n"
    assert not run_file.with_suffix(".outro").exists()


def holder_run_file(tmp_path, name="coreai-old", port=8080, **extra):
    (tmp_path / "run").mkdir(exist_ok=True)
    (tmp_path / "run" / f"{name}.json").write_text(json.dumps({"port": port, **extra}))


def test_another_session_on_the_port_is_named(stubbed, monkeypatch):
    tmp_path, calls = stubbed
    holder_run_file(tmp_path)
    holder_run_file(tmp_path, "coreai-done", ended=1)  # ended sessions do not count
    holder_run_file(tmp_path, "coreai-other-port", port=9000)
    monkeypatch.setattr(app.tmux, "has_session", lambda name: name != "coreai-m-ctx32k")
    with pytest.raises(SystemExit, match="Port 8080 is used by coreai-old"):
        app.start("pi", args())


def test_restart_replaces_the_session_on_the_port(stubbed, monkeypatch):
    tmp_path, calls = stubbed
    holder_run_file(tmp_path)
    monkeypatch.setattr(app.tmux, "has_session", lambda name: name == "coreai-old")
    stopped = []
    monkeypatch.setattr(app, "stop_session", lambda name, port: stopped.append((name, port)))
    app.start("pi", args("--restart"))
    assert stopped == [("coreai-old", 8080)]


def test_detaching_leaves_the_session_and_says_so(tmp_path, monkeypatch, capsys):
    run_file = tmp_path / "s.json"
    run_file.write_text(json.dumps({"port": 8080}))
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setattr(app.subprocess, "run", lambda argv, **kw: None)
    monkeypatch.setattr(app.tmux, "has_session", lambda name: True)
    app.show(app.tmux.Layout("s", "coreai", []), run_file)
    assert "Detached: s keeps running (llm-server on port 8080)" in capsys.readouterr().out


def test_closing_the_terminal_ends_the_session(tmp_path, monkeypatch):
    killed, exits = [], []
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setattr(app.subprocess, "run", lambda argv, **kw: killed.append(argv))
    monkeypatch.setattr(app.os, "_exit", exits.append)
    monkeypatch.setattr(app.tmux, "has_session", lambda name: False)
    previous = app.signal.getsignal(app.signal.SIGHUP)
    try:
        app.show(app.tmux.Layout("s", "coreai", []), tmp_path / "s.json")
        app.signal.getsignal(app.signal.SIGHUP)(app.signal.SIGHUP, None)
    finally:
        app.signal.signal(app.signal.SIGHUP, previous)
    assert killed[-1] == ["tmux", "kill-session", "-t", "=s"] and exits == [0]
