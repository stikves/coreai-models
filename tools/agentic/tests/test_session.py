# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import json
import time

import pytest

from coreai_agentic import session

STATS = {
    "total_requests": 3,
    "total_tool_calls": 2,
    "total_prompt_tokens": 9000,
    "total_gen_tokens": 400,
    "avg_prefill_tok_per_sec": 20.0,
    "avg_decode_tok_per_sec": 10.0,
    "prefix_hit_rate": 0.5,
    "prefix_hits": 1,
    "prefix_misses": 1,
}


def plain(text: str) -> str:
    import re

    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_outro_lists_the_final_numbers(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("".join(f"line {i}\n" for i in range(10)))
    run = {"name": "m", "mode": "pi", "log": str(log), "started": time.time() - 75,
           "command": "tools/agentic/pi.py --model m"}  # fmt: skip
    out = plain(session.render_outro(run, STATS, True, "pi exited"))
    assert "pi exited" in out and "1m 15s" in out and "stopped" in out
    assert "9,000 prompt, 400 generated" in out and "decode 10.0 tok/s" in out
    assert "line 9" in out and "line 4" not in out  # the last five log lines
    assert "Resume: tools/agentic/pi.py --model m -- --continue" in out


def test_resume_keeps_the_pi_arguments():
    run = {"name": "m", "mode": "pi", "command": "tools/agentic/pi.py --model m",
           "pi_args": ["--tools", "read,bash", "--continue"]}  # fmt: skip
    out = plain(session.render_outro(run, STATS, True, "pi exited"))
    assert "Resume: tools/agentic/pi.py --model m -- --tools read,bash --continue" in out


def test_resume_args_keep_only_the_option_arguments():
    assert session.resume_args(["fix the failing test"]) == []
    assert session.resume_args(["--tools", "read,bash", "fix it", "@notes.md"]) == [
        "--tools", "read,bash"]  # fmt: skip
    assert session.resume_args(
        ["-p", "--verbose", "-r", "--no-session", "--session", "x.jsonl", "-c", "--thinking", "off"]
    ) == ["--verbose", "--thinking", "off"]  # fmt: skip
    assert session.resume_args(["--foo", "bar", "baz"]) == ["--foo", "bar"]  # unknown: a value


def test_outro_without_stats_or_a_stopped_server():
    out = plain(session.render_outro({"name": "m", "mode": "xcode"}, None, False, "q"))
    assert "not answering" in out and "still running" in out and "Resume" not in out


@pytest.fixture
def finishing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("TMUX_PANE", "%3")
    monkeypatch.setattr(session, "tmux", lambda *args: calls.append(list(args)))
    monkeypatch.setattr(session, "get_json", lambda port, path: STATS)
    monkeypatch.setattr(session, "is_up", lambda port: False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    def run(attach: str):
        run_file = tmp_path / "s.json"
        meta = {"name": "m", "port": 1, "session": "coreai-m", "attach": attach, "started": 0}
        run_file.write_text(json.dumps(meta))
        session.finish(run_file, "pi exited")
        return run_file

    return calls, run


def test_finish_from_outside_tmux_ends_the_session_and_leaves_the_outro(finishing):
    calls, run = finishing
    run_file = run("outside")
    assert calls == [["kill-pane", "-a", "-t", "%3"], ["kill-session", "-t", "=coreai-m"]]
    assert "pi exited" in run_file.with_suffix(".outro").read_text()
    assert "ended" in json.loads(run_file.read_text())


def test_finish_inside_tmux_shows_the_outro_then_switches_back(finishing, capsys):
    calls, run = finishing
    run("switch")
    assert "pi exited" in capsys.readouterr().out
    assert calls[1:] == [["switch-client", "-l"], ["kill-session", "-t", "=coreai-m"]]


def test_finish_in_a_window_closes_only_the_window(finishing):
    calls, run = finishing
    run("window")
    assert calls[-1] == ["kill-window", "-t", "%3"]
