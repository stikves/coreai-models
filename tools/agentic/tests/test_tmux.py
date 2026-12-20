# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
from pathlib import Path

from coreai_agentic import tmux
from coreai_agentic.tmux import Layout, Pane


def fake_tmux():
    calls, ids = [], iter(f"%{i}" for i in range(10))

    def run(args):
        calls.append(args)
        return next(ids) if "-P" in args else ""

    return calls, run


def test_session_name_is_a_valid_target():
    assert tmux.session_name("qwen3.8-27b-ctx200k-b4") == "coreai-qwen3-8-27b-ctx200k-b4"


def test_three_panes_main_left_two_stacked_right():
    calls, run = fake_tmux()
    layout = Layout(
        "s", "coreai", [Pane("pi", "PI"), Pane("stats", "ST"), Pane("llm-server", "SV")]
    )
    assert layout.create(run) == {"pi": "%0", "stats": "%1", "llm-server": "%2"}
    assert calls[0][:3] == ["new-session", "-d", "-P"] and calls[0][-1] == "PI"
    splits = [c for c in calls if c[0] == "split-window"]
    assert [(c[1], c[c.index("-t") + 1], c[-1]) for c in splits] == [
        ("-h", "%0", "ST"),
        ("-v", "%1", "SV"),
    ]
    titles = [(c[2], c[4]) for c in calls if c[0] == "select-pane" and "-T" in c]
    assert titles == [("%0", "pi"), ("%1", "stats"), ("%2", "llm-server")]
    assert calls[-1] == ["select-pane", "-t", "%0"]


def test_log_pipe_appends_the_pane_output_to_the_log():
    assert tmux.log_pipe("%2", Path("/l/x.log")) == [
        "pipe-pane", "-o", "-t", "%2", "cat >> /l/x.log"]  # fmt: skip
    # tmux runs the command with sh, so a path with spaces is quoted for it.
    assert tmux.log_pipe("%2", Path("/l/my logs/x.log"))[-1] == "cat >> '/l/my logs/x.log'"


def test_two_panes_stacked_in_the_current_session():
    calls, run = fake_tmux()
    layout = Layout(
        "s", "s", [Pane("stats", "ST"), Pane("llm-server", "SV")], in_current_session=True
    )
    layout.create(run)
    assert calls[0][0] == "new-window"
    assert [c[1] for c in calls if c[0] == "split-window"] == ["-v"]
    assert layout.attach_command() is None


def test_attach_never_nests(monkeypatch):
    layout = Layout("s", "coreai", [])
    monkeypatch.delenv("TMUX", raising=False)
    assert layout.attach_command() == ["tmux", "attach-session", "-t", "=s"]
    monkeypatch.setenv("TMUX", "/tmp/tmux-501/default,1,0")
    assert layout.attach_command() == ["tmux", "switch-client", "-t", "=s"]


def test_run_tmux_treats_a_missing_pane_id_as_failure(monkeypatch):
    class Done:
        returncode, stdout, stderr = (
            0,
            "",
            "error creating /tmp/tmux-501/default (Operation not permitted)",
        )

    monkeypatch.setattr(tmux.subprocess, "run", lambda *a, **k: Done())
    try:
        tmux.run_tmux(["new-session", "-d", "-P", "-F", "#{pane_id}", "sleep 1"])
    except RuntimeError as e:
        assert "Operation not permitted" in str(e)
    else:
        raise AssertionError("no error")
    assert tmux.run_tmux(["select-pane", "-t", "%0"]) == ""
