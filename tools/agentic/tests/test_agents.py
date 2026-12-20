# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import json
from pathlib import Path

import pytest

from coreai_agentic import agents
from coreai_agentic.model import ModelInfo


def test_write_pi_models_points_pi_at_the_server_and_keeps_other_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "AGENT_DIR", tmp_path)
    (tmp_path / "models.json").write_text(json.dumps({"providers": {
        "other": {"baseUrl": "http://x"},
        "coreai": {"models": [{"id": "old"}, {"id": "m", "contextWindow": 1}]},
    }}))  # fmt: skip
    (tmp_path / "settings.json").write_text(json.dumps({"theme": "dark", "trackingId": "t"}))

    agents.write_pi_models("m", ModelInfo("m", context=65536), 9090)

    providers = json.loads((tmp_path / "models.json").read_text())["providers"]
    assert providers["other"] == {"baseUrl": "http://x"}
    assert providers["coreai"]["baseUrl"] == "http://127.0.0.1:9090/v1"
    assert providers["coreai"]["compat"]["supportsUsageInStreaming"] is True
    assert [m["id"] for m in providers["coreai"]["models"]] == ["old", "m"]
    assert providers["coreai"]["models"][1] | {} == {
        "id": "m", "name": "m", "input": ["text"], "reasoning": False,
        "contextWindow": 65536, "maxTokens": 16384,
    }  # fmt: skip
    assert json.loads((tmp_path / "settings.json").read_text()) == {
        "theme": "dark",
        "defaultProvider": "coreai",
        "defaultModel": "m",
        "enableAnalytics": False,
        "enabledModels": ["coreai/*"],
        "compaction": {"reserveTokens": 16384, "keepRecentTokens": 16384},
    }


def test_compaction_scales_down_for_small_windows():
    assert agents.compaction_settings(8192) == {"reserveTokens": 2048, "keepRecentTokens": 2048}
    assert agents.compaction_settings(262144) == {"reserveTokens": 16384, "keepRecentTokens": 20000}


def test_reply_limit():
    info = ModelInfo("m", context=65536)
    assert agents.reply_limit(info) == 16384
    assert agents.reply_limit(info, 0) == 65536
    assert agents.reply_limit(ModelInfo("m", context=8192)) == 8192


def test_serve_without_thinking_truth_table():
    assert agents.serve_without_thinking("smollm3-3b", "pi", "auto") is True
    assert agents.serve_without_thinking("SmolLM3-3B-ctx32k", "pi", "auto") is True
    assert agents.serve_without_thinking("qwen3-8b", "pi", "auto") is False
    assert agents.serve_without_thinking("smollm3-3b", "xcode", "auto") is False
    assert agents.serve_without_thinking("smollm3-3b", "pi", "on") is False
    assert agents.serve_without_thinking("qwen3-8b", "pi", "off") is True


def test_thinking_warning_only_when_off_and_unread():
    assert agents.thinking_warning(True, "{% if reasoning_strength %}") is not None
    assert agents.thinking_warning(True, "{% if enable_thinking %}") is None
    assert agents.thinking_warning(False, "{% if reasoning_strength %}") is None
    assert agents.thinking_warning(True, None) is None  # no template found: say nothing


def test_known_issues_match_name_or_hf_id():
    assert len(agents.known_issues("muse-glimmer-30b", "meta-models/Muse-Glimmer-30B")) == 1
    assert "SmolLM3" in agents.known_issues("smollm3-3b", "")[0]
    assert "Gemma 4" in agents.known_issues("my-bundle", "google/gemma-4-E2B-it")[0]
    assert agents.known_issues("qwen3-8b", "Qwen/Qwen3-8B") == []


def test_run_agent_ends_the_session_when_the_server_exited(tmp_path, monkeypatch):
    exited = tmp_path / "s.server-exited"
    exited.touch()
    run_file = tmp_path / "s.json"
    run_file.write_text(json.dumps({"port": 1, "server_exited": str(exited)}))
    ended = []
    monkeypatch.setattr(agents, "finish", lambda rf, reason: ended.append(reason))
    monkeypatch.setattr(agents.subprocess, "run", lambda *a, **k: pytest.fail("pi ran"))
    agents.run_agent(run_file, "m", 1, 30, [])
    assert ended and "exited before it was ready" in ended[0]


def test_default_context_is_pi_minimum_unless_given():
    assert agents.default_context("pi", None, None) == agents.PI_MIN_CONTEXT == 32768
    assert agents.default_context("pi", 8192, None) == 8192
    assert agents.default_context("pi", None, Path("/b")) is None
    assert agents.default_context("xcode", None, None) is None


def test_pi_refuses_a_small_context_but_not_unknown_or_large():
    assert agents.pi_context_error(0) is None
    assert agents.pi_context_error(32768) is None
    assert agents.pi_context_error(65536) is None
    message = agents.pi_context_error(8192)
    assert "32,768" in message and "8,192" in message and "--context 32768" in message
