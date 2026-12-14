# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import json
from pathlib import Path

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
    assert providers["coreai"]["compat"]["supportsUsageInStreaming"] is False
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
