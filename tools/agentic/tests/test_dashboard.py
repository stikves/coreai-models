# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
from rich.console import Console

from coreai_agentic import dashboard
from coreai_agentic.model import ModelInfo


def text(renderable) -> str:
    console = Console(width=120, record=True)
    console.print(renderable)
    return console.export_text()


RUN = {
    "mode": "xcode",
    "port": 1,
    "info": ModelInfo(
        "m-b4",
        hf_id="Qwen/Qwen3.8-27B",
        params="27B",
        context=4096,
        batch=4,
        layers=4,
        attention_layers=1,
        kv_heads=4,
        head_dim=128,
        metadata_version="0.3",
    ).to_dict(),  # fmt: skip
    "server": "batched lane, auto concurrent",
    "preflight": {"estimate": 2 * 2**30, "limit": 48 * 2**30, "warnings": ["too big"]},
    "acp_bin": "/x/bin/pi-acp",
}


def test_model_panel():
    out = text(dashboard.model_panel(RUN))
    assert "4,096 tokens x batch 4" in out and "4 layers (1 attention)" in out
    assert "batched lane" in out and "too big" in out


def test_model_panel_shows_warnings_as_text():
    # Rich reads only lowercase tags, so "[bold]" is what the escape has to keep as text.
    run = RUN | {"preflight": {"warnings": ["[Server] x", "[bold] x"]}}
    out = text(dashboard.model_panel(run))
    assert "[Server] x" in out and "[bold] x" in out


def test_model_panel_shows_the_serving_line_as_text():
    out = text(dashboard.model_panel(RUN | {"server": "batched lane, also [bold] x"}))
    assert "also [bold] x" in out


def test_server_panel_states(monkeypatch):
    replies = {"/ready": None, "/v1/stats": None}
    monkeypatch.setattr(dashboard, "get_json", lambda port, path: replies[path])
    assert "loading or stopped" in text(dashboard.server_panel(1))

    replies["/ready"] = {
        "busy": True,
        "cache": {"used_tokens": 10, "max_tokens": 100, "utilization": 0.1},
        "batching": {"concurrent_requests": 4, "active": 2, "queued": 1},
        "device_memory": {
            "metal_allocated_mb": 2048,
            "recommended_mb": 49152,
            "footprint_mb": 1024,
        },
        "estimated_memory": {"kv_cache_mb": 512, "batch_kv_cache_mb": 2048, "logits_scratch_mb": 1},
    }
    replies["/v1/stats"] = {
        "total_requests": 2,
        "avg_decode_tok_per_sec": 10.0,
        "top_tools": [{"name": "read", "count": 3}],
    }
    out = text(dashboard.server_panel(1))
    assert "busy" in out and "10 / 100 tokens in use" in out and "10.0 tok/s" in out
    assert "read×3" in out and "Prefix cache" not in out
    assert "2 active of 4, 1 queued" in out and "Metal 2.0 GiB of 48.0 GiB" in out
    assert "2.0 GiB (server estimate)" in out

    replies["/ready"] = {"device_memory": {"refusing": "low"}}
    assert "refusing requests" in text(dashboard.server_panel(1))


def test_server_panel_says_when_the_server_exited(monkeypatch, tmp_path):
    monkeypatch.setattr(dashboard, "get_json", lambda port, path: None)
    exited = tmp_path / "s.server-exited"
    assert "loading or stopped" in text(dashboard.server_panel(1, exited))
    exited.touch()
    assert "llm-server exited" in text(dashboard.server_panel(1, exited))
    # After the exit, the warnings and the last log lines are the summary: they show, escaped.
    out = text(
        dashboard.server_panel(
            1,
            exited,
            ["[Server] Warning: x"],
            ["Fatal error: boom", "[bold] Error: Unknown option --x"],
        )
    )
    assert "[Server] Warning: x" in out
    assert "Fatal error: boom" in out and "[bold] Error: Unknown option --x" in out


def test_system_panel_without_and_with_powermetrics():
    assert "N/A (run with --sudo-metrics)" in text(dashboard.SystemSampler(1, None).panel())
    power = dashboard.metrics.PowerSampler()
    power.latest = dashboard.metrics.PowerStats(neural_engine_mw=1500, gpu_mw=9000, cpu_mw=2000)
    assert "1.50 W" in text(dashboard.SystemSampler(1, power).panel())


def test_xcode_panel_names_the_adapter():
    assert "/x/bin/pi-acp" in text(dashboard.xcode_panel(RUN))


def test_log_watch_keeps_new_distinct_warnings(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("Warning: old session\n")
    watch = dashboard.LogWatch(log, offset=log.stat().st_size)
    with log.open("a") as f:
        f.write("Serving m\n")
        f.write("[Server] Warning: the chat template failed (x); using a plain-text prompt\n")
        f.write("⚠️  --concurrent-requests auto: serving one request at a time. n-gram\n")
        f.write("[Server] Warning: the chat template failed (x); using a plain-text prompt\n")
        f.write("Warning: partial")  # no newline yet
    warnings = watch.poll()
    assert len(warnings) == 2 and "chat template failed" in warnings[0]
    assert "old session" not in str(warnings)
    assert list(watch.tail) == [
        "⚠️  --concurrent-requests auto: serving one request at a time. n-gram",
        "[Server] Warning: the chat template failed (x); using a plain-text prompt",
    ]
    with log.open("a") as f:
        f.write(" line\n")
    assert watch.poll()[-1] == "Warning: partial line"
    assert list(watch.tail)[-1] == "Warning: partial line"


def test_server_panel_shows_warnings_escaped(monkeypatch):
    monkeypatch.setattr(
        dashboard, "get_json", lambda port, path: {"busy": False} if path == "/ready" else None
    )
    # Rich reads only lowercase tags, so "[bold]" is the one the escape has to keep as text.
    out = text(dashboard.server_panel(1, None, ["[Server] Warning: x", "[bold] x"]))
    assert "[Server] Warning: x" in out and "[bold] x" in out
