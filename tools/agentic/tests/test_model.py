# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import pytest

from coreai_agentic import model
from coreai_agentic.model import ModelInfo, ModelRequest


def test_request_name_and_export_command_carry_the_options():
    req = ModelRequest("qwen3.8-27b", context=200 * 1024, batch=4)
    assert req.name == "qwen3.8-27b-ctx200k-b4"
    assert req.export_command() == [
        "uv", "run", "--frozen", "coreai.llm.export", "qwen3.8-27b",
        "--output-name", "qwen3.8-27b-ctx200k-b4",
        "--max-context-length", "204800",
        "--attention-mask", "batched",
        "--dynamic-batch-size", "4",
    ]  # fmt: skip
    assert ModelRequest("smollm3-3b").export_command()[-2:] == ["--output-name", "smollm3-3b"]
    assert ModelRequest("m", context=200000).name == "m-ctx200000"


def test_ensure_export_skips_an_existing_bundle(tmp_path, monkeypatch, make_bundle):
    monkeypatch.setattr(model, "REPO", tmp_path)
    monkeypatch.setattr(model, "EXPORTS", tmp_path / "exports")
    bundle = make_bundle("exports/smollm3-3b")
    monkeypatch.setattr(model.subprocess, "run", lambda *a, **k: pytest.fail("export ran"))
    assert model.ensure_export(ModelRequest("smollm3-3b")) == bundle


def test_ensure_export_runs_outside_this_projects_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "REPO", tmp_path)
    monkeypatch.setattr(model, "EXPORTS", tmp_path / "exports")
    monkeypatch.setenv("VIRTUAL_ENV", "/x/.venv")
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return model.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(model.subprocess, "run", run)
    model.ensure_export(ModelRequest("smollm3-3b", batch=2))
    ((cmd, kw),) = calls
    assert cmd[-2:] == ["--dynamic-batch-size", "2"]
    assert kw["cwd"] == tmp_path and "VIRTUAL_ENV" not in kw["env"]


def test_ensure_export_overwrites_an_interrupted_export(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "REPO", tmp_path)
    monkeypatch.setattr(model, "EXPORTS", tmp_path / "exports")
    (tmp_path / "exports/m").mkdir(parents=True)  # a partial .aimodel, no metadata.json
    (tmp_path / "exports/m/m.aimodel").write_bytes(b"partial")
    calls = []
    monkeypatch.setattr(
        model.subprocess,
        "run",
        lambda cmd, **kw: calls.append(cmd) or model.subprocess.CompletedProcess(cmd, 0),
    )
    model.ensure_export(ModelRequest("m"))
    assert calls[0][-1] == "--overwrite"


def test_a_failed_export_exits_with_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "REPO", tmp_path)
    monkeypatch.setattr(model, "EXPORTS", tmp_path / "exports")
    monkeypatch.setattr(
        model.subprocess, "run", lambda cmd, **kw: model.subprocess.CompletedProcess(cmd, 1)
    )
    with pytest.raises(SystemExit, match="The export failed"):
        model.ensure_export(ModelRequest("m"))


def test_param_label():
    assert model.param_label("Qwen/Qwen3.6-35B-A3B") == "35B (3B active)"
    assert model.param_label("HuggingFaceTB/SmolLM3-3B") == "3B"
    assert model.param_label("mistralai/Mixtral-8x7B-Instruct-v0.1") == "8x7B"
    assert model.param_label("org/no-size") == ""


def test_describe_reads_the_bundle_and_the_hf_config(make_bundle, hf_cache):
    hf_cache(
        "Qwen/Qwen3.8-27B",
        {"text_config": {
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        }},
    )  # fmt: skip
    info = model.describe("q", make_bundle(context=1000, batch=4, hf_id="Qwen/Qwen3.8-27B"))
    assert (info.params, info.layers, info.attention_layers, info.kv_heads, info.head_dim) == (
        "27B",
        4,
        1,
        4,
        128,
    )
    assert (info.context, info.batch, info.prefill_graph, info.drafter) == (1000, 4, True, False)
    assert info.compression == "smollm3_mixed_4bit_8bit" and info.disk_bytes > 1000
    # K and V, 1 attention layer, 4 heads x 128, 1000 tokens, batch 4, bf16
    assert info.kv_cache_bytes() == 2 * 1 * 4 * 128 * 2 * 1000 * 4


def test_describe_without_a_cached_config(make_bundle, hf_cache):
    info = model.describe("s", make_bundle())
    assert (info.layers, info.kv_cache_bytes()) == (0, 0)


def test_preflight(monkeypatch):
    monkeypatch.setattr(model, "supported_metadata_versions", lambda: ["0.3", "0.2"])
    monkeypatch.setattr(model, "gpu_working_set", lambda memory: 10 * 2**30)
    big = ModelInfo("m", disk_bytes=9 * 2**30, metadata_version="0.9", context=100_000,
                    attention_layers=8, kv_heads=8, head_dim=128)  # fmt: skip
    result = model.preflight(big, memory=16 * 2**30)
    assert "metadata version 0.9" in result.errors[0]
    assert "over the GPU working set" in result.warnings[0]
    small = ModelInfo("m", disk_bytes=2**30, metadata_version="0.3", context=4096)
    assert model.preflight(small, memory=16 * 2**30).errors == []


def test_supported_metadata_versions_ignore_comments_and_annotations(tmp_path):
    swift = tmp_path / "ModelBundle.swift"
    swift.write_text(
        'static let url = "https://example.com"\n'
        '// static let supportedMetadataVersions = ["0.2"]\n'
        'static let ngram: String = "0.4" // the current one\n'
        "static let supportedMetadataVersions: [String] = [\n"
        "    Self.ngram,   // trailing comment, with a comma\n"
        '    "0.3",\n'
        "]\n"
    )
    assert model.supported_metadata_versions(swift) == ["0.4", "0.3"]


def test_supported_metadata_versions_refuse_to_guess(tmp_path):
    swift = tmp_path / "ModelBundle.swift"
    swift.write_text(
        'enum Nested { static let x = "9.9" }\n'
        'static let x = "0.4"\n'
        'static let supportedMetadataVersions = [x, "0.3"]\n'
    )
    assert model.supported_metadata_versions(swift) == []  # x is declared twice: which one?
    swift.write_text('static let supportedMetadataVersions = Set(["0.3"])\n')
    assert model.supported_metadata_versions(swift) == []  # a form this does not read
    assert model.supported_metadata_versions(tmp_path / "missing.swift") == []


def test_preflight_says_when_the_version_check_is_off(monkeypatch):
    monkeypatch.setattr(model, "supported_metadata_versions", lambda: [])
    monkeypatch.setattr(model, "gpu_working_set", lambda memory: 10 * 2**30)
    result = model.preflight(ModelInfo("m", metadata_version="0.9", context=4096), memory=2**34)
    assert result.errors == []  # no check, so no refusal
    assert "could not read the supported metadata versions" in result.warnings[0]


def test_supported_metadata_versions_come_from_the_swift_source():
    # The tree's own list: 0.3 and 0.2 on every tree. Trees with Qwen4 bundles add 0.4 through a
    # named constant, which test_supported_metadata_versions_resolve_constants covers.
    assert {"0.3", "0.2"} <= set(model.supported_metadata_versions())


def test_supported_metadata_versions_resolve_constants(tmp_path):
    swift = tmp_path / "ModelBundle.swift"
    swift.write_text(
        'static let ngram = "0.4"\nstatic let supportedMetadataVersions = [ngram, "0.3"]\n'
    )
    assert model.supported_metadata_versions(swift) == ["0.4", "0.3"]
    swift.write_text('static let supportedMetadataVersions = [unknownName, "0.3"]\n')
    assert model.supported_metadata_versions(swift) == []  # unreadable: no check, no false refusal


def test_chat_template_skips_a_null_named_template(tmp_path):
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer/tokenizer_config.json").write_text(
        '{"chat_template": [{"name": "default", "template": null}, '
        '{"name": "tool_use", "template": "B"}]}'
    )
    assert model.chat_template(tmp_path) == "B"


def test_chat_template_from_jinja_or_tokenizer_config(tmp_path):
    assert model.chat_template(tmp_path) is None
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer/tokenizer_config.json").write_text(
        '{"chat_template": [{"name": "default", "template": "A"}, '
        '{"name": "tool_use", "template": "B"}]}'
    )
    assert model.chat_template(tmp_path) == "A\nB"
    (tmp_path / "tokenizer/chat_template.jinja").write_text("{{ enable_thinking }}")
    assert model.chat_template(tmp_path) == "{{ enable_thinking }}"
