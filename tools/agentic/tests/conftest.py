# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import json
from pathlib import Path

import pytest


@pytest.fixture
def make_bundle(tmp_path):
    def make(name="b", context=65536, batch=None, version="0.3", hf_id="HuggingFaceTB/SmolLM3-3B"):
        path = tmp_path / name
        path.mkdir(parents=True)
        language = {
            "max_context_length": context,
            "function_map": {"main": ["main"], "prefill": ["prefill"]},
        }
        if batch:
            language["max_batch_size"] = batch
        meta = {
            "metadata_version": version,
            "assets": {"main": "m.aimodel"},
            "language": language,
            "source": {"hf_model_id": hf_id},
            "compression": "smollm3_mixed_4bit_8bit",
        }
        (path / "metadata.json").write_text(json.dumps(meta))
        (path / "m.aimodel").write_bytes(b"x" * 1000)
        return path

    return make


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    """A Hugging Face cache with one config.json; returns a writer."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

    def write(hf_id: str, config: dict) -> Path:
        snap = tmp_path / "hf/hub" / f"models--{hf_id.replace('/', '--')}" / "snapshots/abc"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text(json.dumps(config))
        return snap

    return write
