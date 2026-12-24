# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The Muse Glimmer text loaders on the base loader: a float checkpoint in the multimodal key
layout loads from a local directory, and ``mmap_path`` gives the same weights as file views."""

from __future__ import annotations

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from coreai_models.models.macos.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerForCausalLMEmbeddings,
)

from .._tiny_muse_glimmer import PREFIX, random_tiny_muse_glimmer, tiny_muse_glimmer_1_5_config


def _save_float_checkpoint(path, config) -> MuseGlimmerForCausalLM:  # type: ignore[no-untyped-def]
    """Write ``config`` as a float checkpoint in the published key layout and return the model.

    Text keys sit under ``model.language_model.``, ``lm_head`` at the root, qk_norm has no tensor,
    and one vision tensor stands in for the encoder the text loaders skip.
    """
    model = random_tiny_muse_glimmer(config)
    tensors = {
        (name.replace("model.", PREFIX, 1) if name.startswith("model.") else name): value.clone()
        for name, value in model.state_dict().items()
        if "qk_norm" not in name
    }
    tensors["model.vision_tower.layers.0.attn.v_proj.weight"] = torch.zeros(4, 4)
    raw = {"model_type": "muse_glimmer", "text_config": vars(config), "vision_config": {}}
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(raw))
    save_file(tensors, str(path / "model.safetensors"))
    return model


@pytest.mark.parametrize("cls", [MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings])
def test_mmap_path_loads_the_same_weights_as_file_views(tmp_path, cls):
    config = tiny_muse_glimmer_1_5_config(num_hidden_layers=2)
    want = _save_float_checkpoint(tmp_path / "ckpt", config).state_dict()
    if cls is MuseGlimmerForCausalLMEmbeddings:
        want = {k: v for k, v in want.items() if "embed_tokens" not in k}

    in_memory = cls.from_hf_memory_efficient(str(tmp_path / "ckpt"), target_dtype=torch.float32)
    mmap_dir = tmp_path / "mmap"
    mapped = cls.from_hf_memory_efficient(
        str(tmp_path / "ckpt"), target_dtype=torch.float32, mmap_path=str(mmap_dir)
    )

    assert sorted(os.listdir(mmap_dir)) == [
        "layer_0.safetensors",
        "layer_1.safetensors",
        "shared.safetensors",
    ]
    for got in (in_memory.state_dict(), mapped.state_dict()):
        assert got.keys() == want.keys()
        for key, value in want.items():
            assert torch.equal(got[key], value), key


@pytest.mark.parametrize(
    "options, match",
    [
        ({"use_attention_mask": True}, "use_attention_mask"),
        ({"checkpoint_quantization": "fractional_q4"}, "float weights only"),
    ],
)
def test_embeddings_loader_refuses_options_it_does_not_implement(tmp_path, options, match):
    _save_float_checkpoint(tmp_path, tiny_muse_glimmer_1_5_config(num_hidden_layers=2))
    with pytest.raises(ValueError, match=match):
        MuseGlimmerForCausalLMEmbeddings.from_hf_memory_efficient(str(tmp_path), **options)
