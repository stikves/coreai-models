# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Opt-in additive-attention-mask override for macOS Qwen2 attention (SmolLM3 shares this class).

Proves that an explicit additive ``attn_mask`` reproduces the default ``is_causal`` path,
including the NoPE layers SmolLM3 uses, and that masked padding does not leak into the
unpadded rows of a batch. Default-off, so the existing export contract is untouched.
"""

import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2Config

from coreai_models._constants import MAIN_GRAPH_NAME
from coreai_models.models.base import TraceSpec
from coreai_models.models.macos.qwen2 import (
    Attention,
    Qwen2ForCausalLM,
    Qwen2Model,
    TransformerBlock,
)
from coreai_models.primitives.macos.cache import KVCache

# SmolLM3 skips RoPE on every fourth layer; layer 2 here is a NoPE layer.
NO_ROPE_LAYERS = [1, 1, 0, 1]


def _tiny_config(max_position_embeddings: int = 32) -> Qwen2Config:
    config = Qwen2Config(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=len(NO_ROPE_LAYERS),
        intermediate_size=128,
        vocab_size=100,
        max_position_embeddings=max_position_embeddings,
        head_dim=16,
    )
    config.rope_scaling = None
    config.rope_theta = 10000.0
    config.no_rope_layers = list(NO_ROPE_LAYERS)
    return config


def _causal_additive_mask(seq_len: int) -> torch.Tensor:
    """Additive causal mask broadcastable to [B, heads, q, k]."""
    return torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1).view(
        1, 1, seq_len, seq_len
    )


@pytest.mark.parametrize("layer_idx", [0, 2], ids=["rope", "nope"])
def test_attention_mask_mode_matches_causal_single_batch(layer_idx: int) -> None:
    """Mask-mode attention fed a causal additive mask == default is_causal path (B=1)."""
    torch.manual_seed(0)
    config = _tiny_config()
    seq_len = 6

    causal = Attention(config, layer_idx=layer_idx).eval()
    masked = Attention(config, layer_idx=layer_idx, use_attention_mask=True).eval()
    masked.load_state_dict(causal.state_dict())

    x = torch.rand(1, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
        out_causal = causal(x, position_ids)
        out_masked = masked(x, position_ids, attn_mask=_causal_additive_mask(seq_len))

    torch.testing.assert_close(out_masked, out_causal, atol=1e-5, rtol=1e-5)


def test_transformer_block_mask_mode_matches_causal_single_batch() -> None:
    """Mask-mode TransformerBlock fed a causal additive mask == default is_causal path (B=1)."""
    torch.manual_seed(0)
    config = _tiny_config()
    seq_len = 6

    causal = TransformerBlock(config, layer_idx=0).eval()
    masked = TransformerBlock(config, layer_idx=0, use_attention_mask=True).eval()
    masked.load_state_dict(causal.state_dict())

    x = torch.rand(1, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
        out_causal = causal(x, position_ids)
        out_masked = masked(x, position_ids, attn_mask=_causal_additive_mask(seq_len))

    torch.testing.assert_close(out_masked, out_causal, atol=1e-5, rtol=1e-5)


def test_qwen2_model_mask_mode_matches_causal_single_batch() -> None:
    """Mask-mode Qwen2Model (with NoPE layers) fed a causal additive mask == is_causal (B=1)."""
    torch.manual_seed(0)
    config = _tiny_config()
    seq_len = 6

    causal = Qwen2Model(config).eval()
    masked = Qwen2Model(config, use_attention_mask=True).eval()
    masked.load_state_dict(causal.state_dict())

    input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
    position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
        out_causal = causal(input_ids, position_ids)
        out_masked = masked(input_ids, position_ids, attn_mask=_causal_additive_mask(seq_len))

    torch.testing.assert_close(out_masked, out_causal, atol=1e-5, rtol=1e-5)


def test_qwen2_for_causal_lm_mask_mode_matches_causal_single_batch() -> None:
    """End-to-end: mask-mode Qwen2ForCausalLM threads attn_mask == default is_causal (B=1)."""
    torch.manual_seed(0)
    config = _tiny_config()
    seq_len = 6

    causal = Qwen2ForCausalLM(config, model_device="cpu")
    causal.to(torch.float32).eval()
    masked = Qwen2ForCausalLM(config, model_device="cpu", use_attention_mask=True)
    masked.to(torch.float32).eval()
    masked.load_state_dict(causal.state_dict())

    input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
    position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
    kc, vc = KVCache.create_cache_tensors(config, dtype=torch.float32, seq_len=seq_len)
    kc2, vc2 = KVCache.create_cache_tensors(config, dtype=torch.float32, seq_len=seq_len)

    with torch.no_grad():
        out_causal = causal(input_ids, position_ids, kc, vc)
        out_masked = masked(
            input_ids, position_ids, kc2, vc2, attn_mask=_causal_additive_mask(seq_len)
        )

    torch.testing.assert_close(out_masked, out_causal, atol=1e-5, rtol=1e-5)


def test_long_sequence_mask_mode_matches_causal() -> None:
    """Long-context check at tiny dims: T=512 stays finite and close to the causal path."""
    torch.manual_seed(0)
    seq_len = 512
    config = _tiny_config(max_position_embeddings=seq_len)

    causal = Qwen2Model(config).eval()
    masked = Qwen2Model(config, use_attention_mask=True).eval()
    masked.load_state_dict(causal.state_dict())

    input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
    position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
        out_causal = causal(input_ids, position_ids)
        out_masked = masked(input_ids, position_ids, attn_mask=_causal_additive_mask(seq_len))

    assert torch.isfinite(out_masked).all()
    torch.testing.assert_close(out_masked, out_causal, atol=1e-4, rtol=1e-4)


def test_left_padded_batch_matches_unbatched() -> None:
    """Left-padded rows, masked on the padding keys, match each row run alone.

    Row 0 is a full 6-token prompt; row 1 is 4 real tokens left-padded to 6. Real tokens
    take positions 0..3, and the padding keys are masked with a finite floor so the padding
    query rows stay finite. The real rows of the batch must equal the unbatched run.
    """
    torch.manual_seed(0)
    config = _tiny_config()
    seq_len, n_pad = 6, 2
    model = Qwen2Model(config, use_attention_mask=True).eval()

    ids_full = torch.randint(0, config.vocab_size, (1, seq_len))
    ids_short = torch.randint(0, config.vocab_size, (1, seq_len - n_pad))
    padded_short = torch.cat([torch.zeros(1, n_pad, dtype=torch.long), ids_short], dim=1)
    input_ids = torch.cat([ids_full, padded_short])

    pos_full = torch.arange(seq_len, dtype=torch.int32)
    pos_short = torch.cat(
        [torch.zeros(n_pad, dtype=torch.int32), torch.arange(seq_len - n_pad, dtype=torch.int32)]
    )
    position_ids = torch.stack([pos_full, pos_short])

    # Allowed = causal AND not a padding key. Disallowed entries get a finite floor (not -inf),
    # so a padding query row, which has no allowed key, still softmaxes to finite values.
    allowed = (
        torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool)).expand(2, 1, -1, -1).clone()
    )
    allowed[1, :, :, :n_pad] = False
    floor = torch.finfo(torch.float32).min
    mask = torch.zeros(2, 1, seq_len, seq_len).masked_fill(~allowed, floor)

    with torch.no_grad():
        batched = model(input_ids, position_ids, attn_mask=mask)
        alone_full = model(
            ids_full, pos_full.unsqueeze(0), attn_mask=_causal_additive_mask(seq_len)
        )
        alone_short = model(
            ids_short,
            pos_short[n_pad:].unsqueeze(0),
            attn_mask=_causal_additive_mask(seq_len - n_pad),
        )

    assert torch.isfinite(batched).all()
    torch.testing.assert_close(batched[0:1], alone_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched[1, n_pad:], alone_short[0], atol=1e-5, rtol=1e-5)


def test_batched_export_contract_binds_positionally() -> None:
    """The batched reference inputs bind to forward positionally, as a batched SmolLM3 export needs.

    The export converts reference inputs to positional args, so the mask key must be the
    contiguous in-order prefix of forward's parameters, and the traced forward must accept it.
    """
    torch.manual_seed(0)
    config = _tiny_config()
    model = Qwen2ForCausalLM(config, model_device="cpu", use_attention_mask=True).to(torch.float32)
    model.eval()
    spec = TraceSpec(
        max_context_length=32,
        cache_seq_len=16,
        query_len=4,
        offset=4,
        batch_size=2,
        max_batch_size=4,
    )

    reference = model.build_reference_inputs(config, torch.float32, spec)
    model.validate_export_contract(reference, model.build_dynamic_shapes(config, spec))
    args = model.reference_inputs_as_args(reference[MAIN_GRAPH_NAME])

    with torch.no_grad():
        logits = model(*args)
    assert torch.isfinite(logits).all()
