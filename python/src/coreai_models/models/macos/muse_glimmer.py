# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Muse Glimmer text decoder for CoreAI model export.

Meta's 30B on-device agentic model (Apache 2.0). Architecture features:
- Local/Global attention: [S,S,S,G] repeating (39 sliding + 13 full)
- RoPE on local layers only (global layers skip RoPE)
- Extreme GQA: 32Q / 2KV heads
- Gated attention: learned gate_proj on attention output
- Sandwich norm: pre+post norm on both attention and MLP
- qk_scale_factor: custom attention scaling (not 1/sqrt(d))
- output_multiplier: scales final hidden state before lm_head
- Logit softcapping: tanh(logits/cap) * cap

KV cache: split into sliding (ring buffer, fixed size) and global (growing).
Sliding layers use RingKVCache at window_size capacity; global layers use
standard KVCache with dynamic sequence length. A sliding query at position p
attends keys [p - sliding_window + 1, p] (window includes the query), as HF
transformers, llama.cpp and vLLM do.

Sliding attention is guarded by ``prefill_mode``: prefill reads before writing
(concat, correct for any query_len); decode writes first (fast; a multi-token
step is correct only while it stays within the ring, and the Swift engine
refuses steps that would evict).
"""

import json
import os
import re
from typing import Any, ClassVar

import torch
import torch.nn as nn
from typing_extensions import Self, override

from coreai_models._constants import (
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    SLIDING_KEY_CACHE_NAME,
    SLIDING_VALUE_CACHE_NAME,
    VALUE_CACHE_NAME,
)
from coreai_models._hf import checkpoint_quant_method, refuse_import_only_checkpoint
from coreai_models.hub import BackendName, get_backend, resolve_download_id
from coreai_models.models.base import BaseForCausalLM, EagerState, TraceSpec
from coreai_models.primitives.macos.cache import (
    KVCache,
    RingKVCache,
    concat_window_causal_mask,
    linear_window_causal_mask,
    ring_window_causal_mask,
)
from coreai_models.primitives.macos.fractional_q4 import (
    FRACTIONAL_Q4,
    fractional_q4_state_dict,
    is_fractional_q4_key,
    replace_with_fractional_q4,
)
from coreai_models.primitives.macos.mlp import MLP
from coreai_models.primitives.macos.rms_norm import RMSNorm, RMSNormPlusOne
from coreai_models.primitives.macos.rope import RoPE
from coreai_models.primitives.macos.sdpa import SDPA


def _sliding_window_mask(
    prefill_mode: bool,
    query_len: int,
    capacity: int,
    offset: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Pick the sliding-window mask that matches the ring access pattern.

    ``prefill_mode`` picks the matching pair: prefill uses fetch_and_concat +
    concat_window_causal_mask (correct after the ring wraps); decode uses
    update_and_fetch + ring_window_causal_mask (cheaper; a multi-token step is
    correct only while it stays within the ring, which Swift enforces).
    Resolved at trace time.
    """
    if prefill_mode:
        return concat_window_causal_mask(query_len, capacity, offset, window_size, device)
    return ring_window_causal_mask(query_len, capacity, offset, window_size, device)


_SUPPORTED_LAYER_TYPES = frozenset({"sliding_attention", "full_attention"})


def truncate_layer_lists(config, num_layers: int) -> None:
    """Cut a Muse Glimmer text config's per-layer lists to its first ``num_layers`` entries.

    A ``--num-layers`` export sets ``num_hidden_layers`` to ``num_layers``; the per-layer lists
    must follow it, or ``_check_supported_text_config`` refuses the config. A list already no
    longer than ``num_layers`` (or absent) is left alone.
    """
    for name in ("layer_types", "layer_rope_theta"):
        values = getattr(config, name, None)
        if values is not None and len(values) > num_layers:
            setattr(config, name, list(values[:num_layers]))


def _reauthor_text_config(hf_config, max_context_length=None, num_layers=None):
    """The text sub-config of ``hf_config``, with the context and the layer count overridden.

    Mutates and returns the text config. ``num_layers`` also truncates the per-layer lists.
    """
    text_config = hf_config.text_config if hasattr(hf_config, "text_config") else hf_config
    if max_context_length is not None:
        text_config.max_position_embeddings = max_context_length
    if num_layers is not None:
        text_config.num_hidden_layers = num_layers
        truncate_layer_lists(text_config, num_layers)
    return text_config


def _check_supported_text_config(config) -> None:
    """Refuse text-config values this decoder would otherwise ignore.

    The decoder reads ``layer_rope_theta`` per layer (0 is NoPE) and builds bias-free
    projections and a SiLU MLP. It treats every layer that is not ``sliding_attention`` as full
    attention. A config outside that would export without an error and produce wrong logits.
    ``rope_parameters.rope_theta`` is only checked, never read: a layer whose RoPE base
    differs from it is refused rather than silently using the per-layer value.

    Raises:
        ValueError: on an unsupported ``rope_parameters.rope_type``, ``attention_bias``,
            ``hidden_activation`` or layer type; on a ``layer_rope_theta`` that is missing or
            not ``num_hidden_layers`` long; on a 0 (NoPE) entry on a sliding layer or a nonzero
            entry on a full-attention layer (full layers are NoPE in the published checkpoint);
            or on a nonzero layer base that differs from ``rope_parameters.rope_theta``.
    """
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    rope_type = rope_parameters.get("rope_type", "default")
    if rope_type != "default":
        raise ValueError(
            f"Muse Glimmer: rope_parameters.rope_type {rope_type!r} is not supported; "
            "only 'default' RoPE is implemented."
        )
    if getattr(config, "attention_bias", False):
        raise ValueError("Muse Glimmer: attention_bias=True is not supported.")
    activation = getattr(config, "hidden_activation", "silu")
    if activation != "silu":
        raise ValueError(f"Muse Glimmer: hidden_activation {activation!r} is not supported.")
    layer_types = list(config.layer_types[: config.num_hidden_layers])
    if len(layer_types) < config.num_hidden_layers:
        raise ValueError(
            f"Muse Glimmer: layer_types has {len(layer_types)} entries for "
            f"{config.num_hidden_layers} layers."
        )
    unknown = sorted(set(layer_types) - _SUPPORTED_LAYER_TYPES)
    if unknown:
        raise ValueError(
            f"Muse Glimmer: unsupported layer types {unknown}; "
            f"expected {sorted(_SUPPORTED_LAYER_TYPES)}."
        )
    layer_thetas = getattr(config, "layer_rope_theta", None)
    if layer_thetas is None or len(layer_thetas) != config.num_hidden_layers:
        found = "no" if layer_thetas is None else len(layer_thetas)
        raise ValueError(
            f"Muse Glimmer: layer_rope_theta has {found} entries for "
            f"{config.num_hidden_layers} layers."
        )
    rope_theta = rope_parameters.get("rope_theta")
    for layer_idx, (layer_type, theta) in enumerate(zip(layer_types, layer_thetas, strict=True)):
        if layer_type == "sliding_attention" and not theta:
            raise ValueError(
                f"Muse Glimmer: layer {layer_idx} is sliding_attention with layer_rope_theta 0; "
                "only full_attention layers are NoPE."
            )
        if layer_type == "full_attention" and theta:
            raise ValueError(
                f"Muse Glimmer: layer {layer_idx} is full_attention with layer_rope_theta "
                f"{theta}; full_attention layers are NoPE (layer_rope_theta 0)."
            )
        if theta and rope_theta is not None and theta != rope_theta:
            raise ValueError(
                f"Muse Glimmer: layer {layer_idx} RoPE base {theta} differs from "
                f"rope_parameters.rope_theta {rope_theta}; only one base is supported."
            )


class Attention(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cache_slot_idx: int = 0  # set by MuseGlimmerModel.__init__

        dim = config.hidden_size
        self.n_heads = n_heads = config.num_attention_heads
        self.n_kv_heads = n_kv_heads = config.num_key_value_heads
        self.head_dim = head_dim = config.head_dim

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, n_heads * head_dim, bias=False)

        self.qk_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
        self.qk_scale_factor = getattr(config, "qk_scale_factor", 1.0)

        layer_types = config.layer_types
        self.is_sliding = layer_types[layer_idx] == "sliding_attention"

        layer_rope_theta = config.layer_rope_theta
        rope_theta = layer_rope_theta[layer_idx] if layer_rope_theta else 500000.0
        self.has_rope = rope_theta > 0

        if self.is_sliding:
            self.sdpa = SDPA(is_causal=False)
        else:
            self.sdpa = SDPA(is_causal=True)

        if self.has_rope:
            self.rope = RoPE()
            with torch.device("cpu"):
                self._rope_freqs = 1.0 / (
                    rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
                )

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.IntTensor,
        offset: int,
        query_len: int,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        sliding_mask: torch.Tensor | None = None,
        prefill_mode: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        n_heads, n_kv_heads = self.n_heads, self.n_kv_heads
        seq_len = position_ids.shape[-1]
        rope_positions = position_ids.narrow(-1, offset, query_len)

        query = (
            self.qk_norm(
                self.q_proj(x)
                .reshape(batch_size, query_len, n_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
            * self.qk_scale_factor
        )
        key = self.qk_norm(
            self.k_proj(x)
            .reshape(batch_size, query_len, n_kv_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        value = (
            self.v_proj(x)
            .reshape(batch_size, query_len, n_kv_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )

        gate = torch.sigmoid(self.gate_proj(x))

        if self.has_rope:
            freqs = self._rope_freqs.to(device=query.device)
            query = self.rope(query, position_ids=rope_positions, freqs=freqs)
            key = self.rope(key, position_ids=rope_positions, freqs=freqs)

        if self.is_sliding and sliding_kv_cache is not None:
            if prefill_mode:
                # Prefill: read before write (concat) -- writing first would
                # corrupt a multi-token chunk that still needs the evicted history.
                full_key, full_value = sliding_kv_cache.fetch_and_concat(
                    self.cache_slot_idx, key, value
                )
                attn_output = self.sdpa(
                    query=query, key=full_key, value=full_value, attn_mask=sliding_mask
                )
                sliding_kv_cache.update(
                    self.cache_slot_idx, offset, key, value, query_len=query_len
                )
            else:
                # Decode: write first (cheaper). A multi-token step is correct only
                # while offset + query_len <= capacity; Swift refuses evicting steps.
                full_key, full_value = sliding_kv_cache.update_and_fetch(
                    self.cache_slot_idx, offset, key, value, query_len=query_len
                )
                attn_output = self.sdpa(
                    query=query, key=full_key, value=full_value, attn_mask=sliding_mask
                )
        elif not self.is_sliding and global_cache is not None:
            key, value = global_cache.update_and_fetch(
                self.cache_slot_idx, offset, key, value, seq_len=seq_len, query_len=query_len
            )
            attn_output = self.sdpa(query, key, value, attn_mask=attn_mask)
        else:
            attn_output = self.sdpa(query, key, value, attn_mask=attn_mask)

        attn_output = attn_output.permute(0, 2, 1, 3).reshape(
            batch_size, query_len, self.n_heads * self.head_dim
        )

        return self.o_proj(attn_output * gate)


class TransformerBlock(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.self_attn = Attention(config, layer_idx=layer_idx)
        self.mlp = MLP(hidden_size, config.intermediate_size)

        post_eps = getattr(config, "post_norm_eps", config.rms_norm_eps)
        self.input_layernorm = RMSNormPlusOne(hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormPlusOne(hidden_size, eps=post_eps)
        self.pre_feedforward_layernorm = RMSNormPlusOne(hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNormPlusOne(hidden_size, eps=post_eps)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.IntTensor,
        offset: int,
        query_len: int,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        sliding_mask: torch.Tensor | None = None,
        prefill_mode: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r = self.self_attn(
            self.input_layernorm(x),
            position_ids,
            offset,
            query_len,
            global_cache,
            sliding_kv_cache,
            sliding_mask,
            prefill_mode,
            attn_mask=attn_mask,
        )
        r = self.post_attention_layernorm(r)
        h = x + r
        r = self.mlp(self.pre_feedforward_layernorm(h))
        r = self.post_feedforward_layernorm(r)
        return h + r


class MuseGlimmerModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        _check_supported_text_config(config)
        self.config = config
        hidden_size = config.hidden_size
        self.sliding_window = config.sliding_window
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden_size)
        self.output_multiplier = getattr(config, "output_multiplier", 1.0)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

        # Assign dense cache slot indices per pool
        global_idx, sliding_idx = 0, 0
        for layer in self.layers:
            attn = layer.self_attn
            if attn.is_sliding:
                attn.cache_slot_idx = sliding_idx
                sliding_idx += 1
            else:
                attn.cache_slot_idx = global_idx
                global_idx += 1
        self.n_global_layers = global_idx
        self.n_sliding_layers = sliding_idx

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        prefill_mode: bool = False,
    ) -> torch.Tensor:
        query_len = input_ids.shape[-1]
        seq_len = position_ids.shape[-1]
        torch._check_is_size(query_len)
        torch._check_is_size(seq_len)
        offset = seq_len - query_len
        torch._check_is_size(offset)

        h = self.embed_tokens(input_ids)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.config.rms_norm_eps)

        sliding_mask = None
        if sliding_kv_cache is not None:
            sliding_mask = _sliding_window_mask(
                prefill_mode,
                query_len,
                sliding_kv_cache.capacity(),
                offset,
                self.sliding_window,
                input_ids.device,
            )

        for layer in self.layers:
            h = layer(
                h,
                position_ids,
                offset,
                query_len,
                global_cache,
                sliding_kv_cache,
                sliding_mask,
                prefill_mode,
            )
        h = self.norm(h)
        h = h * self.output_multiplier
        return h


def _lm_head_logits(
    lm_head: nn.Linear, softcap: float | None, hidden: torch.Tensor
) -> torch.Tensor:
    """The LM head's logits, softcapped (``tanh(x / cap) * cap``) when ``softcap`` is set."""
    logits: torch.Tensor = lm_head(hidden)
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def _fractional_q4_module_names(num_layers: int) -> list[str]:
    """This model's names for the modules a fractional_q4 checkpoint quantizes: the token
    embedding, the LM head, and every attention (with its gate) and MLP projection."""
    names = ["model.embed_tokens", "lm_head"]
    for i in range(num_layers):
        names += [
            f"model.layers.{i}.self_attn.{p}"
            for p in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
        ]
        names += [f"model.layers.{i}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
    return names


_LAYER_KEY_RE = re.compile(r"model\.layers\.(\d+)\.")


def _normalize_text_keys(state_dict: dict[str, torch.Tensor]) -> None:
    """Name a text decoder's keys ``model.<...>`` (``lm_head.<...>`` is already named), in place.

    A key arrives either as the checkpoint has it (``model.language_model.<...>``) or with the
    loader's ``model.language_model.`` prefix stripped (``layers.<i>.<...>``, ``norm.weight``,
    ``embed_tokens.<...>``). Vision keys are dropped. Idempotent on keys already named.
    """
    prefix = "model.language_model."
    for key in list(state_dict.keys()):
        if key.startswith("model.vision_tower.") or key.startswith("model.vision_"):
            del state_dict[key]
        elif key.startswith(prefix):
            state_dict["model." + key[len(prefix) :]] = state_dict.pop(key)
        elif key.startswith(("layers.", "norm.", "embed_tokens.")):
            state_dict["model." + key] = state_dict.pop(key)


def _convert_fractional_q4(state_dict: dict[str, torch.Tensor], dtype: torch.dtype) -> None:
    """Replace each packed module's weight_packed / weight_scale / weight_offset tensors with its
    Core AI buffers, in place. A dict with no packed tensor is left alone."""
    packed = {key: state_dict.pop(key) for key in list(state_dict) if is_fractional_q4_key(key)}
    if packed:
        state_dict.update(fractional_q4_state_dict(packed, dtype))


def _identity_qk_norm(
    state_dict: dict[str, torch.Tensor], head_dim: int, dtype: torch.dtype
) -> None:
    """Give each layer in ``state_dict`` an identity qk_norm weight, unless it already has one.

    The checkpoint has no qk_norm weights; the norm is an RMSNorm whose weight of ones is a no-op.
    """
    layers = {int(m.group(1)) for key in state_dict if (m := _LAYER_KEY_RE.match(key))}
    for layer_idx in sorted(layers):
        state_dict.setdefault(
            f"model.layers.{layer_idx}.self_attn.qk_norm.weight",
            torch.ones(head_dim, dtype=dtype),
        )


def _read_checkpoint_config(huggingface_model_id_or_path: str, backend: BackendName) -> dict:
    """The checkpoint's top-level ``config.json``. Downloads only that file; a local directory is
    read in place."""
    if os.path.isdir(huggingface_model_id_or_path):
        model_dir = huggingface_model_id_or_path
    else:
        model_dir = get_backend(backend).snapshot(
            resolve_download_id(huggingface_model_id_or_path, backend),
            allow_patterns=["config.json"],
        )
    with open(os.path.join(model_dir, "config.json")) as config_file:
        return json.load(config_file)


def _check_checkpoint_quantization(
    huggingface_model_id_or_path: str, backend: BackendName, checkpoint_quantization: str | None
) -> None:
    """Refuse a checkpoint whose declared ``quantization_config.quant_method`` is not the one the
    loader was asked for.

    Raises:
        ValueError: if the declared and the requested quantization differ.
    """
    declared = checkpoint_quant_method(
        _read_checkpoint_config(huggingface_model_id_or_path, backend)
    )
    if declared != checkpoint_quantization:
        raise ValueError(
            f"{huggingface_model_id_or_path} declares quantization_config.quant_method "
            f"{declared!r}, but the loader was asked for {checkpoint_quantization!r}. A packed "
            "fractional_q4 checkpoint exports with --compression native_quantized, any other "
            "Muse Glimmer checkpoint with a preset that reads float weights."
        )


class MuseGlimmerForCausalLM(BaseForCausalLM):
    _HF_MODEL_CLASS = None

    # Emit a second, prefill-only ``prefill`` entrypoint beside ``main``, sharing one packed copy
    # of each 4-bit weight with it (the stream-weights export, which packs once, is refused).
    exports_prefill_graph = True
    pack_prefill_constants_once = True
    # A flattened module derives ``prefill`` by trimming ``main``, which writes the ring
    # before attending; the ring needs prefill traced on its own (read before write).
    supports_graph_quantization = False
    # Packed checkpoint formats `from_hf_memory_efficient` imports unchanged (`native_quantized`).
    checkpoint_quantizations: ClassVar[tuple[str, ...]] = (FRACTIONAL_Q4,)
    # lm_head sits at the checkpoint root, outside model.language_model. (Its packed form, if the
    # checkpoint has one, is three tensors.)
    _extra_hf_shared_keys = [
        "lm_head.weight",
        "lm_head.weight_packed",
        "lm_head.weight_scale",
        "lm_head.weight_offset",
    ]

    @classmethod
    def _get_reauthored_config(cls, hf_config, max_context_length=None, num_layers=None):
        return _reauthor_text_config(hf_config, max_context_length, num_layers)

    @override
    @classmethod
    def _uncast_checkpoint_key(cls, key: str) -> bool:
        # The packed weights stay as stored; their scales and offsets are read by the same rule.
        return is_fractional_q4_key(key)

    @override
    @classmethod
    def from_hf(
        cls,
        huggingface_model_id_or_path: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        disable_embedding_quantization: bool = False,
        use_attention_mask: bool = False,
        backend: BackendName = "huggingface",
        checkpoint_quantization: str | None = None,
    ) -> Self:
        return cls.from_hf_memory_efficient(
            huggingface_model_id_or_path,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            use_attention_mask=use_attention_mask,
            backend=backend,
            checkpoint_quantization=checkpoint_quantization,
        )

    @override
    @classmethod
    def from_hf_memory_efficient(
        cls,
        huggingface_model_id_or_path: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        hf_config_attr: str | None = "text_config",
        hf_state_dict_prefix: str = "model.language_model.",
        disable_embedding_quantization: bool = False,
        use_attention_mask: bool = False,
        backend: BackendName = "huggingface",
        stream_weights: bool = False,
        checkpoint_quantization: str | None = None,
    ) -> Self:
        """Load the text decoder's weights shard-by-shard, as the base loader does.

        ``checkpoint_quantization`` (``fractional_q4``) imports a packed checkpoint's 4-bit
        weights unchanged instead of reading float weights; it must match the checkpoint's
        ``quantization_config.quant_method``.

        Raises:
            ValueError: if ``use_attention_mask`` is set (this loader never builds the explicit
                additive mask, so it refuses rather than ignores it), or if
                ``checkpoint_quantization`` and the checkpoint disagree.
        """
        if use_attention_mask:
            raise ValueError(f"{cls.__name__} does not support use_attention_mask=True.")
        _check_checkpoint_quantization(
            huggingface_model_id_or_path, backend, checkpoint_quantization
        )
        model = super().from_hf_memory_efficient(
            huggingface_model_id_or_path,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            hf_config_attr=hf_config_attr,
            hf_state_dict_prefix=hf_state_dict_prefix,
            disable_embedding_quantization=disable_embedding_quantization,
            use_attention_mask=use_attention_mask,
            backend=backend,
            stream_weights=stream_weights,
            checkpoint_quantization=checkpoint_quantization,
        )
        meta_buffers = [name for name, buffer in model.named_buffers() if buffer.is_meta]
        if meta_buffers:
            raise RuntimeError(f"Parameters not loaded: {meta_buffers}")
        return model

    @override
    def _prepare_checkpoint_quantization(
        self, checkpoint_quantization: str | None, target_dtype: torch.dtype
    ) -> None:
        if checkpoint_quantization is None:
            return
        if getattr(self.config, "tie_word_embeddings", False):
            raise NotImplementedError("fractional_q4 import of tied embeddings")
        replace_with_fractional_q4(
            self, _fractional_q4_module_names(self.config.num_hidden_layers), target_dtype
        )

    @override
    def _init_model(self, config) -> None:
        self.model = MuseGlimmerModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._softcap = getattr(config, "final_logit_softcapping", None)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        global_k_cache: torch.Tensor,
        global_v_cache: torch.Tensor,
        sliding_k_cache: torch.Tensor,
        sliding_v_cache: torch.Tensor,
    ) -> torch.Tensor | tuple:
        global_cache = KVCache(global_k_cache, global_v_cache)
        sliding_kv_cache = RingKVCache(sliding_k_cache, sliding_v_cache)
        out = self.model(
            input_ids, position_ids, global_cache, sliding_kv_cache, prefill_mode=self.prefill_mode
        )
        if self.prefill_mode:
            return ()
        return self._head(out)

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        """The LM head and the optional logit softcap."""
        return _lm_head_logits(self.lm_head, self._softcap, hidden)

    @classmethod
    def create_cache_tensors(
        cls,
        config,
        dtype: torch.dtype,
        seq_len: int,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zeroed ``(global_k, global_v, sliding_k, sliding_v)`` caches for ``config``.

        The global layers hold ``seq_len`` keys each, the sliding layers their ring of
        ``config.sliding_window``. The layer counts follow the first ``num_hidden_layers``
        entries of ``config.layer_types``, as the model's own layer split does.
        """
        layer_types = config.layer_types[: config.num_hidden_layers]
        n_sliding = sum(1 for t in layer_types if t == "sliding_attention")
        n_global = config.num_hidden_layers - n_sliding
        heads, head_dim = config.num_key_value_heads, config.head_dim
        global_shape = (n_global, 1, heads, seq_len, head_dim)
        ring_shape = (n_sliding, 1, heads, config.sliding_window, head_dim)
        return (
            torch.zeros(global_shape, dtype=dtype, device=device),
            torch.zeros(global_shape, dtype=dtype, device=device),
            torch.zeros(ring_shape, dtype=dtype, device=device),
            torch.zeros(ring_shape, dtype=dtype, device=device),
        )

    @override
    def new_eager_state(
        self, *, dtype: torch.dtype, device: torch.device | str, max_seq_len: int | None = None
    ) -> EagerState:
        """Global caches for ``max_seq_len`` tokens (default: the context) and the sliding ring."""
        seq_len = max_seq_len or self.config.max_position_embeddings
        return EagerState(self.create_cache_tensors(self.config, dtype, seq_len, device))

    @override
    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def eager_step(self, input_ids: torch.Tensor, state: EagerState) -> torch.Tensor:
        """Logits ``[1, query_len, vocab]`` for ``input_ids``, advancing ``state`` past them.

        ``main`` writes the ring before it attends, so a step with more tokens than the ring has
        left would evict history the step still reads. This runs the read-before-write
        (``prefill``) path instead, one chunk per ring segment, and applies the head itself.
        """
        global_cache = KVCache(*state.tensors[:2])
        ring = RingKVCache(*state.tensors[2:])
        capacity = ring.capacity()
        logits = []
        start, end = 0, input_ids.shape[1]
        while start < end:
            offset = state.offset + start
            stop = start + min(end - start, capacity - offset % capacity)
            position_ids = torch.arange(
                offset + stop - start, dtype=torch.int32, device=input_ids.device
            ).unsqueeze(0)
            hidden = self.model(
                input_ids[:, start:stop], position_ids, global_cache, ring, prefill_mode=True
            )
            logits.append(self._head(hidden))
            start = stop
        state.offset += end
        return torch.cat(logits, dim=1).reshape(1, end, -1)

    @classmethod
    @override
    def export_state_names(cls) -> dict[str, tuple[str, ...]]:
        return {
            MAIN_GRAPH_NAME: (
                KEY_CACHE_NAME,
                VALUE_CACHE_NAME,
                SLIDING_KEY_CACHE_NAME,
                SLIDING_VALUE_CACHE_NAME,
            )
        }

    @classmethod
    def export_state_classification(cls) -> dict[str, str]:
        return {
            KEY_CACHE_NAME: "kv_cache",
            VALUE_CACHE_NAME: "kv_cache",
            SLIDING_KEY_CACHE_NAME: "sliding_kv_cache",
            SLIDING_VALUE_CACHE_NAME: "sliding_kv_cache",
        }

    # ------------------------------------------------------------------
    # Export contract: 4-state hybrid (global dynamic + sliding static)
    # ------------------------------------------------------------------

    @override
    def build_reference_inputs(
        self,
        config,
        target_dtype: torch.dtype,
        spec: TraceSpec,
    ) -> dict[str, dict[str, Any]]:
        """Reference tensors for the 4-state SWA export.

        Global caches are dynamic at ``spec.cache_seq_len`` (grow up to context).
        Sliding caches are STATIC at ``config.sliding_window`` -- they never grow.
        """
        input_ids = torch.randint(1, config.vocab_size, (1, spec.query_len), dtype=torch.int32)
        position_ids = torch.arange(spec.query_len + spec.offset, dtype=torch.int32).unsqueeze(0)
        global_k_cache, global_v_cache, sliding_k_cache, sliding_v_cache = (
            self.create_cache_tensors(config, target_dtype, spec.cache_seq_len)
        )

        return {
            MAIN_GRAPH_NAME: {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "global_k_cache": global_k_cache,
                "global_v_cache": global_v_cache,
                "sliding_k_cache": sliding_k_cache,
                "sliding_v_cache": sliding_v_cache,
            }
        }

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, Any]:
        """Dynamic shapes for the 4-state SWA export.

        Global caches have a dynamic seq dim (like standard KV cache).
        Sliding caches are pinned to ``config.sliding_window`` (no dynamic dim).
        """
        max_ctx = spec.max_context_length
        seq_dim = KVCache.seq_len_dim()

        shapes: dict[str, Any] = {
            "input_ids": {1: torch.export.Dim("seq_ids", max=max_ctx - 2)},
            "position_ids": {1: torch.export.Dim("seq_pos", min=spec.query_len, max=max_ctx - 1)},
        }

        if spec.caches_are_static:
            shapes["global_k_cache"] = None
            shapes["global_v_cache"] = None
        else:
            shapes["global_k_cache"] = {
                seq_dim: torch.export.Dim("gk_seq_len", min=spec.cache_seq_len, max=max_ctx)
            }
            shapes["global_v_cache"] = {
                seq_dim: torch.export.Dim("gv_seq_len", min=spec.cache_seq_len, max=max_ctx)
            }

        # Sliding caches are static — pinned at window_size
        shapes["sliding_k_cache"] = None
        shapes["sliding_v_cache"] = None

        return {MAIN_GRAPH_NAME: shapes}

    @override
    def _mutate_shared_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        # Names the shared keys and imports their packed form, before the loader writes them.
        _normalize_text_keys(state_dict)
        _convert_fractional_q4(state_dict, self.model.norm.weight.dtype)

    @override
    def _mutate_state_dict(self: Self, state_dict: dict[str, torch.Tensor]) -> None:
        # Called per layer (`layers.<i>.*`, prefix stripped) and with a full state dict.
        dtype = self.model.norm.weight.dtype
        self._mutate_shared_state_dict(state_dict)
        _identity_qk_norm(state_dict, self.config.head_dim, dtype)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Every load path lands here. Normalizes a copy, leaving the caller's dict as it was.
        state_dict = dict(state_dict)
        self._mutate_shared_state_dict(state_dict)
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if getattr(self.config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight
        return result


# ---------------------------------------------------------------------------
# DFlash speculative decoding: fused target + drafter encoder
# ---------------------------------------------------------------------------

# Output of every 12th layer in the 52-layer target.
_DEFAULT_TARGET_LAYER_IDS: list[int] = [1, 13, 25, 37, 49]


class MuseGlimmerModelWithDrafter(MuseGlimmerModel):
    """Backbone that also returns hidden states at selected layers.

    The forward signature returns a *tuple*
    ``(final_hidden, extracted_hidden_states)`` where the second element
    is a list of ``[1, query_len, hidden_size]`` tensors, one per tap layer.
    """

    def __init__(self, config, target_layer_ids: list[int] | None = None) -> None:
        super().__init__(config)
        self.target_layer_ids: list[int] = (
            target_layer_ids
            if target_layer_ids is not None
            else list(getattr(config, "target_layer_ids", _DEFAULT_TARGET_LAYER_IDS))
        )
        self._tap_set = frozenset(self.target_layer_ids)

    # NOTE: keep forward logic in sync with MuseGlimmerModel.forward.
    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        global_cache: KVCache | None = None,
        sliding_cache: RingKVCache | None = None,
        prefill_mode: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        query_len = input_ids.shape[-1]
        seq_len = position_ids.shape[-1]
        torch._check_is_size(query_len)
        torch._check_is_size(seq_len)
        offset = seq_len - query_len
        torch._check_is_size(offset)

        h = self.embed_tokens(input_ids)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.config.rms_norm_eps)

        sliding_mask = None
        if sliding_cache is not None:
            sliding_mask = _sliding_window_mask(
                prefill_mode,
                query_len,
                sliding_cache.capacity(),
                offset,
                self.sliding_window,
                input_ids.device,
            )

        extracted: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            h = layer(
                h,
                position_ids,
                offset,
                query_len,
                global_cache,
                sliding_cache,
                sliding_mask,
                prefill_mode,
            )
            if idx in self._tap_set:
                extracted.append(h)

        h = self.norm(h)
        if self.output_multiplier != 1.0:
            h = h * self.output_multiplier
        return h, extracted


class MuseGlimmerForCausalLMWithDrafter(MuseGlimmerForCausalLM):
    """Fused target + drafter encoder: produces ``(logits, drafter_features)``.

    The drafter encoder is a simple linear projection + RMSNorm:
        features = encoder_norm(encoder_fc(cat(h_layer1, h_layer13, ...)))
    """

    # The fused DFlash encoder has no packed weights: the fractional_q4 import is target-only.
    checkpoint_quantizations = ()

    @override
    def _init_model(self, config) -> None:
        super()._init_model(config)
        target_layer_ids = list(getattr(config, "target_layer_ids", _DEFAULT_TARGET_LAYER_IDS))
        self.model = MuseGlimmerModelWithDrafter(config, target_layer_ids=target_layer_ids)

        encoder_in = len(target_layer_ids) * config.hidden_size
        encoder_out = getattr(config, "drafter_hidden_size", config.hidden_size)
        self.encoder_fc = nn.Linear(encoder_in, encoder_out, bias=False)
        self.encoder_norm = RMSNorm(encoder_out, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        global_k_cache: torch.Tensor,
        global_v_cache: torch.Tensor,
        sliding_k_cache: torch.Tensor,
        sliding_v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_cache = KVCache(global_k_cache, global_v_cache)
        sliding_cache = RingKVCache(sliding_k_cache, sliding_v_cache)
        hidden, extracted = self.model(
            input_ids, position_ids, global_cache, sliding_cache, prefill_mode=self.prefill_mode
        )

        logits = _lm_head_logits(self.lm_head, self._softcap, hidden)

        fused = self.encoder_fc(torch.cat(extracted, dim=-1))
        drafter_features = self.encoder_norm(fused)

        return logits, drafter_features

    @override
    def eager_step(self, input_ids: torch.Tensor, state: EagerState) -> torch.Tensor:
        # ``self.model`` returns ``(hidden, extracted)`` here, which the inherited step cannot
        # head; score the target with ``MuseGlimmerForCausalLM`` instead.
        raise NotImplementedError(
            f"{type(self).__name__} returns (logits, drafter_features) and has no eager_step; "
            "score the target with MuseGlimmerForCausalLM."
        )

    @override
    @classmethod
    def export_output_names(cls) -> dict[str, tuple[str, ...]]:
        return {MAIN_GRAPH_NAME: ("logits", "drafter_features")}

    @override
    def _mutate_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        super()._mutate_state_dict(state_dict)
        encoder_renames = {
            "encoder.fc.weight": "encoder_fc.weight",
            "encoder.output_norm_enc.weight": "encoder_norm.weight",
        }
        for old_key, new_key in encoder_renames.items():
            if old_key in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)


# ---------------------------------------------------------------------------
# Embeddings variant (takes inputs_embeds instead of input_ids)
# ---------------------------------------------------------------------------


class MuseGlimmerModelEmbeddings(nn.Module):
    """Variant of MuseGlimmerModel that accepts pre-computed embeddings.

    Skips ``embed_tokens`` and the weight-less RMSNorm on embeddings — the VLM
    pipeline pre-computes embeddings with scatter-merged vision features.
    """

    def __init__(self, config) -> None:
        super().__init__()
        _check_supported_text_config(config)
        self.config = config
        hidden_size = config.hidden_size
        self.sliding_window = config.sliding_window
        self.output_multiplier = getattr(config, "output_multiplier", 1.0)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

        # This variant keeps every layer's K/V in one linear cache, so the ring path is off. A
        # sliding layer still reads the cache as a full layer, but its window is an explicit
        # boolean mask (built in forward) rather than SDPA's window_size, which the bundled
        # runtime cannot lower. The mask keeps a sliding layer to the last `sliding_window`
        # keys, the query included (q - k < window), as the ring masks, HF transformers,
        # llama.cpp and vLLM do.
        self._sliding_layers = frozenset(
            idx for idx, layer in enumerate(self.layers) if layer.self_attn.is_sliding
        )
        for idx, layer in enumerate(self.layers):
            attention = layer.self_attn
            attention.cache_slot_idx = idx
            attention.is_sliding = False

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.IntTensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        query_len = inputs_embeds.shape[-2]
        seq_len = position_ids.shape[-1]
        torch._check_is_size(query_len)
        torch._check_is_size(seq_len)
        offset = seq_len - query_len
        torch._check_is_size(offset)

        # Keys are the cache prefix 0..seq_len-1 (the linear cache's populated length).
        window_mask = linear_window_causal_mask(
            query_len, seq_len, offset, self.sliding_window, inputs_embeds.device
        )
        h = inputs_embeds
        for idx, layer in enumerate(self.layers):
            attn_mask = window_mask if idx in self._sliding_layers else None
            h = layer(h, position_ids, offset, query_len, cache, attn_mask=attn_mask)
        h = self.norm(h)
        h = h * self.output_multiplier
        return h


class MuseGlimmerForCausalLMEmbeddings(BaseForCausalLM):
    """Engine-compatible Muse Glimmer text decoder (inputs_embeds variant).

    forward(inputs_embeds, position_ids, k_cache, v_cache) -> logits
    """

    _HF_MODEL_CLASS = None
    # lm_head sits at the checkpoint root, outside model.language_model.
    _extra_hf_shared_keys = ["lm_head.weight"]

    @classmethod
    @override
    def _get_reauthored_config(cls, hf_config, max_context_length=None, num_layers=None):
        return _reauthor_text_config(hf_config, max_context_length, num_layers)

    @override
    @classmethod
    def from_hf(
        cls,
        huggingface_model_id_or_path: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        disable_embedding_quantization: bool = False,
        backend: BackendName = "huggingface",
    ) -> Self:
        return cls.from_hf_memory_efficient(
            huggingface_model_id_or_path,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
            backend=backend,
        )

    @override
    @classmethod
    def from_hf_memory_efficient(
        cls,
        huggingface_model_id_or_path: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        hf_config_attr: str | None = "text_config",
        hf_state_dict_prefix: str = "model.language_model.",
        disable_embedding_quantization: bool = False,
        use_attention_mask: bool = False,
        backend: BackendName = "huggingface",
        stream_weights: bool = False,
        checkpoint_quantization: str | None = None,
    ) -> Self:
        """Load the text decoder as :meth:`BaseForCausalLM.from_hf_memory_efficient` does, then drop
        ``embed_tokens``: the VLM pipeline embeds the tokens itself.

        Raises:
            ValueError: if ``use_attention_mask`` or ``checkpoint_quantization`` is set (this
                variant builds no explicit mask and reads float weights only), or if the
                checkpoint declares packed weights.
        """
        if use_attention_mask:
            raise ValueError(f"{cls.__name__} does not support use_attention_mask=True.")
        if checkpoint_quantization is not None:
            raise ValueError(
                f"{cls.__name__} reads float weights only; got checkpoint_quantization="
                f"{checkpoint_quantization!r}."
            )
        refuse_import_only_checkpoint(
            _read_checkpoint_config(huggingface_model_id_or_path, backend),
            f"{cls.__name__} (the VLM text decoder)",
        )
        return super().from_hf_memory_efficient(
            huggingface_model_id_or_path,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            hf_config_attr=hf_config_attr,
            hf_state_dict_prefix=hf_state_dict_prefix,
            disable_embedding_quantization=disable_embedding_quantization,
            backend=backend,
            stream_weights=stream_weights,
        )

    @override
    def _init_model(self, config) -> None:
        self.model = MuseGlimmerModelEmbeddings(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._softcap = getattr(config, "final_logit_softcapping", None)

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.IntTensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        cache = KVCache(k_cache, v_cache)
        out = self.model(inputs_embeds, position_ids, cache)
        return _lm_head_logits(self.lm_head, self._softcap, out)

    @override
    def build_reference_inputs(
        self, config, target_dtype, spec
    ) -> dict[str, dict[str, torch.Tensor]]:
        from coreai_models._constants import MAIN_GRAPH_NAME

        hidden = config.hidden_size
        n_layers = config.num_hidden_layers
        n_kv = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", hidden // config.num_attention_heads)
        max_ctx = getattr(spec, "cache_seq_len", config.max_position_embeddings)
        qlen = getattr(spec, "query_len", 64)
        offset = getattr(spec, "offset", 64)

        return {
            MAIN_GRAPH_NAME: {
                "inputs_embeds": torch.randn(1, qlen, hidden, dtype=target_dtype),
                "position_ids": torch.arange(qlen + offset, dtype=torch.int32).unsqueeze(0),
                "k_cache": torch.zeros(n_layers, 1, n_kv, max_ctx, head_dim, dtype=target_dtype),
                "v_cache": torch.zeros(n_layers, 1, n_kv, max_ctx, head_dim, dtype=target_dtype),
            }
        }

    @override
    def build_dynamic_shapes(self, config, spec) -> dict[str, dict[str, Any]]:
        from coreai_models._constants import MAIN_GRAPH_NAME

        max_ctx = getattr(spec, "cache_seq_len", config.max_position_embeddings)
        qlen = getattr(spec, "query_len", 64)
        return {
            MAIN_GRAPH_NAME: {
                "inputs_embeds": {1: torch.export.Dim("query_len", max=max_ctx - 2)},
                "position_ids": {1: torch.export.Dim("seq_pos", min=qlen, max=max_ctx - 1)},
                "k_cache": None,
                "v_cache": None,
            }
        }

    @override
    def _mutate_shared_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        _normalize_text_keys(state_dict)
        # Drop embed_tokens or promote to lm_head.weight for tied embeddings
        for k in list(state_dict.keys()):
            if "embed_tokens" in k:
                if getattr(self.config, "tie_word_embeddings", False):
                    state_dict["lm_head.weight"] = state_dict.pop(k)
                else:
                    del state_dict[k]

    @override
    def _mutate_state_dict(self: Self, state_dict: dict[str, torch.Tensor]) -> None:
        self._mutate_shared_state_dict(state_dict)
        _identity_qk_norm(state_dict, self.config.head_dim, self.model.norm.weight.dtype)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Normalizes a copy, leaving the caller's dict as it was.
        state_dict = dict(state_dict)
        self._mutate_shared_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
