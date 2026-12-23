# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import glob
from pathlib import Path
from typing import Any

import safetensors
import torch

from coreai_models.hub import BackendName, get_backend, resolve_download_id


def load_named_tensors_from_weight_files(
    huggingface_model_id: str,
    backend: BackendName = "huggingface",
) -> dict[str, torch.Tensor]:
    """Load all named tensors from a local checkpoint directory or a hub model id.

    A local directory is read in place with no hub call. A hub id is downloaded
    through the selected backend; the hub manages local cache, so it will not
    re-download if already cached. With the default backend this keeps the
    original ``huggingface_hub.snapshot_download`` call (via ``HuggingFaceBackend``).
    """
    allow_patterns = [
        "*.json",
        "model*.safetensors",
        "*.py",
        "tokenizer.model",
        "*.tiktoken",
        "tiktoken.model",
        "*.txt",
        "*.jsonl",
        "*.jinja",
    ]
    model_path = Path(huggingface_model_id)
    if not model_path.is_dir():
        download_id = resolve_download_id(huggingface_model_id, backend)
        model_path = Path(get_backend(backend).snapshot(download_id, allow_patterns=allow_patterns))
    weight_files = glob.glob(str(model_path / "model*.safetensors"))
    state_dict: dict[str, torch.Tensor] = {}
    for weight_file in weight_files:
        with safetensors.safe_open(weight_file, framework="pt") as safe_open:
            for key in safe_open.keys():  # noqa: SIM118
                if key in state_dict:
                    message = "not yet support tensors sharded across multiple files"
                    raise NotImplementedError(message)
                state_dict[key] = safe_open.get_tensor(key)
    return state_dict


def resolve_rope_theta(config: Any, default: float | None = None) -> float | None:
    """Locate RoPE theta across HuggingFace transformers versions.

    Transformers ≥ 4.x moved `config.rope_theta` into `config.rope_parameters`
    (and mirrored in `config.rope_scaling`). This helper checks the legacy
    attribute first, then the new dicts, and falls back to `default` if none
    is found. Callers that need to know whether RoPE scaling is in effect
    should use `is_default_rope_scaling()`.
    """
    theta = getattr(config, "rope_theta", None)
    if theta is not None:
        return theta
    params = getattr(config, "rope_parameters", None)
    if isinstance(params, dict) and "rope_theta" in params:
        return params["rope_theta"]
    scaling = getattr(config, "rope_scaling", None)
    if isinstance(scaling, dict) and "rope_theta" in scaling:
        return scaling["rope_theta"]
    return default


def is_default_rope_scaling(config: Any) -> bool:
    """Return True if the config has no non-trivial RoPE scaling.

    Newer HuggingFace configs always populate `rope_scaling` with
    `{"rope_type": "default", ...}` even when no scaling is in effect. This
    helper lets callers guard against *actual* scaling (linear, yarn, …)
    without tripping on the benign default-shaped dict.
    """
    scaling = getattr(config, "rope_scaling", None)
    if scaling is None:
        return True
    return isinstance(scaling, dict) and scaling.get("rope_type", "default") == "default"
