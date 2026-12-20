# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""The model side: which bundle, export it when missing, describe it, and check it fits."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .paths import EXPORTS, REPO
from .util import log, output, read_json

MODEL_BUNDLE_SWIFT = REPO / "swift/Sources/CoreAIShared/Bundle/ModelBundle.swift"


@dataclass(frozen=True)
class ModelRequest:
    """What the user asked for: a registry name plus the export options that shape the bundle."""

    model: str
    context: int | None = None  # --max-context-length
    batch: int = 1  # >1: batched lane (--attention-mask batched --dynamic-batch-size N)
    bundle: Path | None = None  # an existing bundle instead of exports/<name>

    @property
    def name(self) -> str:
        """Folder name under exports/: the options are part of it, so variants do not collide."""
        parts = [self.model]
        if self.context:
            parts.append(
                f"ctx{self.context // 1024}k" if self.context % 1024 == 0 else f"ctx{self.context}"
            )
        if self.batch > 1:
            parts.append(f"b{self.batch}")
        return "-".join(parts)

    @property
    def path(self) -> Path:
        return self.bundle or EXPORTS / self.name

    def export_command(self) -> list[str]:
        cmd = ["uv", "run", "--frozen", "coreai.llm.export", self.model, "--output-name", self.name]
        if self.context:
            cmd += ["--max-context-length", str(self.context)]
        if self.batch > 1:
            cmd += ["--attention-mask", "batched", "--dynamic-batch-size", str(self.batch)]
        return cmd


def ensure_export(req: ModelRequest) -> Path:
    """Return the bundle folder, exporting it first when it is not there."""
    path = req.path
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path
    if (path / "metadata.json").exists():
        log(f"Model already exists under {shown}, skipping export")
        return path
    if req.bundle is not None:
        sys.exit(f"{req.bundle} has no metadata.json")
    cmd = req.export_command()
    if path.exists():
        # metadata.json is written last, so its absence means an export that did not finish.
        log(f"{shown} is incomplete (an interrupted export?): exporting it again")
        cmd.append("--overwrite")
    else:
        log(f"Exporting {req.model} to {shown}")
    # The export runs in the repo's workspace environment, not this project's.
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    if subprocess.run(cmd, cwd=REPO, env=env).returncode != 0:
        sys.exit(f"The export failed (see above): {shlex.join(cmd)}")
    return path


# ---- description ---------------------------------------------------------------------------


def hf_config(hf_id: str) -> dict:
    """config.json from the Hugging Face cache (the export downloaded it); {} when absent."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshots = home / "hub" / f"models--{hf_id.replace('/', '--')}" / "snapshots"
    configs = sorted(snapshots.glob("*/config.json"), key=lambda p: p.stat().st_mtime)
    if not configs:
        return {}
    config = read_json(configs[-1])
    return config.get("text_config", config)


def param_label(hf_id: str) -> str:
    """'Qwen/Qwen3.6-35B-A3B' -> '35B (3B active)', 'Mixtral-8x7B' -> '8x7B'; '' when unknown."""
    match = re.search(
        r"((?:\d+x)?\d+(?:\.\d+)?)B(?:-A(\d+(?:\.\d+)?)B)?", hf_id.split("/")[-1], re.IGNORECASE
    )
    if not match:
        return ""
    total, active = match.groups()
    return f"{total}B ({active}B active)" if active else f"{total}B"


def bundle_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


@dataclass
class ModelInfo:
    """What the stats pane shows about the bundle; architecture fields stay 0 without a config."""

    name: str
    hf_id: str = ""
    params: str = ""
    compression: str = "none"
    disk_bytes: int = 0
    metadata_version: str = ""
    context: int = 0
    batch: int = 1
    drafter: bool = False
    prefill_graph: bool = False
    layers: int = 0
    attention_layers: int = 0
    kv_heads: int = 0
    head_dim: int = 0

    def kv_cache_bytes(self, context: int | None = None, bytes_per_value: int = 2) -> int:
        """K and V of every attention layer at `context` tokens and the full batch, bf16 default.
        Linear-attention (gated delta net) layers keep a fixed-size state and are not counted."""
        tokens = context or self.context
        per_token = 2 * self.attention_layers * self.kv_heads * self.head_dim * bytes_per_value
        return per_token * tokens * self.batch

    def to_dict(self) -> dict:
        return asdict(self)


def describe(name: str, path: Path) -> ModelInfo:
    """Read the bundle's metadata.json and, when cached, the model's Hugging Face config."""
    meta = read_json(path / "metadata.json")
    language = meta.get("language", {})
    hf_id = meta.get("source", {}).get("hf_model_id") or language.get("tokenizer", "")
    info = ModelInfo(
        name=name,
        hf_id=hf_id,
        params=param_label(hf_id),
        compression=meta.get("compression") or "none",
        disk_bytes=bundle_bytes(path),
        metadata_version=str(meta.get("metadata_version", "")),
        context=int(language.get("max_context_length") or 0),
        batch=int(language.get("max_batch_size") or 1),
        drafter="drafter" in meta.get("assets", {}),
        prefill_graph="prefill" in language.get("function_map", {}),
    )
    config = hf_config(hf_id) if hf_id else {}
    if config:
        info.layers = int(config.get("num_hidden_layers", 0))
        layer_types = config.get("layer_types") or []
        info.attention_layers = (
            sum(t == "full_attention" for t in layer_types) if layer_types else info.layers
        )
        heads = int(config.get("num_attention_heads", 0))
        info.kv_heads = int(config.get("num_key_value_heads", heads))
        info.head_dim = int(
            config.get("head_dim") or (config.get("hidden_size", 0) // max(heads, 1))
        )
    return info


def chat_template(bundle: Path) -> str | None:
    """The bundle's chat template (tokenizer/chat_template.jinja, else tokenizer_config.json's
    chat_template); None when the bundle has neither. None also when the tokenizer is not embedded
    and llm-server reads the template from the Hub: the reasoning check then says nothing."""
    folder = bundle / "tokenizer"
    jinja = folder / "chat_template.jinja"
    if jinja.is_file():
        return jinja.read_text(errors="replace")
    template = read_json(folder / "tokenizer_config.json").get("chat_template")
    if isinstance(template, list):  # named templates: [{"name": ..., "template": ...}]
        return "\n".join(
            t["template"]
            for t in template
            if isinstance(t, dict) and isinstance(t.get("template"), str)
        )
    return template if isinstance(template, str) else None


# ---- checks before serving -----------------------------------------------------------------


# A Swift // comment, or a string literal (kept, so a "//" inside one is not taken for a comment).
_SWIFT_COMMENT_OR_STRING = re.compile(r'("(?:[^"\\\n]|\\.)*")|//[^\n]*')


def supported_metadata_versions(source: Path = MODEL_BUNDLE_SWIFT) -> list[str]:
    """Read from the Swift source, so this cannot drift from the runtime. An entry may be a string
    literal or a constant declared in the same file (`static let x = "0.4"`, typed or not). An
    entry this cannot read, a constant declared twice with different values, or a file that cannot
    be read gives [], which turns the check off (preflight says so) rather than refusing on a guess.
    """
    try:
        text = source.read_text()
    except OSError:
        return []
    text = _SWIFT_COMMENT_OR_STRING.sub(lambda m: m.group(1) or "", text)
    match = re.search(r"\bsupportedMetadataVersions\s*(?::[^=\n]+)?=\s*\[([^\]]*)\]", text)
    if not match:
        return []
    versions = []
    for item in (part.strip() for part in match.group(1).split(",")):
        if not item:
            continue
        item = re.sub(r"^(?:Self|ModelBundle)\.", "", item)
        if quoted := re.fullmatch(r'"([^"]+)"', item):
            versions.append(quoted.group(1))
            continue
        if not re.fullmatch(r"\w+", item):
            return []
        values = {
            value.group(1)
            for value in re.finditer(
                rf'\b(?:let|var)\s+{re.escape(item)}\s*(?::\s*String\s*)?=\s*"([^"]+)"', text
            )
        }
        if len(values) != 1:
            return []
        versions.append(values.pop())
    return versions


def physical_memory() -> int:
    return int(output(["sysctl", "-n", "hw.memsize"]))


def gpu_working_set(memory: int) -> int:
    """macOS's GPU working-set limit: iogpu.wired_limit_mb when set, else about 75% of memory."""
    try:
        limit_mb = int(output(["sysctl", "-n", "iogpu.wired_limit_mb"]))
    except (subprocess.CalledProcessError, ValueError):
        limit_mb = 0
    return limit_mb << 20 if limit_mb > 0 else memory * 3 // 4


@dataclass(frozen=True)
class Preflight:
    errors: list[str]
    warnings: list[str]
    estimate_bytes: int
    limit_bytes: int


def preflight(info: ModelInfo, memory: int | None = None) -> Preflight:
    """Errors stop the app (the runtime cannot read the bundle); warnings are printed and shown.

    The memory estimate is a rough start-up guard on purpose: once llm-server runs, the stats pane
    shows its own Metal allocation, recommended working set and KV estimate (`/ready`).
    """
    errors, warnings = [], []
    supported = supported_metadata_versions()
    if not supported:
        warnings.append(
            "could not read the supported metadata versions from ModelBundle.swift; "
            "the metadata version check is off"
        )
    elif info.metadata_version not in supported:
        errors.append(
            f"metadata version {info.metadata_version} is not one the runtime reads "
            f"({', '.join(supported)}); the bundle exports but cannot be served yet"
        )
    memory = memory or physical_memory()
    limit = gpu_working_set(memory)
    estimate = info.disk_bytes + info.kv_cache_bytes()
    if estimate > limit:
        warnings.append(
            f"weights + KV cache at {info.context:,} tokens x {info.batch} ≈ "
            f"{estimate / 2**30:.1f} GiB, over the GPU working set (≈ {limit / 2**30:.1f} GiB): "
            "use a smaller --context or --batch"
        )
    return Preflight(errors, warnings, estimate, limit)
