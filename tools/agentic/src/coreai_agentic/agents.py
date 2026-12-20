# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""pi: its model config, and starting it once the server answers."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .model import ModelInfo
from .paths import AGENT_DIR, PI_BIN, PROVIDER
from .server import wait_ready
from .session import finish
from .util import read_json, write_json

DEFAULT_MAX_REPLY = 16384

# pi caps a reply at the room the context has left after the prompt and a safety margin of at
# least 4,096 tokens. Its first prompt (system prompt and tools) is about 3.3K tokens, so a window
# under 32K leaves replies too little room.
PI_MIN_CONTEXT = 32768

# Models whose reasoning, with pi's tools in the request, does not give short replies. With
# reasoning on, SmolLM3-3B often answered a greeting with an unprompted tool call or with reasoning
# that ran into the reply cap; with reasoning off its replies stayed short. Add a model only after
# the same check.
THINKING_OFF_WITH_TOOLS = ("smollm3",)

# Known limits on main for pi's coding loop, matched on the registry name or the Hugging Face id.
# Each names its issue or pull request: remove an entry when its fix is on main.
KNOWN_ISSUES = (
    (("muse-glimmer",), "Muse Glimmer: its template ignores enable_thinking (its switch is "
     "reasoning_strength, #644), and llm-server keeps no prefix for its sliding-window layers, so "
     "every turn prefills the whole conversation"),
    (("smollm3",), "SmolLM3: its template leaves earlier tool calls out of the prompt, so pi's "
     "tool loops can repeat the same call (fix not on main yet)"),
    (("gemma4", "gemma-4"), "Gemma 4: tool calls and the reasoning channel are parsed only with "
     "#648 and #649, not merged yet"),
)  # fmt: skip


def known_issues(model: str, hf_id: str) -> list[str]:
    """KNOWN_ISSUES entries for this model."""
    haystack = f"{model} {hf_id}".lower().replace("_", "-")
    return [text for keys, text in KNOWN_ISSUES if any(k in haystack for k in keys)]


def serve_without_thinking(name: str, mode: str, choice: str) -> bool:
    """Whether llm-server runs with reasoning off. `choice` is --thinking: on and off are forced.
    auto turns reasoning off only for pi (it always sends tools) on a model in the table above."""
    if choice == "on":
        return False
    if choice == "off":
        return True
    lowered = name.lower()
    return mode == "pi" and any(key in lowered for key in THINKING_OFF_WITH_TOOLS)


def thinking_warning(no_thinking: bool, template: str | None) -> str | None:
    """llm-server turns reasoning off only through the template's enable_thinking (#650): say so
    when the template never reads it."""
    if no_thinking and template is not None and "enable_thinking" not in template:
        return (
            "reasoning stays as the model's template decides: llm-server turns it off only "
            "through enable_thinking, which this template does not read"
        )
    return None


def default_context(mode: str, context: int | None, bundle: Path | None) -> int | None:
    """The export context when --context is not given: pi needs PI_MIN_CONTEXT. A given bundle
    keeps its own context, and so does a preset for the other modes."""
    if mode == "pi" and context is None and bundle is None:
        return PI_MIN_CONTEXT
    return context


def pi_context_error(context: int) -> str | None:
    """Why pi cannot run with a bundle of this context, or None. 0 means the bundle does not say."""
    if not context or context >= PI_MIN_CONTEXT:
        return None
    return (
        f"pi needs a context of {PI_MIN_CONTEXT:,} tokens or more: its first prompt takes about "
        "3.3K, and pi keeps room for the reply out of what is left. "
        f"The context here is {context:,} tokens. Fix: pass --context {PI_MIN_CONTEXT}, "
        "or --bundle with a bundle exported with a larger context."
    )


def reply_limit(info: ModelInfo, max_reply: int = DEFAULT_MAX_REPLY) -> int:
    """Tokens one reply may use: `max_reply`, never more than the context; 0 means the context.
    A cap matters for small models, which can loop until it stops them; a longer answer is
    continued by asking ("continue")."""
    context = info.context or 8192
    return context if max_reply <= 0 else min(max_reply, context)


def model_entry(name: str, info: ModelInfo, max_reply: int = DEFAULT_MAX_REPLY) -> dict:
    """pi's view of the model. A reply that stops below `maxTokens` hit the end of the context;
    pi recovers from that by compacting the conversation and retrying."""
    context = info.context or 8192
    return {
        "id": name,
        "name": name,
        "input": ["text"],
        "reasoning": False,
        "contextWindow": context,
        "maxTokens": reply_limit(info, max_reply),
    }


def compaction_settings(context: int) -> dict:
    """pi keeps `reserveTokens` free and `keepRecentTokens` of history when it compacts; its
    defaults (16k, 20k) assume a large window, so scale them down for small ones."""
    return {"reserveTokens": min(16384, context // 4), "keepRecentTokens": min(20000, context // 4)}


def write_pi_models(
    name: str, info: ModelInfo, port: int, max_reply: int = DEFAULT_MAX_REPLY
) -> None:
    """Point the `coreai` provider at llm-server and make `name` pi's default model."""
    models_path = AGENT_DIR / "models.json"
    data = read_json(models_path)
    providers = data.setdefault("providers", {})
    others = [m for m in providers.get(PROVIDER, {}).get("models", []) if m.get("id") != name]
    providers[PROVIDER] = {
        "name": "Core AI (llm-server)",
        "baseUrl": f"http://127.0.0.1:{port}/v1",
        "api": "openai-completions",
        "apiKey": "local",
        "compat": {
            "supportsStore": False,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
            "maxTokensField": "max_tokens",
            # llm-server sends usage in a last chunk when asked (stream_options.include_usage).
            # pi counts the context from it instead of estimating chars / 4: replies are capped,
            # and compaction starts, from the real token count.
            "supportsUsageInStreaming": True,
        },
        "models": [*others, model_entry(name, info, max_reply)],
    }
    write_json(models_path, data)

    settings_path = AGENT_DIR / "settings.json"
    settings = read_json(settings_path)
    settings.pop("trackingId", None)
    settings |= {
        "defaultProvider": PROVIDER,
        "defaultModel": name,
        "enableAnalytics": False,
        "enabledModels": [f"{PROVIDER}/*"],
        "compaction": settings.get("compaction", {}) | compaction_settings(info.context or 8192),
    }
    write_json(settings_path, settings)


def run_agent(run_file: Path, name: str, port: int, timeout: float, pi_args: list[str]) -> None:
    """The agent pane: wait for llm-server, run pi, and end the session when pi exits."""
    print(f"Waiting for llm-server on port {port}...", flush=True)
    exited_path = read_json(run_file).get("server_exited")
    exited = Path(exited_path) if exited_path else None
    if not wait_ready(port, timeout, exited):
        reason = (
            "llm-server exited before it was ready (see the log lines below)"
            if exited is not None and exited.exists()
            else f"llm-server did not answer within {timeout:.0f} s"
        )
        finish(run_file, reason)
        return
    code = subprocess.run([str(PI_BIN), "--model", f"{PROVIDER}/{name}", *pi_args]).returncode
    finish(run_file, "pi exited" if code == 0 else f"pi exited with status {code}")
