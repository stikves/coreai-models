# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""Where everything lives, and the pinned third-party versions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]  # tools/agentic
REPO = HERE.parents[1]
THIRD = HERE / "3p"
AGENT_DIR = THIRD / "agent"  # PI_CODING_AGENT_DIR: pi's settings, models, sessions
BIN = THIRD / "bin"
LOGS = THIRD / "logs"
RUN = THIRD / "run"  # per-session files the tmux panes share (model info, server config)
STATE = THIRD / "state.json"
EXPORTS = REPO / "exports"

NPM_REGISTRY = "https://registry.npmjs.org"
PROVIDER = "coreai"  # the pi provider that points at llm-server
MIN_NODE_MAJOR = 22


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    ref: str  # a release tag or a commit; `setup --update` moves it

    @property
    def path(self) -> Path:
        return THIRD / self.name


# pi follows its releases: the tag must also be published on npm, because the build takes pi-ai's
# bundled model catalog data from that package instead of fetching it from models.dev.
PI = Source("pi-mono", "https://github.com/badlogic/pi-mono", "v1.8.0")
PI_ACP = Source(
    "pi-acp", "https://github.com/svkozak/pi-acp", "0f7cafcf761949d6b9a5d2d8e9a4d90a279066f1"
)

PI_CLI = PI.path / "packages/coding-agent/dist/bundle/cli.js"
PI_ACP_CLI = PI_ACP.path / "dist/index.js"
PI_BIN = BIN / "pi"
PI_ACP_BIN = BIN / "pi-acp"
