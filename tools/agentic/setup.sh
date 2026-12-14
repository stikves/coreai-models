#!/bin/bash
# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
# Get everything ready for tools/agentic/pi.py and xcode.py:
#   system tools (tmux, node 22+, uv; installed with Homebrew when missing), Xcode 27+,
#   pi and pi-acp (git clones under 3p/, built from source), llm-server (release build).
# Options: --update (newest pi release and pi-acp commit), --rebuild, --check (report only).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

need_brew() {
  command -v brew >/dev/null || { echo "Homebrew is required: https://brew.sh"; exit 1; }
}

if [[ " $* " != *" --check "* ]]; then
  for tool in tmux uv; do
    command -v "$tool" >/dev/null || { need_brew; echo "# Installing $tool"; brew install "$tool"; }
  done
  node_major="$(node --version 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/' || true)"
  if [[ -z "$node_major" || "$node_major" -lt 22 ]]; then
    need_brew; echo "# Installing node (22+ needed, found ${node_major:-none})"; brew install node
  fi
  command -v xcodebuild >/dev/null || { echo "Xcode 27+ is required"; exit 1; }
fi

exec uv run --quiet --project "$here" python -m coreai_agentic.setup "$@"
