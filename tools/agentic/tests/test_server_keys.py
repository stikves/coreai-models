# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""The stats pane and the outro read llm-server's JSON by key; check each key against the Swift
types that produce it, so a renamed field (or a camelCase slip) fails here, not on screen."""

import re
from pathlib import Path

from coreai_agentic.paths import REPO

SWIFT = (REPO / "swift/Sources/CoreAILMCommon/ServerAPITypes.swift").read_text()
SOURCES = [
    Path(__file__).parents[1] / "src/coreai_agentic" / name
    for name in ("dashboard.py", "session.py")
]
# Keys that are not llm-server fields: the run file's and the tool-call stats' own.
NOT_SERVER = {"info", "preflight", "estimate", "limit", "warnings", "server", "mode", "acp_bin",
              "port", "log", "name", "command", "started", "count", "session", "attach",
              "sudo_metrics", "server_exited", "log_offset", "pi_args"}  # fmt: skip


def keys_read() -> set[str]:
    keys = set()
    for source in SOURCES:
        text = source.read_text()
        keys |= set(re.findall(r"""(?:\.get|\bs)\(\s*["']([a-z_]+)["']""", text))
    return keys - NOT_SERVER


def test_every_key_is_a_server_field():
    keys = keys_read()
    assert {"total_requests", "device_memory", "used_tokens"} <= keys  # the scan finds them
    swift_keys = set(re.findall(r'= "([a-z_]+)"', SWIFT)) | set(re.findall(r"let ([a-z]+):", SWIFT))
    assert keys - swift_keys == set()
