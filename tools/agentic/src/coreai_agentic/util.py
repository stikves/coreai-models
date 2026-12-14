# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""Small helpers shared by the modules."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def log(msg: str) -> None:
    print(f"# {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def output(cmd: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def version_key(version: str) -> tuple[int, ...]:
    """`v1.10.0` or `1.10.0` -> (1, 10, 0); pre-release suffixes sort as the release."""
    core = version.lstrip("v").split("-")[0]
    return tuple(int(p) if p.isdigit() else 0 for p in core.split("."))
