# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""Clone and build pi and pi-acp, build llm-server, and check that everything is ready.

`setup.sh` installs the system tools (tmux, node, uv) and then runs this module.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

from .paths import (
    AGENT_DIR,
    MIN_NODE_MAJOR,
    NPM_REGISTRY,
    PI,
    PI_ACP,
    PI_ACP_BIN,
    PI_ACP_CLI,
    PI_BIN,
    PI_CLI,
    PROVIDER,
    REPO,
    STATE,
    THIRD,
    Source,
)
from .util import log, output, read_json, run, version_key, write_json

NPM = ["npm", "--no-audit", "--no-fund", "--loglevel=error"]
PI_AI = "@earendil-works/pi-ai"
# The pi-mono packages the coding agent needs, in the order pi-mono's own `npm run build` uses.
PI_PACKAGES = [
    "telemetry", "schema", "chord", "tui", "codemode", "mcp",
    "ai", "durable", "env", "agent", "coding-agent",
]  # fmt: skip
SWIFT_BUILD = ["swift", "build", "-c", "release", "--arch", "arm64", "--disable-sandbox"]
MIN_XCODE = (27, 0)  # to build llm-server; the Xcode agent needs XCODE_AGENTS
XCODE_AGENTS = (27, 2)  # Xcode Settings > Intelligence custom agents (ACP)

# Every pi process gets these (plus PI_CODING_AGENT_DIR): no startup network calls.
PI_ENV = {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"}


# ---- third-party sources -------------------------------------------------------------------


def find_node() -> str:
    node = shutil.which("node")
    if node is None:
        sys.exit(f"node {MIN_NODE_MAJOR}+ is required: run tools/agentic/setup.sh")
    major = version_key(output([node, "--version"]))[0]
    if major < MIN_NODE_MAJOR:
        sys.exit(f"node {MIN_NODE_MAJOR}+ is required, found {major}")
    # Not resolved: the Homebrew link survives `brew upgrade node`; the Cellar path does not.
    return node


def published_versions(package: str) -> list[str]:
    """Versions of an npm package published on NPM_REGISTRY."""
    out = output(["npm", "view", package, "versions", "--json", "--registry", NPM_REGISTRY])
    versions = json.loads(out)
    return [versions] if isinstance(versions, str) else versions


def newest_pi_release() -> str:
    """The newest pi release that is tagged in git and whose pi-ai is published on npm."""
    run(["git", "fetch", "--quiet", "--tags", "origin"], cwd=PI.path)
    tags = set(output(["git", "tag", "--list", "v*"], cwd=PI.path).split())
    published = {f"v{v}" for v in published_versions(PI_AI) if "-" not in v}
    candidates = sorted(tags & published, key=version_key)
    if not candidates:
        sys.exit(f"no pi release is both tagged and published on {NPM_REGISTRY}")
    return candidates[-1]


def checkout(src: Source, update: bool) -> str:
    """Check out `src` at its pin (with `update`: newest release or commit); return the commit."""
    if not (src.path / ".git").exists():
        log(f"Downloading {src.name} ({src.url})")
        run(["git", "clone", "--quiet", "--filter=blob:none", src.url, str(src.path)])
    if update:
        target = newest_pi_release() if src is PI else "origin/HEAD"
        if src is not PI:
            run(["git", "fetch", "--quiet", "origin"], cwd=src.path)
        log(f"{src.name}: moving to {target} (update the pin in paths.py to keep it)")
    else:
        target = src.ref
        found = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{target}^{{commit}}"],
            cwd=src.path,
            capture_output=True,
        )
        if found.returncode != 0:
            run(["git", "fetch", "--quiet", "--tags", "origin"], cwd=src.path)
    # The pi build edits tracked files (the workspace list and lockfile); --force drops those edits.
    run(["git", "checkout", "--quiet", "--force", "--detach", target], cwd=src.path)
    return output(["git", "rev-parse", "HEAD"], cwd=src.path)


def hydrate_pi_ai_data() -> None:
    """Copy pi-ai's model catalog data from the matching published package.

    pi-mono does not commit this data; its build generates it from models.dev and other public
    catalogs. The published pi-ai of the same version carries the generated files, so the build
    needs only the npm registry, not models.dev. pi lists only providers it has credentials for, so
    with the repo-local config none of these catalog models show up.
    """
    version = json.loads((PI.path / "packages/ai/package.json").read_text())["version"]
    downloads = THIRD / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    tarball = downloads / f"earendil-works-pi-ai-{version}.tgz"
    if not tarball.exists():
        run([*NPM, "pack", f"{PI_AI}@{version}", "--registry", NPM_REGISTRY], cwd=downloads)
    data_dir = PI.path / "packages/ai/src/providers/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    prefix = "package/dist/providers/data/"
    with tarfile.open(tarball) as tar:
        for member in tar.getmembers():
            name = member.name.removeprefix(prefix)
            if member.isfile() and member.name.startswith(prefix) and "/" not in name:
                (data_dir / name).write_bytes(tar.extractfile(member).read())


def build_pi() -> None:
    """Build the coding agent from pi-mono's packages, offline.

    pi-mono's apps (`apps/*`) are not needed for the coding agent, so the workspace list is cut to
    `packages/*`.
    """
    log(f"Building {PI.name}")
    package_json = PI.path / "package.json"
    meta = json.loads(package_json.read_text())
    meta["workspaces"] = ["packages/*"]
    package_json.write_text(json.dumps(meta, indent="\t") + "\n")
    run([*NPM, "install"], cwd=PI.path)
    hydrate_pi_ai_data()
    for package in PI_PACKAGES:
        script = "build:offline" if package == "ai" else "build"
        run([*NPM, "run", script, "--silent"], cwd=PI.path / "packages" / package)


def build_pi_acp() -> None:
    log(f"Building {PI_ACP.name}")
    run([*NPM, "ci"], cwd=PI_ACP.path)
    run([*NPM, "run", "build", "--silent"], cwd=PI_ACP.path)


def launcher(path: Path, node: str, script: Path, env: dict[str, str]) -> None:
    exports = "".join(f'export {k}="{v}"\n' for k, v in env.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\n{exports}exec "{node}" "{script}" "$@"\n')
    path.chmod(0o755)


def write_settings() -> None:
    """Keep the user's pi settings; analytics stay off and model cycling stays on local models."""
    settings_path = AGENT_DIR / "settings.json"
    settings = read_json(settings_path)
    settings.pop("trackingId", None)
    settings |= {"enableAnalytics": False, "enabledModels": [f"{PROVIDER}/*"]}
    write_json(settings_path, settings)


# ---- llm-server ----------------------------------------------------------------------------


def server_binary() -> Path:
    return Path(output([*SWIFT_BUILD, "--show-bin-path"], cwd=REPO)) / "llm-server"


def build_server() -> Path:
    """Build llm-server (incremental: quick when nothing changed) and return its path."""
    log("Building llm-server")
    run([*SWIFT_BUILD, "--product", "llm-server"], cwd=REPO)
    return server_binary()


# ---- readiness -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def xcode_version() -> tuple[int, ...] | None:
    try:
        line = output(["xcodebuild", "-version"]).splitlines()[0]  # "Xcode 27.2"
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None
    match = re.search(r"(\d+(?:\.\d+)*)", line)
    return version_key(match.group(1)) if match else None


def checks() -> list[Check]:
    """What the app needs; quick, installs nothing."""
    result = []
    for tool in ("tmux", "node", "uv", "swift"):
        path = shutil.which(tool)
        result.append(Check(tool, path is not None, path or "not found"))
    xcode = xcode_version()
    result.append(
        Check(
            "Xcode 27+",
            xcode is not None and xcode[:2] >= MIN_XCODE,
            ".".join(map(str, xcode)) if xcode else "not found",
        )
    )
    state = read_json(STATE)
    for name, binary, built in ((PI.name, PI_BIN, PI_CLI), (PI_ACP.name, PI_ACP_BIN, PI_ACP_CLI)):
        ok = binary.exists() and built.exists()
        result.append(Check(name, ok, state.get(name, "not built")[:12] if ok else "not built"))
    server = state.get("llm-server")
    result.append(
        Check("llm-server", bool(server) and Path(server).exists(), server or "not built")
    )
    result.append(Check("Apple silicon", platform.machine() == "arm64", platform.machine()))
    return result


def print_checks(items: list[Check]) -> bool:
    for c in items:
        print(f"  {'✓' if c.ok else '✗'} {c.name:<14} {c.detail}")
    return all(c.ok for c in items)


def setup(update: bool = False, rebuild: bool = False) -> bool:
    node = find_node()
    THIRD.mkdir(exist_ok=True)
    state = read_json(STATE)
    for src, out, build in ((PI, PI_CLI, build_pi), (PI_ACP, PI_ACP_CLI, build_pi_acp)):
        commit = checkout(src, update)
        if rebuild or state.get(src.name) != commit or not out.exists():
            build()
            state[src.name] = commit
            write_json(STATE, state)
        else:
            log(f"{src.name} is up to date ({commit[:9]})")

    env = {"PI_CODING_AGENT_DIR": str(AGENT_DIR), **PI_ENV}
    launcher(PI_BIN, node, PI_CLI, env)
    launcher(PI_ACP_BIN, node, PI_ACP_CLI, env | {"PI_ACP_PI_COMMAND": str(PI_BIN)})
    write_settings()

    state["llm-server"] = str(build_server())
    write_json(STATE, state)

    items = checks()
    print("Ready:" if all(c.ok for c in items) else "Not ready:")
    return print_checks(items)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="setup.sh", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--update", action="store_true", help="Move pi and pi-acp to their newest versions"
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even if nothing changed")
    parser.add_argument(
        "--check", action="store_true", help="Only check what is installed and built"
    )
    args = parser.parse_args(argv)
    ok = print_checks(checks()) if args.check else setup(args.update, args.rebuild)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
