# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import io
import json
import tarfile

from coreai_agentic import setup
from coreai_agentic.paths import Source


def test_launcher_sets_the_environment(tmp_path):
    path = tmp_path / "bin/pi"
    setup.launcher(path, "/opt/node", tmp_path / "cli.js", {"PI_OFFLINE": "1"})
    assert (
        path.read_text()
        == f'#!/bin/sh\nexport PI_OFFLINE="1"\nexec "/opt/node" "{tmp_path}/cli.js" "$@"\n'
    )
    assert path.stat().st_mode & 0o111


def test_write_settings_turns_analytics_off(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "AGENT_DIR", tmp_path)
    (tmp_path / "settings.json").write_text(
        json.dumps({"enableAnalytics": True, "trackingId": "t", "x": 1})
    )
    setup.write_settings()
    assert json.loads((tmp_path / "settings.json").read_text()) == {
        "x": 1,
        "enableAnalytics": False,
        "enabledModels": ["coreai/*"],
    }


def test_hydrate_copies_only_the_catalog_data(tmp_path, monkeypatch):
    pi = Source("pi-mono", "u", "v1.8.0")
    monkeypatch.setattr(setup, "THIRD", tmp_path)
    monkeypatch.setattr(setup, "PI", pi)
    monkeypatch.setattr(type(pi), "path", property(lambda self: tmp_path / self.name))
    (tmp_path / "pi-mono/packages/ai").mkdir(parents=True)
    (tmp_path / "pi-mono/packages/ai/package.json").write_text('{"version": "1.8.0"}')
    tarball = tmp_path / "downloads/earendil-works-pi-ai-1.8.0.tgz"
    tarball.parent.mkdir()
    with tarfile.open(tarball, "w:gz") as tar:
        data_dir = "package/dist/providers/data"
        names = [f"{data_dir}/a.json", f"{data_dir}/.manifest.json", f"{data_dir}/sub/x.json"]
        for name in [*names, "package/dist/index.js"]:
            data = b"{}"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    setup.hydrate_pi_ai_data()
    data_dir = tmp_path / "pi-mono/packages/ai/src/providers/data"
    assert sorted(p.name for p in data_dir.iterdir()) == [".manifest.json", "a.json"]


def test_print_checks(capsys):
    ok = setup.print_checks(
        [setup.Check("tmux", True, "/x/tmux"), setup.Check("pi-mono", False, "not built")]
    )
    assert not ok
    assert "✓ tmux" in capsys.readouterr().out
