# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import os
import plistlib
from pathlib import Path

from coreai_agentic import metrics

IOREG = (
    "+-o AGXAcceleratorG14X  <class AGXAcceleratorG14X>\n"
    '    "PerformanceStatistics" = {"In use system memory (driver)"=0,'
    '"Alloc system memory"=12726124544,"Tiler Utilization %"=10,"Renderer Utilization %"=9,'
    '"Device Utilization %"=11,"In use system memory"=985366528}\n'
)


def test_parse_ioreg():
    gpu = metrics.parse_ioreg(IOREG)
    assert (gpu.device, gpu.renderer, gpu.tiler) == (11, 9, 10)
    assert gpu.in_use == 985366528 and gpu.allocated == 12726124544
    assert metrics.parse_ioreg("nothing") is None


def test_parse_powermetrics():
    sample = plistlib.dumps(
        {"processor": {"ane_power": 1234.5, "gpu_power": 8000.0, "cpu_power": 900.0}}
    )
    stats = metrics.parse_powermetrics(b"\0" + sample)
    assert (stats.neural_engine_mw, stats.gpu_mw, stats.cpu_mw) == (1234.5, 8000.0, 900.0)
    assert metrics.parse_powermetrics(b"garbage") is None


def test_parse_powermetrics_energy_over_the_sample_interval():
    sample = plistlib.dumps(
        {"elapsed_ns": 500_000_000, "processor": {"ane_energy": 100, "gpu_energy": 4000}}
    )
    stats = metrics.parse_powermetrics(sample)
    assert (stats.neural_engine_mw, stats.gpu_mw, stats.cpu_mw) == (200.0, 8000.0, 0.0)


def test_phys_footprint_of_this_process():
    assert metrics.phys_footprint(os.getpid()) > 1 << 20


def test_matchers_skip_the_wrapping_shell():
    server = metrics.server_matcher(8080)
    assert server(["/x/.build/release/llm-server", "--model", "b", "--port", "8080"])
    assert not server(["/bin/sh", "-c", "/x/llm-server --port 8080 | tee log"])
    assert not server(["/x/llm-server", "--port", "9090"])
    pi = metrics.script_matcher(Path("/r/cli.js"), Path("/r/index.js"))
    assert pi(["/opt/node", "/r/cli.js", "--mode", "rpc"]) and not pi(["/opt/node", "/other.js"])
