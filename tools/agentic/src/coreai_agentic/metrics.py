# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""System and process metrics for the stats pane. No sudo, except the optional powermetrics."""

from __future__ import annotations

import ctypes
import plistlib
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import psutil

# ---- per-process memory: phys_footprint, what Activity Monitor shows as "Memory" ---------------


class _RUsageInfoV2(ctypes.Structure):
    """`struct rusage_info_v2` from <sys/resource.h>."""

    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        *[(name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident_size", "phys_footprint", "proc_start_abstime",
            "proc_exit_abstime", "child_user_time", "child_system_time", "child_pkg_idle_wkups",
            "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime",
            "diskio_bytesread", "diskio_byteswritten",
        )],
    ]  # fmt: skip


_RUSAGE_INFO_V2 = 2
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)


def phys_footprint(pid: int) -> int | None:
    """Bytes, or None for a process we may not inspect (or one that has exited)."""
    info = _RUsageInfoV2()
    if _libc.proc_pid_rusage(pid, _RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return None
    return int(info.phys_footprint)


# ---- GPU: IOAccelerator performance statistics -----------------------------------------------

_IOREG_FIELDS = {
    "device": "Device Utilization %",
    "renderer": "Renderer Utilization %",
    "tiler": "Tiler Utilization %",
    "in_use": "In use system memory",
    "allocated": "Alloc system memory",
}


@dataclass
class GPUStats:
    device: int = 0  # %
    renderer: int = 0
    tiler: int = 0
    in_use: int = 0  # bytes
    allocated: int = 0


def parse_ioreg(text: str) -> GPUStats | None:
    values = {}
    for key, label in _IOREG_FIELDS.items():
        match = re.search(rf'"{re.escape(label)}"=(\d+)', text)
        if match:
            values[key] = int(match.group(1))
    return GPUStats(**values) if values else None


def gpu_stats() -> GPUStats | None:
    try:
        text = subprocess.run(
            ["ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w0"],
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_ioreg(text)


# ---- memory pressure -------------------------------------------------------------------------

_PRESSURE = {1: "normal", 2: "warning", 4: "critical"}


def memory_pressure() -> str:
    try:
        level = int(subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True
        ).stdout)  # fmt: skip
    except ValueError:
        return "?"
    return _PRESSURE.get(level, str(level))


# ---- processes -------------------------------------------------------------------------------


def find_processes(match: Callable[[list[str]], bool]) -> list[psutil.Process]:
    """Processes whose argv `match` accepts."""
    found = []
    for proc in psutil.process_iter(["cmdline"]):
        argv = proc.info.get("cmdline") or []
        if argv and match(argv):
            found.append(proc)
    return found


def server_matcher(port: int) -> Callable[[list[str]], bool]:
    """llm-server itself, not the shell or tee around it in its pane."""
    return lambda argv: Path(argv[0]).name == "llm-server" and str(port) in argv


def script_matcher(*scripts: Path) -> Callable[[list[str]], bool]:
    """node processes running one of `scripts` (pi, pi-acp)."""
    wanted = {str(s) for s in scripts}
    return lambda argv: len(argv) > 1 and argv[1] in wanted


@dataclass
class ProcStats:
    count: int = 0
    cpu: float = 0.0  # % of one core, summed
    footprint: int = 0  # bytes, summed


class ProcessGroup:
    """CPU and memory of the matching processes; keeps psutil's per-process CPU baselines."""

    def __init__(self, match: Callable[[list[str]], bool]) -> None:
        self.match = match
        self._procs: dict[int, psutil.Process] = {}

    def sample(self) -> ProcStats:
        for proc in find_processes(self.match):
            self._procs.setdefault(proc.pid, proc)
        stats = ProcStats()
        for pid, proc in list(self._procs.items()):
            try:
                stats.cpu += proc.cpu_percent(None)
                stats.footprint += phys_footprint(pid) or 0
                stats.count += 1
            except psutil.Error:
                del self._procs[pid]
        return stats


# ---- Neural Engine and power: powermetrics (sudo) ---------------------------------------------


@dataclass
class PowerStats:
    neural_engine_mw: float = 0.0
    gpu_mw: float = 0.0
    cpu_mw: float = 0.0


def parse_powermetrics(sample: bytes) -> PowerStats | None:
    """One plist sample of `powermetrics -f plist` (the stream separates samples with NUL).

    Depending on the macOS version the processor section reports `<unit>_power` in mW or
    `<unit>_energy` in mJ over the sample's `elapsed_ns`; both are read.
    """
    try:
        data = plistlib.loads(sample.strip(b"\0\n "))
    except (plistlib.InvalidFileException, ValueError):
        return None
    processor = data.get("processor", {})
    seconds = data.get("elapsed_ns", 0) / 1e9

    def milliwatts(unit: str) -> float:
        if f"{unit}_power" in processor:
            return float(processor[f"{unit}_power"])
        energy = processor.get(f"{unit}_energy")
        return float(energy) / seconds if energy is not None and seconds > 0 else 0.0

    return PowerStats(
        neural_engine_mw=milliwatts("ane"), gpu_mw=milliwatts("gpu"), cpu_mw=milliwatts("cpu")
    )


@dataclass
class PowerSampler:
    """Runs `sudo -n powermetrics` in the background; `latest` is None until a sample arrives.

    `sudo -n` never prompts. sudo caches credentials per terminal, so the stats pane runs `sudo -v`
    in its own pane first.
    """

    interval_ms: int = 1000
    latest: PowerStats | None = None
    error: str | None = None
    _thread: threading.Thread | None = field(default=None, repr=False)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cmd = ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power,ane_power"]
        cmd += ["-i", str(self.interval_ms), "-f", "plist"]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            self.error = str(e)
            return
        buf = b""
        while chunk := proc.stdout.read1(65536):
            buf += chunk
            *samples, buf = buf.split(b"\0")
            for sample in samples:
                if stats := parse_powermetrics(sample):
                    self.latest = stats
        self.error = (proc.stderr.read().decode().strip() or "powermetrics exited")[:200]
