"""Watch macOS memory while a request runs.

Two signals, both system-wide and both readable without sudo:

* swap in use           ``sysctl -n vm.swapusage``
* memory pressure level ``sysctl -n kern.memorystatus_vm_pressure_level``
                        (1 normal, 2 warning, 4 critical)

On other operating systems the monitor reports nothing, so the harness still
runs (useful for testing) but can never classify a call as "slow".
"""

from __future__ import annotations

import platform
import re
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional

IS_MAC = platform.system() == "Darwin"
_UNIT = {"K": 1 / 1024 / 1024, "M": 1 / 1024, "G": 1.0}


def _sysctl(name: str) -> Optional[str]:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


def swap_used_gb() -> Optional[float]:
    if not IS_MAC:
        return None
    out = _sysctl("vm.swapusage") or ""
    m = re.search(r"used\s*=\s*([\d.]+)([KMG])", out)
    return float(m.group(1)) * _UNIT[m.group(2)] if m else None


def pressure_level() -> Optional[int]:
    if not IS_MAC:
        return None
    out = _sysctl("kern.memorystatus_vm_pressure_level")
    try:
        return int(out) if out else None
    except ValueError:
        return None


def total_ram_gb() -> Optional[float]:
    if not IS_MAC:
        return None
    out = _sysctl("hw.memsize")
    try:
        return int(out) / 1024**3 if out else None
    except ValueError:
        return None


def machine_fingerprint() -> dict:
    info = {"os": platform.platform(), "machine": platform.machine(), "ram_gb": total_ram_gb()}
    if IS_MAC:
        info["chip"] = _sysctl("machdep.cpu.brand_string")
        info["macos"] = platform.mac_ver()[0]
        info["gpu_wired_limit_mb"] = _sysctl("iogpu.wired_limit_mb")  # 0 means the system default
    return info


@dataclass
class Sample:
    swap_start_gb: Optional[float] = None
    swap_peak_gb: Optional[float] = None
    pressure_peak: Optional[int] = None

    @property
    def swap_delta_gb(self) -> Optional[float]:
        if self.swap_start_gb is None or self.swap_peak_gb is None:
            return None
        return max(0.0, self.swap_peak_gb - self.swap_start_gb)


class Monitor:
    """Context manager that samples swap and pressure in a background thread."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.sample = Sample()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _tick(self) -> None:
        s = swap_used_gb()
        if s is not None:
            self.sample.swap_peak_gb = s if self.sample.swap_peak_gb is None else max(self.sample.swap_peak_gb, s)
        p = pressure_level()
        if p is not None:
            self.sample.pressure_peak = p if self.sample.pressure_peak is None else max(self.sample.pressure_peak, p)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._tick()

    def __enter__(self) -> "Monitor":
        self.sample.swap_start_gb = swap_used_gb()
        self._tick()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._tick()
