"""Sample peak GPU memory via NVML (matches visible CUDA device index)."""

from __future__ import annotations

import threading
import time
from typing import Optional

try:
    import pynvml
except ImportError:
    pynvml = None


class PeakGpuMemMiB:
    """Background poller; call `peak_mib()` after workload ends."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.05):
        self.device_index = device_index
        self.interval_s = interval_s
        self._peak: int = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if pynvml is None:
            return
        pynvml.nvmlInit()
        self._peak = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert pynvml is not None
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        while not self._stop.wait(self.interval_s):
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle).used
                mib = mem // (1024 * 1024)
                if mib > self._peak:
                    self._peak = mib
            except Exception:
                break

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def peak_mib(self) -> Optional[int]:
        return self._peak if self._peak > 0 else None
