"""Lightweight cross-platform CPU and memory sampler (zero external dependencies)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SystemSample:
    cpu_percent: float  # 0.0 .. 100.0
    mem_percent: float  # 0.0 .. 100.0
    mem_used_gb: float
    mem_total_gb: float
    proc_rss_gb: float | None = None


def read_process_rss_gb(pid: int | None) -> float | None:
    """Return resident set size (GiB) for a running child PID on Linux."""
    if pid is None or pid <= 0:
        return None
    if os.name != "nt":
        try:
            status = Path(f"/proc/{pid}/status")
            if not status.is_file():
                return None
            for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 ** 2)
        except Exception:
            return None
    return None


class SystemMonitor:
    """Samples overall CPU and physical RAM usage across Linux and Windows."""

    def __init__(self) -> None:
        self._prev_total: int | None = None
        self._prev_idle: int | None = None
        # Prime CPU counters so the very first UI tick has a valid delta soon
        self._read_cpu_times()

    def _read_cpu_times(self) -> tuple[int, int] | None:
        if os.name == "nt":
            try:
                import ctypes

                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

                def to_int(ft: FILETIME) -> int:
                    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

                idle_ft, kernel_ft, user_ft = FILETIME(), FILETIME(), FILETIME()
                if ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)
                ):
                    idle = to_int(idle_ft)
                    total = to_int(kernel_ft) + to_int(user_ft)
                    return total, idle
            except Exception:
                return None
            return None
        else:
            try:
                with open("/proc/stat", "r", encoding="utf-8", errors="ignore") as f:
                    first = f.readline()
                parts = first.split()
                if len(parts) < 5 or parts[0] != "cpu":
                    return None
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                return total, idle
            except Exception:
                return None

    def _sample_cpu_percent(self) -> float:
        cur = self._read_cpu_times()
        if cur is None:
            return 0.0
        total, idle = cur
        if self._prev_total is None or self._prev_idle is None:
            self._prev_total, self._prev_idle = total, idle
            return 0.0
        d_total = total - self._prev_total
        d_idle = idle - self._prev_idle
        self._prev_total, self._prev_idle = total, idle
        if d_total <= 0:
            return 0.0
        pct = 100.0 * (d_total - d_idle) / float(d_total)
        return max(0.0, min(100.0, pct))

    def _sample_memory(self) -> tuple[float, float, float]:
        if os.name == "nt":
            try:
                import ctypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    total_gb = stat.ullTotalPhys / (1024.0 ** 3)
                    used_gb = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024.0 ** 3)
                    pct = (100.0 * used_gb / total_gb) if total_gb > 0 else 0.0
                    return max(0.0, min(100.0, pct)), used_gb, total_gb
            except Exception:
                return 0.0, 0.0, 0.0
            return 0.0, 0.0, 0.0
        else:
            try:
                info: dict[str, int] = {}
                with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if ":" not in line:
                            continue
                        k, rest = line.split(":", 1)
                        toks = rest.split()
                        if toks and toks[0].isdigit():
                            info[k] = int(toks[0])
                total_kb = info.get("MemTotal", 0)
                if total_kb <= 0:
                    return 0.0, 0.0, 0.0
                if "MemAvailable" in info:
                    avail_kb = info["MemAvailable"]
                else:
                    avail_kb = info.get("MemFree", 0) + info.get("Buffers", 0) + info.get("Cached", 0)
                used_kb = max(0, total_kb - avail_kb)
                total_gb = total_kb / (1024.0 ** 2)
                used_gb = used_kb / (1024.0 ** 2)
                pct = 100.0 * used_kb / float(total_kb)
                return max(0.0, min(100.0, pct)), used_gb, total_gb
            except Exception:
                return 0.0, 0.0, 0.0

    def sample(self, child_pid: int | None = None) -> SystemSample:
        cpu = self._sample_cpu_percent()
        mem_pct, mem_used, mem_total = self._sample_memory()
        rss = read_process_rss_gb(child_pid)
        return SystemSample(
            cpu_percent=cpu,
            mem_percent=mem_pct,
            mem_used_gb=mem_used,
            mem_total_gb=mem_total,
            proc_rss_gb=rss,
        )
