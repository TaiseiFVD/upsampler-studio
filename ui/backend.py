"""Subprocess backend bridging the wxPython GUI with the C++ upsampler binary."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from .config_io import save_toml_config
from .models import AlbumInspection, UpsamplerConfig


def get_project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def find_default_config_toml() -> Path | None:
    """Locate bundled or workspace default config.toml."""
    candidates: list[Path] = []
    appdir = os.environ.get("APPDIR")
    if appdir:
        candidates.append(Path(appdir) / "usr" / "share" / "upsampler" / "config.toml")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "config.toml")
        candidates.append(exe_dir.parent / "share" / "upsampler" / "config.toml")
    candidates.append(get_project_root() / "config.toml")
    for p in candidates:
        if p.is_file():
            return p
    return None


def find_upsampler_binary(custom_path: str | Path | None = None) -> Path | None:
    """Locate the upsampler executable across AppImage, frozen bundle, Linux, and Windows layouts."""
    exe_name = "upsampler.exe" if os.name == "nt" else "upsampler"
    candidates: list[Path] = []
    if custom_path:
        candidates.append(Path(custom_path))
    appdir = os.environ.get("APPDIR")
    if appdir:
        candidates.append(Path(appdir) / "usr" / "bin" / exe_name)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / exe_name)
        candidates.append(exe_dir.parent / exe_name)
    root = get_project_root()
    candidates.extend(
        [
            root / "build" / exe_name,
            root / "build" / "Release" / exe_name,
            root / "build" / "Debug" / exe_name,
            root / exe_name,
        ]
    )
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    found = shutil.which(exe_name)
    return Path(found) if found else None


def find_tests_binary(upsampler_binary: Path | None = None) -> Path | None:
    exe_name = "upsampler_tests.exe" if os.name == "nt" else "upsampler_tests"
    candidates: list[Path] = []
    if upsampler_binary is not None:
        candidates.append(upsampler_binary.parent / exe_name)
    appdir = os.environ.get("APPDIR")
    if appdir:
        candidates.append(Path(appdir) / "usr" / "bin" / exe_name)
    root = get_project_root()
    candidates.extend(
        [
            root / "build" / exe_name,
            root / "build" / "Release" / exe_name,
        ]
    )
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def get_system_ram_gb() -> float | None:
    """Return total physical RAM in GiB (cross-platform Linux/Windows)."""
    try:
        if os.name == "nt":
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
                return stat.ullTotalPhys / (1024.0 ** 3)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb / (1024.0 ** 2)
    except Exception:
        return None
    return None


def _subprocess_creation_flags() -> int:
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


class BackendError(RuntimeError):
    """Raised when the C++ backend fails or cannot be invoked."""


def inspect_input(
    binary: Path,
    input_path: Path,
    cfg: UpsamplerConfig,
    timeout_sec: float = 60.0,
) -> AlbumInspection:
    """Run `upsampler <input> --inspect-json -c <tmp.toml>` and parse JSON."""
    if not binary.is_file():
        raise BackendError(f"upsampler バイナリが見つかりません: {binary}")

    tmp_cfg: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".toml", prefix="upsampler_inspect_", delete=False, encoding="utf-8"
        ) as tf:
            tmp_cfg = Path(tf.name)
        save_toml_config(cfg, tmp_cfg)

        cmd = [str(binary), str(input_path), "--inspect-json", "-c", str(tmp_cfg)]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            creationflags=_subprocess_creation_flags(),
        )
        if proc.returncode != 0:
            msg = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise BackendError(msg)
        data = json.loads(proc.stdout)
        return AlbumInspection.from_dict(data)
    except subprocess.TimeoutExpired as exc:
        raise BackendError(f"解析がタイムアウトしました ({timeout_sec:.0f}秒)") from exc
    except json.JSONDecodeError as exc:
        raise BackendError(f"解析JSONの読み取りに失敗しました: {exc}") from exc
    finally:
        if tmp_cfg and tmp_cfg.exists():
            try:
                tmp_cfg.unlink()
            except OSError:
                pass


class JobRunner:
    """Runs a single upsampler job in a cancellable subprocess with live JSON events."""

    def __init__(self, binary: Path) -> None:
        self.binary = binary
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except OSError:
                pass

    def run(
        self,
        input_path: Path,
        output_dir: Path,
        cfg: UpsamplerConfig,
        on_event: Callable[[dict[str, Any]], None],
        on_raw_log: Callable[[str], None] | None = None,
    ) -> int:
        """Execute upsampler with --progress-json. Returns process exit code."""
        with self._lock:
            self._cancelled = False

        tmp_cfg: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".toml", prefix="upsampler_run_", delete=False, encoding="utf-8"
            ) as tf:
                tmp_cfg = Path(tf.name)
            save_toml_config(cfg, tmp_cfg)

            cmd = [
                str(self.binary),
                str(input_path),
                str(output_dir),
                "-c",
                str(tmp_cfg),
                "--progress-json",
            ]
            with subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_subprocess_creation_flags(),
            ) as proc:
                with self._lock:
                    self._proc = proc
                    if self._cancelled:
                        proc.terminate()

                assert proc.stderr is not None
                for raw_line in proc.stderr:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            ev = json.loads(line)
                            if isinstance(ev, dict) and "event" in ev:
                                on_event(ev)
                                continue
                        except json.JSONDecodeError:
                            pass
                    if on_raw_log:
                        on_raw_log(line)

                if proc.stdout is not None:
                    rem = proc.stdout.read().strip()
                    if rem and on_raw_log:
                        for ln in rem.splitlines():
                            on_raw_log(ln)

                return proc.wait()
        finally:
            with self._lock:
                self._proc = None
            if tmp_cfg and tmp_cfg.exists():
                try:
                    tmp_cfg.unlink()
                except OSError:
                    pass

    def run_analyze_save(
        self,
        input_path: Path,
        cfg: UpsamplerConfig,
        skip_existing: bool = True,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_raw_log: Callable[[str], None] | None = None,
    ) -> int:
        """Execute `upsampler <input> --analyze-save [--skip-existing] --progress-json`."""
        with self._lock:
            self._cancelled = False

        tmp_cfg: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".toml", prefix="upsampler_analyze_", delete=False, encoding="utf-8"
            ) as tf:
                tmp_cfg = Path(tf.name)
            save_toml_config(cfg, tmp_cfg)

            cmd = [
                str(self.binary),
                str(input_path),
                "-c",
                str(tmp_cfg),
                "--analyze-save",
                "--progress-json",
            ]
            if skip_existing:
                cmd.append("--skip-existing")
            with subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_subprocess_creation_flags(),
            ) as proc:
                with self._lock:
                    self._proc = proc
                    if self._cancelled:
                        proc.terminate()

                assert proc.stderr is not None
                for raw_line in proc.stderr:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            ev = json.loads(line)
                            if isinstance(ev, dict) and "event" in ev:
                                if on_event:
                                    on_event(ev)
                                continue
                        except json.JSONDecodeError:
                            pass
                    if on_raw_log:
                        on_raw_log(line)

                if proc.stdout is not None:
                    rem = proc.stdout.read().strip()
                    if rem and on_raw_log:
                        for ln in rem.splitlines():
                            on_raw_log(ln)

                return proc.wait()
        finally:
            with self._lock:
                self._proc = None
            if tmp_cfg and tmp_cfg.exists():
                try:
                    tmp_cfg.unlink()
                except OSError:
                    pass


def build_library_index(json_paths: list[Path], out_path: Path) -> Path:
    """Aggregate per-album *.upsampler.json files into a compact library_index.upsampler.json."""
    albums: list[dict[str, Any]] = []
    seen: set[str] = set()
    for jp in json_paths:
        rp = str(jp.resolve())
        if rp in seen or not jp.is_file():
            continue
        seen.add(rp)
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        tracks = data.get("tracks") or []
        artist = ""
        album = ""
        genre = ""
        date = ""
        rates: set[int] = set()
        for tr in tracks:
            meta = tr.get("meta") or {}
            sr = int(meta.get("sample_rate") or 0)
            if sr > 0:
                rates.add(sr)
            tags = meta.get("tags") or {}
            if not artist and tags.get("artist"):
                artist = str(tags["artist"])
            if not album and tags.get("album"):
                album = str(tags["album"])
            if not genre and tags.get("genre"):
                genre = str(tags["genre"])
            if not date and tags.get("date"):
                date = str(tags["date"])
        if not album:
            album = jp.name.removesuffix(".upsampler.json")
        albums.append(
            {
                "album": album,
                "artist": artist,
                "genre": genre,
                "date": date,
                "input": str(data.get("input", jp.parent)),
                "json_path": str(jp),
                "sample_rates": sorted(rates),
                "album_summary": data.get("album_summary"),
            }
        )

    payload = {
        "schema_version": 2,
        "kind": "upsampler_library_index",
        "album_count": len(albums),
        "albums": albums,
    }
    part = out_path.with_name(out_path.name + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part.replace(out_path)
    return out_path
