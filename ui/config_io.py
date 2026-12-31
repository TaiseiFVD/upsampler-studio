"""TOML configuration reading/writing, preset management, and UI preferences."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

from .models import DEFAULT_TAP_LENGTH, UpsamplerConfig


def get_app_config_dir() -> Path:
    """Cross-platform user config directory for presets & UI preferences."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "upsampler"


def get_presets_dir() -> Path:
    d = get_app_config_dir() / "presets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_ui_prefs_path() -> Path:
    d = get_app_config_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / "ui_prefs.json"


BUILTIN_PRESETS: dict[str, UpsamplerConfig] = {
    "標準 4倍 FLAC 24-bit int (176.4/192kHz, 107-bit DD, 圧縮レベル5, 既定)": UpsamplerConfig(),
    "4倍 WavPack 32-bit float (176.4/192kHz, 107-bit DD, クリップ耐性)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        target_rate_44k=176400,
        target_rate_48k=192000,
    ),
    "4倍 WavPack 32-bit int (176.4/192kHz, 107-bit DD, 整数ロスレス)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="int",
        target_rate_44k=176400,
        target_rate_48k=192000,
    ),
    "8倍 WavPack 32-bit float (352.8/384kHz, 107-bit DD)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        target_rate_44k=352800,
        target_rate_48k=384000,
    ),
    "16倍 WavPack 32-bit float (705.6/768kHz, 107-bit DD, クリップ耐性)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        target_rate_44k=705600,
        target_rate_48k=768000,
    ),
    "16倍 WavPack 32-bit int (705.6/768kHz, 107-bit DD, 高互換整数)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="int",
        target_rate_44k=705600,
        target_rate_48k=768000,
    ),
    "高互換 4倍 FLAC 24-bit int (176.4/192kHz, 107-bit DD, TPDFディザ)": UpsamplerConfig(
        output_format="flac",
        bit_depth=24,
        sample_format="int",
        target_rate_44k=176400,
        target_rate_48k=192000,
        dither="tpdf",
    ),
    "8倍 FLAC 32-bit int (352.8/384kHz, 107-bit DD)": UpsamplerConfig(
        output_format="flac",
        bit_depth=32,
        sample_format="int",
        target_rate_44k=352800,
        target_rate_48k=384000,
    ),
    "DACヘッドルーム確保 (-3.0 dB 固定減衰, 4倍 WavPack 32-bit float)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        headroom_db=-3.0,
    ),
    "WAV 32-bit float (107-bit DD, 後段DSP向け)": UpsamplerConfig(
        output_format="wav",
        bit_depth=32,
        sample_format="float",
    ),
    "WAV 64-bit float (256-bit演算, 最高精度アーカイブ)": UpsamplerConfig(
        output_format="wav",
        bit_depth=64,
        sample_format="float",
        precision="fp256",
    ),
    "超長タップ 1000万級 (16倍出力1000万タップ = 入力625000, WavPack 32f)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        target_rate_44k=705600,
        target_rate_48k=768000,
        tap_length=625_000,
    ),
    "曲全体長 UPOLS (4倍 WavPack 32-bit float, 107-bit DD, tap_length=0)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        target_rate_44k=176400,
        target_rate_48k=192000,
        tap_length=0,
    ),
    "128-bit 拡張精度 (4倍 WavPack 32-bit float, 入力換算16384タップ)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        precision="fp128",
    ),
    "256-bit 超高精度 (4倍 WavPack 32-bit float, 入力換算16384タップ)": UpsamplerConfig(
        output_format="wv",
        bit_depth=32,
        sample_format="float",
        precision="fp256",
    ),
    "Apodizing (107-bit DD, リンギング抑制, 4倍 WavPack 32-bit float)": UpsamplerConfig(
        filter_profile="apodizing",
    ),
    "Adaptive 過渡適応デュアルFIR (balanced, 107-bit DD, 4倍 WavPack 32-bit float)": UpsamplerConfig(
        filter_profile="adaptive",
        adaptive_mode="balanced",
    ),
    "64-bit 高速モード (double, 4倍 WavPack 32-bit float)": UpsamplerConfig(
        precision="double",
        tap_length=DEFAULT_TAP_LENGTH,
    ),
}


def load_toml_config(path: str | Path) -> UpsamplerConfig:
    """Load UpsamplerConfig from a TOML file (compatible with src/config.cpp)."""
    p = Path(path)
    with p.open("rb") as f:
        data = tomllib.load(f)

    c = UpsamplerConfig()
    sys_tbl = data.get("system", {})
    out_tbl = data.get("output", {})
    dsp_tbl = data.get("dsp", {})
    dsd_tbl = data.get("dsd", {})
    alb_tbl = data.get("album", {})

    # Legacy system.max_memory_gb (removed in V2.3.1) is intentionally ignored for backward compatibility.
    if "threads" in sys_tbl:
        c.threads = int(sys_tbl["threads"])

    has_format = "format" in out_tbl
    has_bit_depth = "bit_depth" in out_tbl
    has_sample_format = "sample_format" in out_tbl
    if has_format:
        c.output_format = str(out_tbl["format"])
    if has_bit_depth:
        c.bit_depth = int(out_tbl["bit_depth"])
    if has_sample_format:
        c.sample_format = str(out_tbl["sample_format"])
    if not has_format and has_sample_format and c.sample_format == "float":
        c.output_format = "wv"
        if not has_bit_depth:
            c.bit_depth = 32
    if "flac_compression_level" in out_tbl:
        raw_lvl = out_tbl["flac_compression_level"]
        if isinstance(raw_lvl, bool) or not isinstance(raw_lvl, int):
            raise ValueError("output.flac_compression_level must be an integer within 0..8")
        c.flac_compression_level = int(raw_lvl)
    if "target_rate_44k" in out_tbl:
        c.target_rate_44k = int(out_tbl["target_rate_44k"])
    if "target_rate_48k" in out_tbl:
        c.target_rate_48k = int(out_tbl["target_rate_48k"])
    if "allow_downsample" in out_tbl:
        c.allow_downsample = bool(out_tbl["allow_downsample"])
    if "dither" in out_tbl:
        c.dither = str(out_tbl["dither"])

    if "precision" in dsp_tbl:
        c.precision = str(dsp_tbl["precision"])
    if "filter_profile" in dsp_tbl:
        c.filter_profile = str(dsp_tbl["filter_profile"])
    if "tap_length" in dsp_tbl:
        c.tap_length = int(dsp_tbl["tap_length"])
    if "stopband_db" in dsp_tbl:
        c.stopband_db = float(dsp_tbl["stopband_db"])
    if "adaptive_mode" in dsp_tbl:
        c.adaptive_mode = str(dsp_tbl["adaptive_mode"])

    ad_tbl = dsp_tbl.get("adaptive", {})
    if isinstance(ad_tbl, dict):
        if "trans_rolloff" in ad_tbl:
            c.adaptive_trans_rolloff = str(ad_tbl["trans_rolloff"])
        if "trans_passband_hz" in ad_tbl:
            c.adaptive_trans_passband_hz = float(ad_tbl["trans_passband_hz"])
        if "stat_poly_taps" in ad_tbl:
            c.adaptive_stat_poly_taps = int(ad_tbl["stat_poly_taps"])
        if "trans_poly_taps" in ad_tbl:
            c.adaptive_trans_poly_taps = int(ad_tbl["trans_poly_taps"])
        if "pre_attack_ms" in ad_tbl:
            c.adaptive_pre_attack_ms = float(ad_tbl["pre_attack_ms"])
        if "release_ms" in ad_tbl:
            c.adaptive_release_ms = float(ad_tbl["release_ms"])
        if "smooth_hz" in ad_tbl:
            c.adaptive_smooth_hz = float(ad_tbl["smooth_hz"])
        if "multiband" in ad_tbl:
            c.adaptive_multiband = bool(ad_tbl["multiband"])
        if "crossover_hz" in ad_tbl:
            c.adaptive_crossover_hz = float(ad_tbl["crossover_hz"])

    if "gain_db" in dsd_tbl:
        c.dsd_gain_db = float(dsd_tbl["gain_db"])
    if "lowpass_hz" in dsd_tbl:
        c.dsd_lowpass_hz = float(dsd_tbl["lowpass_hz"])
    if "transition_hz" in dsd_tbl:
        c.dsd_transition_hz = float(dsd_tbl["transition_hz"])

    if "gapless" in alb_tbl:
        c.gapless = bool(alb_tbl["gapless"])
    if "normalize_peaks" in alb_tbl:
        c.normalize_peaks = bool(alb_tbl["normalize_peaks"])
    if "pass1_mode" in alb_tbl:
        c.pass1_mode = str(alb_tbl["pass1_mode"])
    if "target_peak_dbfs" in alb_tbl:
        c.target_peak_dbfs = float(alb_tbl["target_peak_dbfs"])
    if "headroom_db" in alb_tbl:
        c.headroom_db = float(alb_tbl["headroom_db"])
    if "copy_artwork_files" in alb_tbl:
        c.copy_artwork_files = bool(alb_tbl["copy_artwork_files"])

    return c


def _toml_bool(v: bool) -> str:
    return "true" if v else "false"


def _toml_str(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def dump_toml_config(c: UpsamplerConfig) -> str:
    """Serialize UpsamplerConfig into clean TOML matching config.toml."""
    return (
        "[system]\n"
        f"threads = {int(c.threads)}\n\n"
        "[output]\n"
        f"format = {_toml_str(c.output_format)}\n"
        f"bit_depth = {int(c.bit_depth)}\n"
        f"sample_format = {_toml_str(c.sample_format)}\n"
        f"flac_compression_level = {int(c.flac_compression_level)}\n"
        f"target_rate_44k = {int(c.target_rate_44k)}\n"
        f"target_rate_48k = {int(c.target_rate_48k)}\n"
        f"allow_downsample = {_toml_bool(c.allow_downsample)}\n"
        f"dither = {_toml_str(c.dither)}\n\n"
        "[dsp]\n"
        f"precision = {_toml_str(c.precision)}\n"
        f"filter_profile = {_toml_str(c.filter_profile)}\n"
        f"tap_length = {int(c.tap_length)}\n"
        f"stopband_db = {c.stopband_db:g}\n"
        f"adaptive_mode = {_toml_str(c.adaptive_mode)}\n\n"
        "[dsp.adaptive]\n"
        f"trans_rolloff = {_toml_str(c.adaptive_trans_rolloff)}\n"
        f"trans_passband_hz = {c.adaptive_trans_passband_hz:g}\n"
        f"stat_poly_taps = {int(c.adaptive_stat_poly_taps)}\n"
        f"trans_poly_taps = {int(c.adaptive_trans_poly_taps)}\n"
        f"pre_attack_ms = {c.adaptive_pre_attack_ms:g}\n"
        f"release_ms = {c.adaptive_release_ms:g}\n"
        f"smooth_hz = {c.adaptive_smooth_hz:g}\n"
        f"multiband = {_toml_bool(c.adaptive_multiband)}\n"
        f"crossover_hz = {c.adaptive_crossover_hz:g}\n\n"
        "[dsd]\n"
        f"gain_db = {c.dsd_gain_db:g}\n"
        f"lowpass_hz = {c.dsd_lowpass_hz:g}\n"
        f"transition_hz = {c.dsd_transition_hz:g}\n\n"
        "[album]\n"
        f"gapless = {_toml_bool(c.gapless)}\n"
        f"normalize_peaks = {_toml_bool(c.normalize_peaks)}\n"
        f"pass1_mode = {_toml_str(c.pass1_mode)}\n"
        f"target_peak_dbfs = {c.target_peak_dbfs:g}\n"
        f"headroom_db = {c.headroom_db:g}\n"
        f"copy_artwork_files = {_toml_bool(c.copy_artwork_files)}\n"
    )


def save_toml_config(c: UpsamplerConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dump_toml_config(c), encoding="utf-8")


def list_user_presets(presets_dir: Path | None = None) -> dict[str, Path]:
    d = presets_dir or get_presets_dir()
    result: dict[str, Path] = {}
    if not d.exists():
        return result
    for p in sorted(d.glob("*.toml"), key=lambda x: x.stem.lower()):
        result[p.stem] = p
    return result


def save_user_preset(name: str, cfg: UpsamplerConfig, presets_dir: Path | None = None) -> Path:
    safe = "".join(ch for ch in name.strip() if ch not in r'\/:*?"<>|').strip()
    if not safe:
        raise ValueError("プリセット名が無効です。")
    d = presets_dir or get_presets_dir()
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"{safe}.toml"
    save_toml_config(cfg, target)
    return target


def delete_user_preset(name: str, presets_dir: Path | None = None) -> bool:
    d = presets_dir or get_presets_dir()
    target = d / f"{name}.toml"
    if target.exists():
        target.unlink()
        return True
    return False


def load_ui_prefs(path: Path | None = None) -> dict[str, Any]:
    p = path or get_ui_prefs_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_ui_prefs(prefs: dict[str, Any], path: Path | None = None) -> None:
    p = path or get_ui_prefs_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
