"""Data models and formatting helpers for the upsampler GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import os
from pathlib import Path
import re
from typing import Any


SUPPORTED_AUDIO_EXTS = {".wav", ".flac", ".rf64", ".w64", ".wv", ".mp3", ".dsf", ".dff"}

DEFAULT_TAP_LENGTH = 16384  # V2 input-rate equivalent default (R = 8192 -> 262,145 output taps at 16x)
LEGACY_LARGE_TAP_WARN = 1_000_000
FLAC_SUBSET_MAX_RATE = 655350
UI_SPIN_MAX_TAP_LENGTH = 2_000_000_000  # UI spinbox range; TOML/CLI supports arbitrary 64-bit dynamic budget

OUTPUT_FORMAT_OPTIONS = ("flac", "wav", "wv")
SAMPLE_FORMAT_OPTIONS = ("int", "float")
RATE_44K_OPTIONS = (88200, 176400, 352800, 705600)
RATE_48K_OPTIONS = (96000, 192000, 384000, 768000)
DITHER_OPTIONS = ("none", "tpdf")
PRECISION_OPTIONS = ("double", "dd107", "fp128", "fp256")
FILTER_PROFILE_OPTIONS = ("linear_sharp", "apodizing", "adaptive")
ADAPTIVE_MODE_OPTIONS = ("balanced", "conservative", "sensitive")
ADAPTIVE_ROLLOFF_OPTIONS = ("nyquist_20k", "strict")
PASS1_MODE_OPTIONS = ("exact", "fast_double")

# DSD LPF passband-edge presets: (label, passband_edge_hz | None)
# lowpass_hz (stopband start) = passband_edge_hz + transition_hz
DSD_LPF_PASSBAND_PRESETS: tuple[tuple[str, float | None], ...] = (
    ("24 kHz (可聴帯域重視・急峻カット / 通過域端 24kHz)", 24000.0),
    ("30 kHz (バランス標準 / 通過域端 30kHz)", 30000.0),
    ("36 kHz (標準既定 / 通過域端 36kHz・阻止開始 40kHz @ 遷移4kHz)", 36000.0),
    ("50 kHz (広帯域ハイレゾ重視 / 通過域端 50kHz)", 50000.0),
    ("カスタム (自由パラメータ指定)", None),
)


def apply_dsd_lpf_preset(cfg: "UpsamplerConfig", passband_hz: float) -> None:
    """Update cfg.dsd_lowpass_hz = passband_hz + cfg.dsd_transition_hz (passband-edge anchored)."""
    cfg.dsd_lowpass_hz = float(passband_hz) + float(cfg.dsd_transition_hz)


def match_dsd_lpf_preset(lowpass_hz: float, transition_hz: float) -> int:
    """Return index into DSD_LPF_PASSBAND_PRESETS matching passband edge (lowpass_hz - transition_hz)."""
    passband = float(lowpass_hz) - float(transition_hz)
    for idx, (_, pb) in enumerate(DSD_LPF_PASSBAND_PRESETS):
        if pb is not None and abs(passband - pb) < 0.5:
            return idx
    return len(DSD_LPF_PASSBAND_PRESETS) - 1


@dataclass
class UpsamplerConfig:
    """Mirrors src/config.h and config.toml."""

    # [system]
    threads: int = 0

    # [output]
    output_format: str = "flac"  # "flac" (default) | "wv" | "wav"
    bit_depth: int = 24  # int: 24 (default) | 32, float: wv 32, wav 32|64
    sample_format: str = "int"  # "int" (default for flac) | "float"
    flac_compression_level: int = 5  # 0..8 (FLAC lossless only; default 5)
    target_rate_44k: int = 176400
    target_rate_48k: int = 192000
    allow_downsample: bool = False
    dither: str = "none"  # "none" (RNE) | "tpdf"

    # [dsp]
    precision: str = "dd107"  # "double" | "dd107" | "fp128" | "fp256"
    filter_profile: str = "linear_sharp"  # "linear_sharp" | "apodizing" | "adaptive"
    tap_length: int = DEFAULT_TAP_LENGTH  # input-rate equivalent taps (0 = full-track length R=n_in)
    stopband_db: float = 150.0
    adaptive_mode: str = "balanced"  # "balanced" | "conservative" | "sensitive"

    # [dsp.adaptive]
    adaptive_trans_rolloff: str = "nyquist_20k"  # "nyquist_20k" | "strict"
    adaptive_trans_passband_hz: float = 20000.0
    adaptive_stat_poly_taps: int = 1025
    adaptive_trans_poly_taps: int = 0  # 0 = auto
    adaptive_pre_attack_ms: float = 2.5
    adaptive_release_ms: float = 12.0
    adaptive_smooth_hz: float = 100.0
    adaptive_multiband: bool = False
    adaptive_crossover_hz: float = 2000.0

    # [dsd]
    dsd_gain_db: float = 6.0
    dsd_lowpass_hz: float = 40000.0
    dsd_transition_hz: float = 4000.0

    # [album]
    gapless: bool = True
    normalize_peaks: bool = True
    pass1_mode: str = "exact"  # "exact" | "fast_double"
    target_peak_dbfs: float = -0.1
    headroom_db: float = 0.0
    copy_artwork_files: bool = True

    def validate(self) -> list[str]:
        """Return a list of validation error messages (empty when valid)."""
        errors: list[str] = []
        if self.threads < 0:
            errors.append("スレッド数 (threads) は 0 以上を指定してください。")
        if self.output_format not in OUTPUT_FORMAT_OPTIONS:
            errors.append("出力フォーマット (format) は flac / wav / wv から選択してください。")
        if self.sample_format not in SAMPLE_FORMAT_OPTIONS:
            errors.append("サンプル形式 (sample_format) は int または float を選択してください。")
        if self.output_format == "flac":
            if self.sample_format != "int":
                errors.append("FLAC は整数 (int) のみ対応です。浮動小数点は WAV または WavPack (wv) を選択してください。")
            if self.bit_depth not in (24, 32):
                errors.append("FLAC のビット深度は 24 または 32 bit を選択してください。")
        elif self.output_format == "wv":
            if self.sample_format == "int" and self.bit_depth not in (24, 32):
                errors.append("WavPack 整数出力のビット深度は 24 または 32 bit を選択してください。")
            if self.sample_format == "float" and self.bit_depth != 32:
                errors.append("WavPack 浮動小数点出力は 32-bit float のみ対応です (64-bit float は WAV を選択してください)。")
        elif self.output_format == "wav":
            if self.sample_format == "int" and self.bit_depth not in (24, 32):
                errors.append("WAV 整数出力のビット深度は 24 または 32 bit を選択してください。")
            if self.sample_format == "float" and self.bit_depth not in (32, 64):
                errors.append("WAV 浮動小数点出力のビット深度は 32 または 64 bit を選択してください。")
        if self.flac_compression_level < 0 or self.flac_compression_level > 8:
            errors.append("FLAC 圧縮レベル (flac_compression_level) は 0〜8 の整数を指定してください。")
        if self.target_rate_44k not in RATE_44K_OPTIONS:
            errors.append("44.1kHz系出力レートは 88200 / 176400 / 352800 / 705600 Hz から選択してください。")
        if self.target_rate_48k not in RATE_48K_OPTIONS:
            errors.append("48kHz系出力レートは 96000 / 192000 / 384000 / 768000 Hz から選択してください。")
        if self.dither not in DITHER_OPTIONS:
            errors.append("ディザ設定は none または tpdf を指定してください。")
        if self.precision not in PRECISION_OPTIONS:
            errors.append("演算精度は double / dd107 / fp128 / fp256 から選択してください。")
        if self.filter_profile not in FILTER_PROFILE_OPTIONS:
            errors.append("フィルタプロファイルは linear_sharp / apodizing / adaptive から選択してください。")
        if self.adaptive_mode not in ADAPTIVE_MODE_OPTIONS:
            errors.append("adaptive_mode は balanced / conservative / sensitive から選択してください。")
        if self.adaptive_trans_rolloff not in ADAPTIVE_ROLLOFF_OPTIONS:
            errors.append("adaptive.trans_rolloff は nyquist_20k または strict を選択してください。")
        if not math.isfinite(self.adaptive_trans_passband_hz) or self.adaptive_trans_passband_hz <= 0.0:
            errors.append("adaptive.trans_passband_hz は正の値を指定してください。")
        if self.adaptive_stat_poly_taps < 65:
            errors.append("adaptive.stat_poly_taps は 65 以上の整数を指定してください (既定: 1025)。")
        if self.adaptive_trans_poly_taps < 0:
            errors.append("adaptive.trans_poly_taps は 0 (自動) または正の整数を指定してください。")
        if not math.isfinite(self.adaptive_pre_attack_ms) or self.adaptive_pre_attack_ms < 0.0:
            errors.append("adaptive.pre_attack_ms は 0 以上を指定してください。")
        if not math.isfinite(self.adaptive_release_ms) or self.adaptive_release_ms < 0.0:
            errors.append("adaptive.release_ms は 0 以上を指定してください。")
        if not math.isfinite(self.adaptive_smooth_hz) or self.adaptive_smooth_hz <= 0.0:
            errors.append("adaptive.smooth_hz は正の値を指定してください (既定: 100.0 Hz)。")
        if not math.isfinite(self.adaptive_crossover_hz) or not (200.0 <= self.adaptive_crossover_hz <= 16000.0):
            errors.append("adaptive.crossover_hz は 200〜16000 Hz の範囲で指定してください (既定: 2000 Hz)。")
        if self.tap_length < 0 or (0 < self.tap_length < 3):
            errors.append(
                "タップ長 (tap_length) は 0 (曲全体長) または入力レート換算で 3 以上の整数を指定してください (既定: 16384)。"
            )
        if not (60.0 <= self.stopband_db <= 300.0):
            errors.append("ストップバンド減衰量 (stopband_db) は 60〜300 dB の範囲にしてください。")
        if not math.isfinite(self.dsd_gain_db):
            errors.append("DSD基準レベル補正 (gain_db) が無効です。")
        if self.dsd_lowpass_hz <= 0 or self.dsd_transition_hz <= 0:
            errors.append("DSDローパス周波数と遷移幅は 0 より大きい値を指定してください。")
        elif self.dsd_transition_hz >= self.dsd_lowpass_hz:
            errors.append("DSD遷移幅 (transition_hz) はローパス周波数 (lowpass_hz) より小さくしてください。")
        if self.pass1_mode not in PASS1_MODE_OPTIONS:
            errors.append("Pass 1 解析方式 (pass1_mode) は exact または fast_double を選択してください。")
        if not math.isfinite(self.target_peak_dbfs) or self.target_peak_dbfs > 0.0:
            errors.append("ピーク上限 (target_peak_dbfs) は 0.0 dBFS 以下にしてください。")
        if not math.isfinite(self.headroom_db) or self.headroom_db > 0.0:
            errors.append("固定ヘッドルーム (headroom_db) は 0.0 dB 以下 (例: 0.0 / -3.0 / -6.0) を指定してください。")
        return errors

    def advisory_warnings(self, has_over_655k_output: bool = False) -> list[str]:
        """Return non-fatal compatibility / migration warnings for UI display."""
        warnings: list[str] = []
        if self.output_format == "flac":
            is_16x = (
                has_over_655k_output
                or self.target_rate_44k > FLAC_SUBSET_MAX_RATE
                or self.target_rate_48k > FLAC_SUBSET_MAX_RATE
            )
            if is_16x:
                warnings.append(
                    "FLAC 互換性警告: 655,350 Hz 超 (705.6k / 768kHz, 16倍) は非Subset (STREAMINFO参照・libFLAC 1.4+) "
                    "のため一部再生機・旧デコーダで再生不可となります。高互換16倍出力には WavPack (.wv) を推奨します。"
                )
            if self.bit_depth == 32:
                warnings.append(
                    "FLAC 互換性注意: 32-bit 整数 FLAC は libFLAC 1.4 以降が必要です。ハードウェア再生機の互換性を重視する場合は "
                    "24-bit FLAC または WavPack (.wv) を推奨します。"
                )
        if self.filter_profile == "adaptive":
            if self.stopband_db < 150.0:
                warnings.append(
                    f"Adaptive 減衰量クランプ: adaptive モードでは通過域差 ≤ -140 dB 保証のため "
                    f"stopband_db ({self.stopband_db:.1f} dB) は自動的に 150.0 dB へ引き上げられます。"
                )
            warnings.append(
                f"Adaptive タップ長上書き: 定常フィルタ H_stat は dsp.tap_length ({self.tap_length:,}) ではなく "
                f"dsp.adaptive.stat_poly_taps ({self.adaptive_stat_poly_taps}) を使用します (linear_sharp 16384 より緩やかな遷移幅)。"
            )
            if self.adaptive_trans_rolloff == "strict":
                warnings.append(
                    "Adaptive strict ロールオフ: 20 kHz フラット保証のため過渡タップ長が nyquist_20k の約 2 倍 "
                    "(44.1kHz / 150 dB で 215 タップ) となり、プリリンギング短縮効果は nyquist_20k より減少します。"
                )
        elif self.tap_length > LEGACY_LARGE_TAP_WARN:
            warnings.append(
                f"タップ長移行案内: V2 の tap_length ({self.tap_length:,}) は入力レート換算です (4倍時は出力 "
                f"{2 * 4 * (self.tap_length // 2) + 1:,} / 16倍時は {2 * 16 * (self.tap_length // 2) + 1:,} タップ)。"
                "旧V1出力基準値からの流用時は実用標準 16384 または 1/L 換算値をご検討ください。"
            )
        return warnings

    def clone(self) -> "UpsamplerConfig":
        return UpsamplerConfig(**self.__dict__)


@dataclass
class ArtworkInfo:
    source: str = "none"  # "none" | "file" | "embedded"
    path: str = ""
    mime: str = ""
    data_base64: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ArtworkInfo":
        if not data:
            return cls()
        return cls(
            source=str(data.get("source", "none")),
            path=str(data.get("path", "")),
            mime=str(data.get("mime", "")),
            data_base64=str(data.get("data_base64", "")),
        )


@dataclass
class TrackPreview:
    index: int
    path: str
    filename: str
    title: str
    artist: str
    album: str
    disc: int
    track: int
    is_dsd: bool
    in_rate: int
    out_rate: int
    channels: int
    frames: int
    duration_sec: float
    mode: str  # "whole" | "chunked" | "downsample" | "skip" | "dsd" | "error"
    error: str
    ratio: int
    taps: int
    nfft: int
    chunked: bool
    estimated_bytes: int
    is_downsample: bool = False
    downsample_ratio: int = 1
    backend: str = "overlap_save"
    fft_size: int = 0
    chunk_out_frames: int = 0
    chunk_count: int = 0
    estimated_tap_length_out: int = 0
    estimated_dsp_ram_mb: float = 0.0
    estimated_peak_ram_mb: float = 0.0
    is_w64: bool = False
    tags_supported: bool = True
    ram_warning: bool = False
    adaptive_bypassed: bool = False
    adaptive_stat_poly_taps: int = 0
    adaptive_trans_poly_taps: int = 0
    adaptive_a_eff_db: float = 0.0
    adaptive_trans_rolloff: str = ""
    adaptive_override_note: str = ""
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrackPreview":
        taps = int(d.get("taps", 0))
        nfft = int(d.get("nfft", 0))
        est_bytes = int(d.get("estimated_bytes", 0))
        return cls(
            index=int(d.get("index", 0)),
            path=str(d.get("path", "")),
            filename=str(d.get("filename", "")),
            title=str(d.get("title", "")),
            artist=str(d.get("artist", "")),
            album=str(d.get("album", "")),
            disc=int(d.get("disc", 0)),
            track=int(d.get("track", 0)),
            is_dsd=bool(d.get("is_dsd", False)),
            in_rate=int(d.get("in_rate", 0)),
            out_rate=int(d.get("out_rate", 0)),
            channels=int(d.get("channels", 0)),
            frames=int(d.get("frames", 0)),
            duration_sec=float(d.get("duration_sec", 0.0)),
            mode=str(d.get("mode", "skip")),
            error=str(d.get("error", "")),
            ratio=int(d.get("ratio", 1)),
            taps=taps,
            nfft=nfft,
            chunked=bool(d.get("chunked", False)),
            estimated_bytes=est_bytes,
            is_downsample=bool(d.get("is_downsample", False)),
            downsample_ratio=int(d.get("downsample_ratio", 1)),
            backend=str(d.get("backend", "overlap_save")),
            fft_size=int(d.get("fft_size", nfft)),
            chunk_out_frames=int(d.get("chunk_out_frames", 0)),
            chunk_count=int(d.get("chunk_count", 0)),
            estimated_tap_length_out=int(d.get("estimated_tap_length_out", taps)),
            estimated_dsp_ram_mb=float(d.get("estimated_dsp_ram_mb", 0.0)),
            estimated_peak_ram_mb=float(d.get("estimated_peak_ram_mb", est_bytes / (1024.0 * 1024.0))),
            is_w64=bool(d.get("is_w64", False)),
            tags_supported=bool(d.get("tags_supported", True)),
            ram_warning=bool(d.get("ram_warning", False)),
            adaptive_bypassed=bool(d.get("adaptive_bypassed", False)),
            adaptive_stat_poly_taps=int(d.get("adaptive_stat_poly_taps", 0)),
            adaptive_trans_poly_taps=int(d.get("adaptive_trans_poly_taps", 0)),
            adaptive_a_eff_db=float(d.get("adaptive_a_eff_db", 0.0)),
            adaptive_trans_rolloff=str(d.get("adaptive_trans_rolloff", "")),
            adaptive_override_note=str(d.get("adaptive_override_note", "")),
            warnings=[str(x) for x in d.get("warnings", [])],
        )


@dataclass
class AlbumInspection:
    input_path: str
    is_directory: bool
    album: str
    artist: str
    date: str
    genre: str
    track_count: int
    total_duration_sec: float
    max_estimated_bytes: int
    total_ram_bytes: int = 0
    available_ram_bytes: int = 0
    filter_profile: str = "linear_sharp"
    adaptive_mode: str = "balanced"
    pass1_mode: str = "exact"
    estimated_dsp_ram_mb: float = 0.0
    estimated_peak_ram_mb: float = 0.0
    estimated_tap_length_out: int = 0
    ram_warning: bool = False
    normalize_peaks: bool = True
    target_peak_dbfs: float = -0.1
    headroom_db: float = 0.0
    warnings: list[str] = field(default_factory=list)
    artwork: ArtworkInfo = field(default_factory=ArtworkInfo)
    external_artworks: list[str] = field(default_factory=list)
    tracks: list[TrackPreview] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AlbumInspection":
        max_est = int(d.get("max_estimated_bytes", 0))
        return cls(
            input_path=str(d.get("input", "")),
            is_directory=bool(d.get("is_directory", False)),
            album=str(d.get("album", "")),
            artist=str(d.get("artist", "")),
            date=str(d.get("date", "")),
            genre=str(d.get("genre", "")),
            track_count=int(d.get("track_count", 0)),
            total_duration_sec=float(d.get("total_duration_sec", 0.0)),
            max_estimated_bytes=max_est,
            total_ram_bytes=int(d.get("total_ram_bytes", 0)),
            available_ram_bytes=int(d.get("available_ram_bytes", 0)),
            filter_profile=str(d.get("filter_profile", "linear_sharp")),
            adaptive_mode=str(d.get("adaptive_mode", "balanced")),
            pass1_mode=str(d.get("pass1_mode", "exact")),
            estimated_dsp_ram_mb=float(d.get("estimated_dsp_ram_mb", 0.0)),
            estimated_peak_ram_mb=float(d.get("estimated_peak_ram_mb", max_est / (1024.0 * 1024.0))),
            estimated_tap_length_out=int(d.get("estimated_tap_length_out", 0)),
            ram_warning=bool(d.get("ram_warning", False)),
            normalize_peaks=bool(d.get("normalize_peaks", True)),
            target_peak_dbfs=float(d.get("target_peak_dbfs", -0.1)),
            headroom_db=float(d.get("headroom_db", 0.0)),
            warnings=[str(x) for x in d.get("warnings", [])],
            artwork=ArtworkInfo.from_dict(d.get("artwork")),
            external_artworks=[str(x) for x in d.get("external_artworks", [])],
            tracks=[TrackPreview.from_dict(t) for t in d.get("tracks", [])],
        )

    @property
    def has_plan_errors(self) -> bool:
        return any(t.mode == "error" for t in self.tracks)


class JobStatus(Enum):
    PENDING = "待機中"
    INSPECTING = "解析中"
    RUNNING = "処理中"
    DONE = "完了"
    CANCELLED = "キャンセル"
    ERROR = "エラー"


@dataclass
class JobItem:
    job_id: int
    input_path: Path
    output_dir: Path
    status: JobStatus = JobStatus.PENDING
    inspection: AlbumInspection | None = None
    progress: float = 0.0
    phase_text: str = ""
    peak_dbfs: float | None = None
    gain_db: float | None = None
    elapsed_sec: float | None = None
    error_message: str = ""

    @property
    def display_name(self) -> str:
        if self.inspection and self.inspection.album:
            return self.inspection.album
        return self.input_path.name

    @property
    def is_directory(self) -> bool:
        return self.input_path.is_dir()


def format_rate(rate: int, is_dsd: bool = False) -> str:
    if rate <= 0:
        return "-"
    if is_dsd:
        for base, suffix in ((44100.0, ""), (48000.0, "x48")):
            mult = round(rate / base)
            if abs(rate - mult * base) < 1.0 and mult in (64, 128, 256, 512, 1024):
                return f"DSD{mult}{suffix}"
        return f"DSD {rate / 1e6:.2f} MHz"
    khz = rate / 1000.0
    if abs(khz - round(khz)) < 1e-6:
        return f"{int(round(khz))} kHz"
    return f"{khz:.1f} kHz"


def format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "0:00"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_bytes(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "-"
    tib = num_bytes / (1024.0 ** 4)
    if tib >= 1.0:
        return f"{tib:.2f} TiB"
    gib = num_bytes / (1024.0 ** 3)
    if gib >= 1.0:
        return f"{gib:.2f} GiB"
    mib = num_bytes / (1024.0 ** 2)
    if mib >= 1.0:
        return f"{mib:.1f} MiB"
    kib = num_bytes / 1024.0
    return f"{kib:.0f} KiB"


def format_taps(taps: int, mode: str) -> str:
    if mode == "dsd":
        return f"多段DPSS+{taps:,}" if taps > 0 else "多段デシメーション"
    if mode == "skip":
        return "スキップ"
    if mode == "error" and taps <= 1:
        return "エラー"
    if taps >= 1_000_000_000:
        return f"{taps / 1e9:.2f}B ({taps:,})"
    if taps >= 1_000_000:
        return f"{taps / 1e6:.2f}M ({taps:,})"
    if taps >= 1_000:
        return f"{taps / 1e3:.1f}k ({taps:,})"
    return f"{taps:,}"


def format_mode(mode: str) -> str:
    return {
        "whole": "一括 FFT",
        "chunked": "チャンク (Overlap-Save)",
        "downsample": "ダウンサンプリング (AA LPF)",
        "skip": "バイパス (出力のみ)",
        "dsd": "DSD→PCM 間引き",
        "error": "設定エラー",
    }.get(mode, mode)


def default_output_dir(
    input_path: Path,
    mode: str = "sibling",
    base_dir: Path | None = None,
    suffix: str = "_upsampled",
) -> Path:
    """Compute default output directory for a file or album folder."""
    p = input_path.resolve()
    name = p.name if p.is_dir() else p.stem
    if mode == "base" and base_dir is not None:
        return base_dir / f"{name}{suffix}"
    return p.parent / f"{name}{suffix}"


def _natural_sort_key(text: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def discover_audio_dirs(root: Path) -> list[Path]:
    """Recursively find all directories under `root` (including `root`) containing supported audio files."""
    found: list[Path] = []
    resolved = root.resolve()
    if not resolved.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(resolved):
        dirnames[:] = sorted(
            [d for d in dirnames if not d.startswith(".")],
            key=_natural_sort_key,
        )
        if any(Path(fn).suffix.lower() in SUPPORTED_AUDIO_EXTS for fn in filenames):
            found.append(Path(dirpath))
    return found


def output_dir_for_discovered(
    input_path: Path,
    drop_root: Path | None = None,
    mode: str = "sibling",
    base_dir: Path | None = None,
    suffix: str = "_upsampled",
) -> Path:
    """Compute output dir, preserving relative subfolder hierarchy under a dropped root folder."""
    p = input_path.resolve()
    if drop_root is not None and drop_root.is_dir():
        r = drop_root.resolve()
        if p == r:
            return default_output_dir(r, mode=mode, base_dir=base_dir, suffix=suffix)
        try:
            rel = p.relative_to(r)
            root_out = default_output_dir(r, mode=mode, base_dir=base_dir, suffix=suffix)
            return root_out / rel
        except ValueError:
            pass
    return default_output_dir(p, mode=mode, base_dir=base_dir, suffix=suffix)
