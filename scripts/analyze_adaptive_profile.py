#!/usr/bin/env python3
"""Analyze upsampler --dump-alpha CSVs and input audio to produce a compact JSON summary
for AI-assisted adaptive filter profile tuning.

Implements Workflow 1 (and optional Workflow 2 prompt output) from:
  AIを活用した過渡検出プロファイル絞り込み案.md

Dependencies: Python 3.10+, numpy, ffmpeg, ffprobe (no scipy/soundfile required).

Usage examples:
  # 1) Use existing --dump-alpha CSV / directory:
  python3 scripts/analyze_adaptive_profile.py /path/to/album --alpha-dir /tmp/alpha_csvs -o summary.json

  # 2) Single track + CSV:
  python3 scripts/analyze_adaptive_profile.py /path/to/01.flac --alpha-csv /tmp/01_alpha.csv -o summary.json

  # 3) Automatically run ./build/upsampler --dump-alpha (fast double, 1-pass) and summarize:
  python3 scripts/analyze_adaptive_profile.py /path/to/album --run-upsampler -o summary.json

  # 4) Emit ready-to-paste AI prompt (Workflow 2) along with the JSON:
  python3 scripts/analyze_adaptive_profile.py /path/to/album --alpha-dir /tmp/alpha_csvs --prompt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

AUDIO_EXTS = {".flac", ".wv", ".wav", ".rf64", ".w64"}
EPS = 1e-12


def fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def r2(x: float | None, digits: int = 3) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), digits)


def discover_audio_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    files = [p for p in sorted(input_path.iterdir()) if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    return files


def probe_audio_metadata(audio_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"filename": audio_path.name, "error": "ffprobe_failed"}
    data = json.loads(res.stdout or "{}")
    fmt = data.get("format", {}) or {}
    raw_tags = fmt.get("tags", {}) or {}
    tags = {k.lower(): str(v) for k, v in raw_tags.items()}

    stream = None
    for s in data.get("streams", []):
        if s.get("codec_type") == "audio":
            stream = s
            break
    stream = stream or {}
    s_tags = stream.get("tags", {}) or {}
    for k, v in s_tags.items():
        tags.setdefault(k.lower(), str(v))

    sr = int(stream.get("sample_rate") or 0)
    ch = int(stream.get("channels") or 0)
    dur = float(fmt.get("duration") or stream.get("duration") or 0.0)
    bps = int(stream.get("bits_per_raw_sample") or stream.get("bits_per_sample") or 0)

    return {
        "filename": audio_path.name,
        "sample_rate": sr,
        "channels": ch,
        "bits_per_sample": bps,
        "duration_sec": r2(dur, 2),
        "tags": {
            "artist": tags.get("album_artist") or tags.get("albumartist") or tags.get("artist") or "",
            "album": tags.get("album") or "",
            "title": tags.get("title") or audio_path.stem,
            "genre": tags.get("genre") or "",
            "date": tags.get("date") or tags.get("year") or "",
        },
    }


def analyze_alpha_csv(csv_path: Path) -> dict[str, Any]:
    times: list[float] = []
    alphas: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                times.append(float(row["time_sec"]))
                alphas.append(float(row["alpha"]))
            except (KeyError, ValueError):
                continue

    if not alphas:
        return {"error": f"empty_or_invalid_csv: {csv_path.name}"}

    t = np.asarray(times, dtype=np.float64)
    a = np.asarray(alphas, dtype=np.float64)
    n = len(a)
    hop_sec = float(np.median(np.diff(t))) if n > 1 else 0.0
    duration_sec = max(float(t[-1] - t[0] + hop_sec) if n > 1 else hop_sec, 1e-6)
    duration_min = duration_sec / 60.0

    zero_ratio = float(np.mean(a == 0.0))
    micro_ratio = float(np.mean((a > 0.0) & (a < 0.1)))
    mid_ratio = float(np.mean((a >= 0.1) & (a < 0.5)))
    strong_ratio = float(np.mean(a >= 0.5))

    def extract_segments(mask: np.ndarray) -> list[tuple[int, int]]:
        padded = np.concatenate(([False], mask, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        return list(zip(starts.tolist(), ends.tolist()))

    active_segs = extract_segments(a > 0.0)
    strong_segs = extract_segments(a >= 0.5)

    def seg_stats(segs: list[tuple[int, int]]) -> dict[str, Any]:
        if not segs:
            return {"count": 0, "per_min": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        durs_ms = np.array([(e - s) * hop_sec * 1000.0 for s, e in segs], dtype=np.float64)
        gaps_ms = (
            np.array([(segs[i + 1][0] - segs[i][1]) * hop_sec * 1000.0 for i in range(len(segs) - 1)], dtype=np.float64)
            if len(segs) > 1
            else np.array([], dtype=np.float64)
        )
        out = {
            "count": len(segs),
            "per_min": r2(len(segs) / duration_min, 2),
            "median_ms": r2(float(np.median(durs_ms)), 2),
            "p95_ms": r2(float(np.percentile(durs_ms, 95)), 2),
            "max_ms": r2(float(np.max(durs_ms)), 2),
        }
        if len(gaps_ms) > 0:
            out["inter_event_gap_p10_ms"] = r2(float(np.percentile(gaps_ms, 10)), 2)
            out["inter_event_gap_median_ms"] = r2(float(np.median(gaps_ms)), 2)
        return out

    # Pick up to 5 well-spaced notable events (for Workflow 2 listening timestamps)
    ranked = sorted(
        active_segs,
        key=lambda se: (float(np.max(a[se[0] : se[1]])), (se[1] - se[0])),
        reverse=True,
    )
    notable: list[dict[str, Any]] = []
    min_sep_sec = max(5.0, duration_sec / 20.0)
    for s, e in ranked:
        t_peak_idx = s + int(np.argmax(a[s:e]))
        t_sec = float(t[t_peak_idx])
        if any(abs(t_sec - prev["time_sec"]) < min_sep_sec for prev in notable):
            continue
        notable.append(
            {
                "time_sec": r2(t_sec, 2),
                "time_mmss": fmt_mmss(t_sec),
                "peak_alpha": r2(float(np.max(a[s:e])), 3),
                "duration_ms": r2((e - s) * hop_sec * 1000.0, 1),
            }
        )
        if len(notable) >= 5:
            break
    notable.sort(key=lambda x: x["time_sec"])

    return {
        "hop_ms": r2(hop_sec * 1000.0, 3),
        "zero_ratio": r2(zero_ratio, 4),
        "micro_ratio_0_to_0p1": r2(micro_ratio, 4),
        "mid_ratio_0p1_to_0p5": r2(mid_ratio, 4),
        "strong_ratio_ge_0p5": r2(strong_ratio, 4),
        "mean_alpha": r2(float(np.mean(a)), 4),
        "p95_alpha": r2(float(np.percentile(a, 95)), 4),
        "max_alpha": r2(float(np.max(a)), 4),
        "active_events_gt_0": seg_stats(active_segs),
        "strong_events_ge_0p5": seg_stats(strong_segs),
        "notable_timestamps": notable,
    }


def analyze_audio_signal(audio_path: Path, sample_rate: int, channels: int, crossover_hz: float = 2000.0) -> dict[str, Any]:
    """Stream mono-mixed float32 PCM via ffmpeg and compute dynamics + bandwise transient/HF stats."""
    if sample_rate <= 0:
        return {"error": "unknown_sample_rate"}

    ch = max(1, int(channels or 1))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    # STFT parameters (~23 ms window at 44.1k, 50% overlap)
    n_fft = 1024 if sample_rate <= 48000 else (2048 if sample_rate <= 96000 else 4096)
    hop = n_fft // 2
    win = np.hanning(n_fft).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    mid_mask = (freqs >= 1000.0) & (freqs < 4000.0)
    low_mask = (freqs >= 40.0) & (freqs < crossover_hz)
    high_mask = (freqs >= crossover_hz) & (freqs < min(20000.0, 0.49 * sample_rate))
    hf_16_20_mask = (freqs >= 16000.0) & (freqs < min(20000.0, 0.495 * sample_rate))
    edge_mask = (freqs >= 20000.0) & (freqs <= 0.5 * sample_rate)

    # Accumulators
    sum_sq = 0.0
    total_samples = 0
    peak_lin = 0.0

    # Short-term (~400 ms) RMS windows for dynamic range & peak density
    st_win_samples = max(1, int(round(0.4 * sample_rate)))
    st_buf_sq = 0.0
    st_buf_cnt = 0
    st_rms_list: list[float] = []
    st_peak_list: list[float] = []
    st_cur_peak = 0.0

    # Spectral flux & band energy histories
    prev_mag_low: np.ndarray | None = None
    prev_mag_high: np.ndarray | None = None
    flux_low_list: list[float] = []
    flux_high_list: list[float] = []
    mid_e_sum = 0.0
    hf_16_20_frames: list[float] = []
    edge_frames: list[float] = []
    n_frames = 0

    carry = np.empty(0, dtype=np.float32)
    chunk_frames = hop * 256  # ~2.9s chunks at 44.1k
    frame_bytes = ch * 4
    byte_rem = b""

    while True:
        raw = proc.stdout.read(chunk_frames * frame_bytes)
        if not raw:
            break
        if byte_rem:
            raw = byte_rem + raw
        usable = (len(raw) // frame_bytes) * frame_bytes
        byte_rem = raw[usable:]
        if usable == 0:
            continue
        inter = np.frombuffer(raw[:usable], dtype=np.float32).reshape(-1, ch)
        # True per-channel peak & RMS, plus equal-weight mono mix for STFT
        inter64 = inter.astype(np.float64, copy=False)
        b_peak = float(np.max(np.abs(inter64)))
        if b_peak > peak_lin:
            peak_lin = b_peak
        block = np.mean(inter, axis=1, dtype=np.float32) if ch > 1 else inter[:, 0]
        b64 = np.mean(inter64, axis=1) if ch > 1 else inter64[:, 0]
        sum_sq += float(np.sum(inter64 * inter64)) / ch
        total_samples += block.size

        # Short-term 400 ms RMS / peak windows
        pos = 0
        while pos < b64.size:
            take = min(st_win_samples - st_buf_cnt, b64.size - pos)
            seg = b64[pos : pos + take]
            st_buf_sq += float(np.dot(seg, seg))
            st_cur_peak = max(st_cur_peak, float(np.max(np.abs(seg))))
            st_buf_cnt += take
            pos += take
            if st_buf_cnt >= st_win_samples:
                st_rms_list.append(math.sqrt(st_buf_sq / st_buf_cnt))
                st_peak_list.append(st_cur_peak)
                st_buf_sq = 0.0
                st_buf_cnt = 0
                st_cur_peak = 0.0

        # STFT frames
        buf = np.concatenate((carry, block)) if carry.size else block
        if buf.size >= n_fft:
            n_f = (buf.size - n_fft) // hop + 1
            strides = (buf.strides[0] * hop, buf.strides[0])
            frames_view = np.lib.stride_tricks.as_strided(buf, shape=(n_f, n_fft), strides=strides)
            spec = np.fft.rfft(frames_view * win[None, :], axis=1)
            mag = np.abs(spec)
            pwr = mag * mag

            # Band energies per frame
            if np.any(mid_mask):
                mid_e_sum += float(np.sum(np.mean(pwr[:, mid_mask], axis=1)))
            if np.any(hf_16_20_mask):
                hf_16_20_frames.extend(np.mean(pwr[:, hf_16_20_mask], axis=1).tolist())
            if np.any(edge_mask):
                edge_frames.extend(np.mean(pwr[:, edge_mask], axis=1).tolist())

            # Positive log-spectral flux for low vs high bands
            log_low = np.log1p(mag[:, low_mask] * 10.0) if np.any(low_mask) else np.zeros((n_f, 1))
            log_high = np.log1p(mag[:, high_mask] * 10.0) if np.any(high_mask) else np.zeros((n_f, 1))

            if prev_mag_low is not None:
                d_low = np.maximum(0.0, log_low[0] - prev_mag_low)
                d_high = np.maximum(0.0, log_high[0] - prev_mag_high)
                flux_low_list.append(float(np.mean(d_low)))
                flux_high_list.append(float(np.mean(d_high)))
            if n_f > 1:
                dl = np.maximum(0.0, np.diff(log_low, axis=0))
                dh = np.maximum(0.0, np.diff(log_high, axis=0))
                flux_low_list.extend(np.mean(dl, axis=1).tolist())
                flux_high_list.extend(np.mean(dh, axis=1).tolist())

            prev_mag_low = log_low[-1].copy()
            prev_mag_high = log_high[-1].copy()
            n_frames += n_f
            consumed = n_f * hop
            carry = buf[consumed:].copy()
        else:
            carry = buf.copy()

    proc.wait()
    if total_samples == 0:
        return {"error": "no_audio_samples"}

    duration_min = max((total_samples / sample_rate) / 60.0, 1e-6)
    rms_lin = math.sqrt(sum_sq / total_samples)
    rms_dbfs = 20.0 * math.log10(max(rms_lin, EPS))
    peak_dbfs = 20.0 * math.log10(max(peak_lin, EPS))
    crest_db = peak_dbfs - rms_dbfs

    # Dynamic range (400 ms RMS p95 - p10, excluding near-silence < -70 dBFS)
    st_rms = np.asarray(st_rms_list, dtype=np.float64)
    st_db = 20.0 * np.log10(np.maximum(st_rms, EPS))
    audible = st_db[st_db > -70.0]
    dr_db = float(np.percentile(audible, 95) - np.percentile(audible, 10)) if audible.size >= 5 else 0.0

    # Peak density: 400 ms windows within 3 dB of track peak
    st_peaks = np.asarray(st_peak_list, dtype=np.float64)
    hot_thresh = peak_lin * (10.0 ** (-3.0 / 20.0))
    hot_windows = int(np.sum(st_peaks >= hot_thresh))
    hot_ratio = float(hot_windows / max(1, st_peaks.size))

    # Band-wise transient asynchrony (low vs high flux)
    fl = np.asarray(flux_low_list, dtype=np.float64)
    fh = np.asarray(flux_high_list, dtype=np.float64)
    band_async: dict[str, Any] = {"crossover_hz": crossover_hz}
    if fl.size >= 10:
        tl = float(np.median(fl) + 2.5 * np.std(fl))
        th = float(np.median(fh) + 2.5 * np.std(fh))
        l_hit = fl > max(tl, 1e-6)
        h_hit = fh > max(th, 1e-6)
        any_hit = l_hit | h_hit
        n_any = int(np.sum(any_hit))
        low_only = int(np.sum(l_hit & ~h_hit))
        high_only = int(np.sum(h_hit & ~l_hit))
        both = int(np.sum(l_hit & h_hit))
        corr = float(np.corrcoef(fl, fh)[0, 1]) if (np.std(fl) > 0 and np.std(fh) > 0) else 0.0
        band_async.update(
            {
                "low_high_flux_corr": r2(corr, 3),
                "low_only_ratio": r2(low_only / max(1, n_any), 3),
                "high_only_ratio": r2(high_only / max(1, n_any), 3),
                "simultaneous_ratio": r2(both / max(1, n_any), 3),
                "async_ratio": r2((low_only + high_only) / max(1, n_any), 3),
            }
        )

    # High-frequency & Nyquist-edge energy relative to 1-4 kHz mid-band
    mid_mean = mid_e_sum / max(1, n_frames)
    hf_stats: dict[str, Any] = {}
    if hf_16_20_frames:
        hf_arr = np.asarray(hf_16_20_frames, dtype=np.float64)
        hf_stats["band_16k_20k_rel_mid_db"] = r2(10.0 * math.log10(max(float(np.mean(hf_arr)), EPS) / max(mid_mean, EPS)), 1)
        hf_stats["band_16k_20k_p10_floor_rel_mid_db"] = r2(
            10.0 * math.log10(max(float(np.percentile(hf_arr, 10)), EPS) / max(mid_mean, EPS)), 1
        )
    if edge_frames:
        ed_arr = np.asarray(edge_frames, dtype=np.float64)
        hf_stats["band_20k_nyquist_rel_mid_db"] = r2(
            10.0 * math.log10(max(float(np.mean(ed_arr)), EPS) / max(mid_mean, EPS)), 1
        )
        hf_stats["band_20k_nyquist_p95_rel_mid_db"] = r2(
            10.0 * math.log10(max(float(np.percentile(ed_arr, 95)), EPS) / max(mid_mean, EPS)), 1
        )

    return {
        "rms_dbfs": r2(rms_dbfs, 2),
        "peak_dbfs": r2(peak_dbfs, 2),
        "crest_factor_db": r2(crest_db, 2),
        "dynamic_range_p95_p10_db": r2(dr_db, 2),
        "near_peak_window_ratio_3db": r2(hot_ratio, 4),
        "near_peak_windows_per_min": r2(hot_windows / duration_min, 2),
        "band_transients": band_async,
        "high_frequency_profile": hf_stats,
    }


def match_alpha_csv(audio_path: Path, alpha_csv: Path | None, alpha_dir: Path | None, single_track: bool) -> Path | None:
    if alpha_csv is not None and single_track and alpha_csv.is_file():
        return alpha_csv
    if alpha_dir is not None and alpha_dir.is_dir():
        candidates = [
            alpha_dir / f"{audio_path.stem}_alpha.csv",
            alpha_dir / f"{audio_path.name}_alpha.csv",
            alpha_dir / f"{audio_path.stem}.csv",
        ]
        for c in candidates:
            if c.is_file():
                return c
    return None


def run_upsampler_dump_alpha(
    upsampler_bin: Path,
    input_path: Path,
    alpha_dir: Path,
    adaptive_mode: str,
) -> None:
    """Run upsampler in fast double / 1-pass mode to generate --dump-alpha CSVs into alpha_dir."""
    with tempfile.TemporaryDirectory(prefix="upsampler_alpha_out_") as tmp_out:
        cmd = [
            str(upsampler_bin),
            str(input_path),
            tmp_out,
            "--profile",
            "adaptive",
            "--adaptive-mode",
            adaptive_mode,
            "--precision",
            "double",
            "--no-normalize",
            "--dump-alpha",
            str(alpha_dir),
            "-q",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"upsampler --dump-alpha failed (code {res.returncode}):\n{res.stderr}")


def summarize_album(tracks: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 3),
            "min": round(float(np.min(arr)), 3),
            "max": round(float(np.max(arr)), 3),
            "std": round(float(np.std(arr)), 3),
        }

    zeros = [t["alpha"]["zero_ratio"] for t in tracks if "alpha" in t and isinstance(t["alpha"].get("zero_ratio"), (int, float))]
    micros = [t["alpha"]["micro_ratio_0_to_0p1"] for t in tracks if "alpha" in t and isinstance(t["alpha"].get("micro_ratio_0_to_0p1"), (int, float))]
    strong_epm = [
        t["alpha"]["strong_events_ge_0p5"]["per_min"]
        for t in tracks
        if "alpha" in t and isinstance(t["alpha"].get("strong_events_ge_0p5", {}).get("per_min"), (int, float))
    ]
    crests = [t["audio"]["crest_factor_db"] for t in tracks if "audio" in t and isinstance(t["audio"].get("crest_factor_db"), (int, float))]
    asyncs = [
        t["audio"]["band_transients"]["async_ratio"]
        for t in tracks
        if "audio" in t and isinstance(t["audio"].get("band_transients", {}).get("async_ratio"), (int, float))
    ]
    edges = [
        t["audio"]["high_frequency_profile"]["band_20k_nyquist_rel_mid_db"]
        for t in tracks
        if "audio" in t and isinstance(t["audio"].get("high_frequency_profile", {}).get("band_20k_nyquist_rel_mid_db"), (int, float))
    ]

    crest_std = float(np.std(crests)) if len(crests) > 1 else 0.0
    zero_std = float(np.std(zeros)) if len(zeros) > 1 else 0.0
    uniformity = "single_track" if len(tracks) == 1 else ("uniform" if (crest_std < 3.0 and zero_std < 0.15) else "mixed")

    return {
        "track_count": len(tracks),
        "album_consistency": uniformity,
        "alpha_zero_ratio": agg(zeros),
        "alpha_micro_ratio": agg(micros),
        "strong_events_per_min": agg(strong_epm),
        "crest_factor_db": agg(crests),
        "low_high_async_ratio": agg(asyncs),
        "edge_20k_nyquist_rel_mid_db": agg(edges),
    }


def build_ai_prompt(summary: dict[str, Any]) -> str:
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    return (
        "以下はオーディオアップサンプラー `upsampler` の `--dump-alpha` 統計と入力音源の音響指標をまとめた要約 JSON です。\n"
        "このデータをもとに、以下の形式で `config.toml` の推奨設定案を提案してください：\n\n"
        "1. **定常・空間重視（保守案）** の `[dsp]` / `[dsp.adaptive]` TOML スニペット\n"
        "2. **アタック分離重視（攻め案）** の `[dsp]` / `[dsp.adaptive]` TOML スニペット\n"
        "   （※必要であれば `filter_profile = \"linear_sharp\"` / `\"apodizing\"` の方が適しているかも判定してください）\n"
        "3. 各パラメータ（`filter_profile`, `adaptive_mode`, `multiband`, `crossover_hz`, `trans_rolloff`, `pre_attack_ms`, `release_ms`, `smooth_hz`）を選んだ根拠\n"
        "4. A/B 試聴時に注目すべき **タイムスタンプ 3 箇所** と、それぞれの聴き比べポイント\n\n"
        "```json\n"
        f"{payload}\n"
        "```\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize upsampler --dump-alpha CSVs and input audio into a compact AI-ready JSON."
    )
    parser.add_argument("input", type=Path, help="Input audio file or album directory")
    parser.add_argument("--alpha-csv", type=Path, default=None, help="Single --dump-alpha CSV file")
    parser.add_argument("--alpha-dir", type=Path, default=None, help="Directory containing *_alpha.csv files")
    parser.add_argument(
        "--run-upsampler",
        action="store_true",
        help="Automatically run upsampler (--profile adaptive, double, 1-pass) to generate --dump-alpha CSVs",
    )
    parser.add_argument(
        "--upsampler-bin",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "build" / "upsampler",
        help="Path to upsampler CLI binary (default: ./build/upsampler)",
    )
    parser.add_argument(
        "--adaptive-mode",
        default="balanced",
        choices=["balanced", "conservative", "sensitive"],
        help="adaptive_mode used with --run-upsampler (default: balanced)",
    )
    parser.add_argument(
        "--crossover-hz",
        type=float,
        default=2000.0,
        help="Low/high crossover frequency (Hz) for bandwise transient asynchrony analysis (default: 2000)",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write JSON (or prompt) to file instead of stdout")
    parser.add_argument("--prompt", action="store_true", help="Wrap output JSON in a ready-to-paste AI prompt (Workflow 2)")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("error: ffmpeg and ffprobe must be installed and in PATH.", file=sys.stderr)
        return 1

    audio_files = discover_audio_files(args.input)
    if not audio_files:
        print(f"error: no supported audio files found in {args.input}", file=sys.stderr)
        return 1

    tmp_alpha_ctx = None
    alpha_dir = args.alpha_dir
    if args.run_upsampler:
        if not args.upsampler_bin.is_file():
            print(f"error: upsampler binary not found: {args.upsampler_bin}", file=sys.stderr)
            return 1
        tmp_alpha_ctx = tempfile.TemporaryDirectory(prefix="upsampler_alpha_csv_")
        alpha_dir = Path(tmp_alpha_ctx.name)
        print(f"[info] running {args.upsampler_bin.name} --dump-alpha (mode={args.adaptive_mode})...", file=sys.stderr)
        run_upsampler_dump_alpha(args.upsampler_bin, args.input, alpha_dir, args.adaptive_mode)

    try:
        tracks_out: list[dict[str, Any]] = []
        single = len(audio_files) == 1
        missing_alpha = 0
        for af in audio_files:
            meta = probe_audio_metadata(af)
            sr = int(meta.get("sample_rate") or 0)
            ch = int(meta.get("channels") or 0)
            entry: dict[str, Any] = {
                "meta": meta,
                "audio": analyze_audio_signal(af, sr, ch, crossover_hz=args.crossover_hz),
            }
            csv_p = match_alpha_csv(af, args.alpha_csv, alpha_dir, single_track=single)
            if csv_p is not None:
                entry["alpha"] = analyze_alpha_csv(csv_p)
            else:
                missing_alpha += 1
            tracks_out.append(entry)

        if missing_alpha > 0:
            print(
                f"[warn] {missing_alpha}/{len(audio_files)} track(s) had no matching --dump-alpha CSV "
                "(pass --alpha-dir / --alpha-csv or --run-upsampler).",
                file=sys.stderr,
            )

        summary: dict[str, Any] = {
            "schema_version": 1,
            "input": str(args.input),
            "analyzed_adaptive_mode": args.adaptive_mode if args.run_upsampler else "external_csv",
            "album_summary": summarize_album(tracks_out),
            "tracks": tracks_out,
        }

        text = build_ai_prompt(summary) if args.prompt else json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"[info] wrote summary to {args.output}", file=sys.stderr)
        else:
            sys.stdout.write(text)
    finally:
        if tmp_alpha_ctx is not None:
            tmp_alpha_ctx.cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
