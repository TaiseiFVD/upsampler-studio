"""Automated verification tests for the upsampler GUI backend, V2 config I/O, and CLI JSON bridge."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from ui.backend import JobRunner, find_upsampler_binary, inspect_input
from ui.config_io import (
    BUILTIN_PRESETS,
    delete_user_preset,
    list_user_presets,
    load_toml_config,
    save_toml_config,
    save_user_preset,
)
from ui.models import (
    DEFAULT_TAP_LENGTH,
    DSD_LPF_PASSBAND_PRESETS,
    UpsamplerConfig,
    apply_dsd_lpf_preset,
    default_output_dir,
    discover_audio_dirs,
    match_dsd_lpf_preset,
    output_dir_for_discovered,
)


def _write_test_wav(path: Path, sample_rate: int = 44100, seconds: float = 0.5, freq: float = 1000.0) -> None:
    n_frames = int(sample_rate * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(round(0.45 * 32767 * math.sin(2.0 * math.pi * freq * i / sample_rate)))
            frames.extend(struct.pack("<hh", val, val))
        wf.writeframes(frames)


class TestUiBackend(unittest.TestCase):
    def test_imports_all_ui_modules(self) -> None:
        import ui.backend
        import ui.config_io
        import ui.inspector_panel
        import ui.main_frame
        import ui.models
        import ui.monitor_panel
        import ui.queue_panel
        import ui.settings_panel
        import ui.sysmon
        import ui.theme
        import ui.widgets

        self.assertTrue(hasattr(ui.main_frame, "MainFrame"))
        self.assertTrue(hasattr(ui.monitor_panel, "SystemMonitorPanel"))
        for name, preset in BUILTIN_PRESETS.items():
            self.assertEqual(preset.validate(), [], f"builtin preset '{name}' failed validation")

    def test_system_monitor_sampling(self) -> None:
        import os
        import time
        from ui.sysmon import SystemMonitor

        mon = SystemMonitor()
        time.sleep(0.05)
        s = mon.sample(child_pid=os.getpid())
        self.assertGreaterEqual(s.cpu_percent, 0.0)
        self.assertLessEqual(s.cpu_percent, 100.0)
        self.assertGreater(s.mem_total_gb, 0.0)
        self.assertGreaterEqual(s.mem_used_gb, 0.0)
        self.assertGreaterEqual(s.mem_percent, 0.0)
        self.assertLessEqual(s.mem_percent, 100.0)
        self.assertIsNotNone(s.proc_rss_gb)
        assert s.proc_rss_gb is not None
        self.assertGreater(s.proc_rss_gb, 0.0)

    def test_config_roundtrip_and_v2_validation(self) -> None:
        root_toml = Path(__file__).resolve().parent.parent / "config.toml"
        cfg = load_toml_config(root_toml)
        self.assertEqual(cfg.validate(), [])
        self.assertEqual(cfg.output_format, "flac")
        self.assertEqual(cfg.sample_format, "int")
        self.assertEqual(cfg.bit_depth, 24)
        self.assertEqual(cfg.flac_compression_level, 5)
        self.assertEqual(cfg.target_rate_44k, 176400)
        self.assertEqual(cfg.target_rate_48k, 192000)
        self.assertEqual(cfg.precision, "dd107")
        self.assertEqual(cfg.tap_length, DEFAULT_TAP_LENGTH)
        self.assertEqual(cfg.headroom_db, 0.0)
        self.assertEqual(cfg.filter_profile, "linear_sharp")
        self.assertEqual(cfg, UpsamplerConfig())

        with tempfile.TemporaryDirectory() as td:
            out_toml = Path(td) / "saved.toml"
            for prec in ("double", "dd107", "fp128", "fp256"):
                cfg.precision = prec
                cfg.filter_profile = "apodizing"
                cfg.dither = "tpdf"
                cfg.tap_length = 65536
                cfg.target_rate_44k = 705600
                cfg.target_rate_48k = 768000
                cfg.headroom_db = -3.5
                cfg.flac_compression_level = 8
                cfg.normalize_peaks = False
                save_toml_config(cfg, out_toml)
                self.assertEqual(load_toml_config(out_toml), cfg)
            self.assertTrue(UpsamplerConfig(flac_compression_level=-1).validate())
            self.assertTrue(UpsamplerConfig(flac_compression_level=9).validate())

            # Legacy TOML containing removed system.max_memory_gb must load cleanly without error
            legacy_toml = Path(td) / "legacy.toml"
            legacy_toml.write_text(
                "[system]\nmax_memory_gb = 0.01\nthreads = 4\n",
                encoding="utf-8",
            )
            legacy_cfg = load_toml_config(legacy_toml)
            self.assertEqual(legacy_cfg.validate(), [])
            self.assertEqual(legacy_cfg.threads, 4)
            for fmt, bd, sf in (
                ("flac", 24, "int"),
                ("flac", 32, "int"),
                ("wav", 24, "int"),
                ("wav", 32, "int"),
                ("wav", 32, "float"),
                ("wav", 64, "float"),
                ("wv", 24, "int"),
                ("wv", 32, "int"),
                ("wv", 32, "float"),
            ):
                cfg.output_format = fmt
                cfg.bit_depth = bd
                cfg.sample_format = sf
                self.assertEqual(cfg.validate(), [])
                save_toml_config(cfg, out_toml)
                self.assertEqual(load_toml_config(out_toml), cfg)

        # Invalid combinations: FLAC float, WavPack 64-bit float, WavPack 16-bit int, tap_length in {1,2} / <0, headroom_db > 0
        self.assertTrue(UpsamplerConfig(output_format="flac", bit_depth=32, sample_format="float").validate())
        self.assertTrue(UpsamplerConfig(output_format="wv", bit_depth=64, sample_format="float").validate())
        self.assertTrue(UpsamplerConfig(output_format="wv", bit_depth=16, sample_format="int").validate())
        self.assertEqual(UpsamplerConfig(tap_length=0).validate(), [])  # Step 2: full-track length enabled
        self.assertTrue(UpsamplerConfig(tap_length=2).validate())
        self.assertTrue(UpsamplerConfig(tap_length=-1).validate())
        self.assertTrue(UpsamplerConfig(headroom_db=0.5).validate())
        self.assertTrue(UpsamplerConfig(pass1_mode="invalid").validate())
        self.assertEqual(UpsamplerConfig(pass1_mode="fast_double").validate(), [])

        # Fixed 10B tap limit is lifted (no artificial cap)
        self.assertEqual(UpsamplerConfig(tap_length=25_000_000_000).validate(), [])

        # Advisory warnings check (16x FLAC + 32-bit FLAC + large tap_length > 1,000,000)
        adv = UpsamplerConfig(
            output_format="flac",
            bit_depth=32,
            sample_format="int",
            target_rate_44k=705600,
            tap_length=10_000_000,
        ).advisory_warnings()
        self.assertEqual(len(adv), 3)

        bad = UpsamplerConfig(
            threads=-1,
            target_rate_44k=44100,
            stopband_db=40.0,
            dsd_lowpass_hz=40000.0,
            dsd_transition_hz=45000.0,
            target_peak_dbfs=1.0,
        )
        errs = bad.validate()
        self.assertGreaterEqual(len(errs), 5)

    def test_dsd_passband_presets_and_gain_toggle(self) -> None:
        cfg = UpsamplerConfig()
        # Default: lowpass_hz=40000, transition_hz=4000 -> passband edge 36 kHz (index 2)
        self.assertEqual(match_dsd_lpf_preset(cfg.dsd_lowpass_hz, cfg.dsd_transition_hz), 2)
        # Passband-edge anchored linkage with custom transition_hz (5000 Hz)
        cfg.dsd_transition_hz = 5000.0
        for idx, pb in ((0, 24000.0), (1, 30000.0), (3, 50000.0)):
            apply_dsd_lpf_preset(cfg, pb)
            self.assertEqual(cfg.dsd_lowpass_hz, pb + 5000.0)
            self.assertEqual(match_dsd_lpf_preset(cfg.dsd_lowpass_hz, cfg.dsd_transition_hz), idx)
            self.assertEqual(cfg.validate(), [])
        # Custom passband returns final "Custom" index
        cfg.dsd_lowpass_hz = 47500.0
        self.assertEqual(
            match_dsd_lpf_preset(cfg.dsd_lowpass_hz, cfg.dsd_transition_hz),
            len(DSD_LPF_PASSBAND_PRESETS) - 1,
        )

    def test_presets_crud(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "presets"
            cfg = UpsamplerConfig(
                output_format="wv",
                target_rate_44k=705600,
                filter_profile="apodizing",
                headroom_db=-3.0,
                threads=4,
            )
            saved = save_user_preset("My 16x WavPack Preset", cfg, presets_dir=pdir)
            self.assertTrue(saved.is_file())
            listed = list_user_presets(presets_dir=pdir)
            self.assertIn("My 16x WavPack Preset", listed)
            loaded = load_toml_config(listed["My 16x WavPack Preset"])
            self.assertEqual(loaded, cfg)
            self.assertTrue(delete_user_preset("My 16x WavPack Preset", presets_dir=pdir))
            self.assertNotIn("My 16x WavPack Preset", list_user_presets(presets_dir=pdir))

    def test_default_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            alb = Path(td) / "MyAlbum"
            alb.mkdir()
            self.assertEqual(default_output_dir(alb, mode="sibling"), alb.parent / "MyAlbum_upsampled")
            base = Path(td) / "OutBase"
            self.assertEqual(default_output_dir(alb, mode="base", base_dir=base, suffix="_hi"), base / "MyAlbum_hi")

    def test_recursive_subfolder_discovery_and_output_mirroring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "MusicLib"
            d1 = root / "ArtistA" / "Album1" / "Disc 1"
            d2 = root / "ArtistA" / "Album1" / "Disc 2"
            d10 = root / "ArtistA" / "Album1" / "Disc 10"
            d_top = root / "ArtistB" / "Single"
            d_bonus = d_top / "Bonus"
            d_w64 = root / "ArtistC" / "MasterW64"
            d_wv = root / "ArtistC" / "MasterWV"
            d_hidden = root / ".hidden"
            d_empty = root / "EmptyDir"
            for d in (d1, d2, d10, d_top, d_bonus, d_w64, d_wv, d_hidden, d_empty):
                d.mkdir(parents=True)

            (d1 / "01.flac").write_bytes(b"")
            (d2 / "01.wav").write_bytes(b"")
            (d10 / "01.dsf").write_bytes(b"")
            (d_top / "01.flac").write_bytes(b"")
            (d_bonus / "02.dff").write_bytes(b"")
            (d_w64 / "01.w64").write_bytes(b"")
            (d_wv / "01.wv").write_bytes(b"")
            (d_hidden / "secret.wav").write_bytes(b"")
            (d_empty / "notes.txt").write_text("hi", encoding="utf-8")

            found = discover_audio_dirs(root)
            self.assertEqual(
                found,
                [
                    d1.resolve(),
                    d2.resolve(),
                    d10.resolve(),
                    d_top.resolve(),
                    d_bonus.resolve(),
                    d_w64.resolve(),
                    d_wv.resolve(),
                ],
            )

            self.assertEqual(
                output_dir_for_discovered(d1, drop_root=root, mode="sibling"),
                root.parent / "MusicLib_upsampled" / "ArtistA" / "Album1" / "Disc 1",
            )
            base = Path(td) / "OutBase"
            self.assertEqual(
                output_dir_for_discovered(d_bonus, drop_root=root, mode="base", base_dir=base),
                base / "MusicLib_upsampled" / "ArtistB" / "Single" / "Bonus",
            )
            self.assertEqual(
                output_dir_for_discovered(d1, drop_root=d1, mode="sibling"),
                d1.parent / "Disc 1_upsampled",
            )

    def test_inspect_and_progress_runner_end_to_end(self) -> None:
        binary = find_upsampler_binary()
        self.assertIsNotNone(binary, "build/upsampler must be built before running UI backend tests")
        assert binary is not None

        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "TestAlbum"
            out_dir = Path(td) / "TestAlbum_out"
            in_dir.mkdir()
            _write_test_wav(in_dir / "01_tone.wav", seconds=0.5, freq=440.0)
            _write_test_wav(in_dir / "02_tone.wav", seconds=0.5, freq=880.0)

            from PIL import Image

            Image.new("RGB", (64, 64), color=(40, 120, 220)).save(in_dir / "cover.jpg")

            # 1) Default V2 input-rate 16384 tap inspection at 4x default (65,537 taps), 8x (131,073 taps) and 16x (262,145 taps)
            ins_4x = inspect_input(binary, in_dir, UpsamplerConfig())
            self.assertEqual(ins_4x.tracks[0].out_rate, 176400)
            self.assertEqual(ins_4x.tracks[0].ratio, 4)
            self.assertEqual(ins_4x.tracks[0].taps, 65_537)
            self.assertEqual(ins_4x.tracks[0].estimated_tap_length_out, 65_537)
            self.assertEqual(ins_4x.tracks[0].backend, "overlap_save")
            self.assertEqual(ins_4x.tracks[0].fft_size, 1_048_576)
            self.assertGreater(ins_4x.tracks[0].chunk_out_frames, 0)
            self.assertEqual(ins_4x.tracks[0].chunk_out_frames % 4, 0)
            self.assertGreater(ins_4x.tracks[0].chunk_count, 0)
            self.assertGreater(ins_4x.tracks[0].estimated_dsp_ram_mb, 0.0)
            self.assertGreater(ins_4x.tracks[0].estimated_peak_ram_mb, 0.0)
            self.assertEqual(ins_4x.pass1_mode, "exact")
            self.assertFalse(ins_4x.ram_warning)

            ins_8x = inspect_input(binary, in_dir, UpsamplerConfig(target_rate_44k=352800))
            self.assertEqual(ins_8x.tracks[0].taps, 131_073)
            self.assertFalse(ins_8x.ram_warning)

            cfg_16x = UpsamplerConfig(
                output_format="wv",
                target_rate_44k=705600,
                tap_length=DEFAULT_TAP_LENGTH,
                headroom_db=-3.0,
            )
            ins_16x = inspect_input(binary, in_dir, cfg_16x)
            self.assertTrue(ins_16x.is_directory)
            self.assertEqual(ins_16x.track_count, 2)
            self.assertEqual(ins_16x.artwork.source, "file")
            self.assertIn("cover.jpg", ins_16x.external_artworks)
            self.assertEqual(ins_16x.tracks[0].in_rate, 44100)
            self.assertEqual(ins_16x.tracks[0].out_rate, 705600)
            self.assertEqual(ins_16x.tracks[0].ratio, 16)
            self.assertEqual(ins_16x.tracks[0].taps, 262_145)
            self.assertEqual(ins_16x.tracks[0].estimated_tap_length_out, 262_145)
            self.assertGreater(ins_16x.tracks[0].estimated_bytes, 0)
            self.assertGreater(ins_16x.available_ram_bytes, 0)
            self.assertAlmostEqual(ins_16x.headroom_db, -3.0)

            # 1b) 16x 32-bit FLAC compatibility warnings in --inspect-json
            ins_flac16 = inspect_input(
                binary,
                in_dir,
                UpsamplerConfig(
                    output_format="flac",
                    sample_format="int",
                    bit_depth=32,
                    target_rate_44k=705600,
                ),
            )
            self.assertFalse(ins_flac16.has_plan_errors)
            self.assertTrue(any("655,350" in w for w in ins_flac16.warnings))
            self.assertTrue(any("32-bit integer FLAC" in w for w in ins_flac16.warnings))

            # 2) Legacy large tap_length (> 1,000,000) migration warning in --inspect-json
            ins_legacy_tap = inspect_input(binary, in_dir, UpsamplerConfig(tap_length=10_000_000))
            self.assertEqual(ins_legacy_tap.estimated_tap_length_out, 40_000_001)
            self.assertTrue(any("tap_length" in w for w in ins_legacy_tap.warnings))
            self.assertTrue(any("Large tap_length migration detail" in w for w in ins_legacy_tap.warnings))

            # 2b) Compare estimated RAM across double < dd107 < fp128 < fp256
            est = {}
            for prec in ("double", "dd107", "fp128", "fp256"):
                est[prec] = inspect_input(
                    binary, in_dir, UpsamplerConfig(precision=prec)
                ).tracks[0].estimated_bytes
            self.assertLess(est["double"], est["dd107"])
            self.assertLess(est["dd107"], est["fp128"])
            self.assertLess(est["fp128"], est["fp256"])

            # 2c) End-to-end short clip through fp128 and fp256 album pipelines (default .flac 24-bit int 4x)
            short_dir = Path(td) / "ShortClip"
            short_dir.mkdir()
            _write_test_wav(short_dir / "s.wav", seconds=0.05, freq=1000.0)
            for prec in ("fp128", "fp256"):
                out_mp = Path(td) / f"Short_{prec}"
                ev_mp: list[dict] = []
                rc_mp = JobRunner(binary).run(
                    short_dir,
                    out_mp,
                    UpsamplerConfig(precision=prec, tap_length=2048),
                    on_event=ev_mp.append,
                )
                self.assertEqual(rc_mp, 0)
                self.assertEqual(ev_mp[-1]["event"], "done")
                self.assertTrue((out_mp / "s.flac").is_file())

            # 2d) End-to-end verification of all 9 output formats at 16x (705.6 kHz)!
            #     (FLAC 24/32 int, WAV 24/32 int, WAV 32/64 float, WavPack 24/32 int, WavPack 32 float)
            for fmt, bd, sf, ext in (
                ("flac", 24, "int", ".flac"),
                ("flac", 32, "int", ".flac"),
                ("wav", 24, "int", ".wav"),
                ("wav", 32, "int", ".wav"),
                ("wav", 32, "float", ".wav"),
                ("wav", 64, "float", ".wav"),
                ("wv", 24, "int", ".wv"),
                ("wv", 32, "int", ".wv"),
                ("wv", 32, "float", ".wv"),
            ):
                out_fmt_dir = Path(td) / f"Out16x_{fmt}_{bd}_{sf}"
                ev_fmt: list[dict] = []
                rc_fmt = JobRunner(binary).run(
                    short_dir,
                    out_fmt_dir,
                    UpsamplerConfig(
                        precision="double",
                        output_format=fmt,
                        bit_depth=bd,
                        sample_format=sf,
                        target_rate_44k=705600,
                        dither="tpdf" if sf == "int" else "none",
                        headroom_db=-1.5,
                        tap_length=2048,
                    ),
                    on_event=ev_fmt.append,
                )
                self.assertEqual(rc_fmt, 0, f"failed for 16x {fmt} {bd}-bit {sf}")
                out_file = out_fmt_dir / f"s{ext}"
                self.assertTrue(out_file.is_file(), f"missing {out_file}")
                # Ensure upsampler can re-inspect every generated 705.6 kHz output format!
                re_ins = inspect_input(binary, out_file, UpsamplerConfig(target_rate_44k=705600))
                self.assertEqual(re_ins.track_count, 1)
                self.assertEqual(re_ins.tracks[0].in_rate, 705600)
                self.assertEqual(re_ins.tracks[0].mode, "skip")
                self.assertFalse(re_ins.has_plan_errors)
                if fmt == "flac":
                    import shutil
                    import subprocess

                    if shutil.which("flac"):
                        r_flac = subprocess.run(["flac", "-t", "-s", str(out_file)], capture_output=True)
                        self.assertEqual(r_flac.returncode, 0, f"flac -t failed for 16x {bd}-bit FLAC")
                    if shutil.which("ffprobe"):
                        r_ff = subprocess.run(
                            [
                                "ffprobe",
                                "-v",
                                "error",
                                "-select_streams",
                                "a:0",
                                "-show_entries",
                                "stream=sample_rate,channels",
                                "-of",
                                "default=noprint_wrappers=1",
                                str(out_file),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(r_ff.returncode, 0, f"ffprobe failed for 16x {bd}-bit FLAC")
                        self.assertIn("sample_rate=705600", r_ff.stdout)

            # 3) Full 2-pass 16x WavPack execution (fast_double) with -3.0 dB headroom and live chunk JSON progress events
            cfg_16x.pass1_mode = "fast_double"
            events: list[dict] = []
            runner = JobRunner(binary)
            rc = runner.run(in_dir, out_dir, cfg_16x, on_event=events.append)
            self.assertEqual(rc, 0)

            kinds = [e["event"] for e in events]
            self.assertIn("start", kinds)
            self.assertIn("track_start", kinds)
            self.assertIn("track_progress", kinds)
            tp_evs = [e for e in events if e["event"] == "track_progress"]
            self.assertIn("chunk", tp_evs[0])
            self.assertIn("chunks", tp_evs[0])
            self.assertIn("album_peak", kinds)
            self.assertIn("write_flac", kinds)
            self.assertIn("track_done", kinds)
            self.assertIn("artwork_copied", kinds)
            self.assertEqual(kinds[-1], "done")
            # Ensure no leftover .part files exist in output directory
            self.assertEqual(list(out_dir.glob("*.part")), [])

            self.assertTrue((out_dir / "01_tone.wv").is_file())
            self.assertTrue((out_dir / "02_tone.wv").is_file())
            self.assertTrue((out_dir / "cover.jpg").is_file())

            # 4) Re-inspect and re-process the converted 705.6 kHz WavPack output
            ins_wv = inspect_input(binary, out_dir, cfg_16x)
            self.assertEqual(ins_wv.track_count, 2)
            self.assertEqual(ins_wv.tracks[0].in_rate, 705600)
            self.assertEqual(ins_wv.tracks[0].out_rate, 705600)
            self.assertEqual(ins_wv.tracks[0].mode, "skip")
            self.assertFalse(ins_wv.has_plan_errors)

            out_dir2 = Path(td) / "TestAlbum_reout"
            events2: list[dict] = []
            rc2 = JobRunner(binary).run(out_dir, out_dir2, cfg_16x, on_event=events2.append)
            self.assertEqual(rc2, 0)
            self.assertEqual(events2[-1]["event"], "done")
            self.assertTrue((out_dir2 / "01_tone.wv").is_file())

    def test_phase2b_adaptive_config_inspect_and_cli(self) -> None:
        import subprocess

        binary = find_upsampler_binary()
        self.assertIsNotNone(binary)
        assert binary is not None

        # TOML roundtrip & validation for adaptive fields
        with tempfile.TemporaryDirectory() as td:
            cfg = UpsamplerConfig(
                filter_profile="adaptive",
                adaptive_mode="sensitive",
                adaptive_trans_rolloff="strict",
                adaptive_trans_passband_hz=19500.0,
                adaptive_stat_poly_taps=2049,
                adaptive_trans_poly_taps=0,
                adaptive_pre_attack_ms=12.0,
                adaptive_release_ms=35.0,
                adaptive_smooth_hz=80.0,
                adaptive_multiband=True,
                adaptive_crossover_hz=2500.0,
            )
            self.assertEqual(cfg.validate(), [])
            adv = cfg.advisory_warnings()
            self.assertTrue(any("stat_poly_taps" in w for w in adv))
            self.assertTrue(any("strict" in w for w in adv))

            p = Path(td) / "adaptive.toml"
            save_toml_config(cfg, p)
            self.assertEqual(load_toml_config(p), cfg)

            self.assertTrue(UpsamplerConfig(adaptive_mode="bad").validate())
            self.assertTrue(UpsamplerConfig(adaptive_trans_rolloff="bad").validate())
            self.assertTrue(UpsamplerConfig(adaptive_stat_poly_taps=16).validate())
            self.assertTrue(UpsamplerConfig(adaptive_crossover_hz=50.0).validate())

            # --inspect-json for adaptive (nyquist_20k default & strict)
            in_dir = Path(td) / "AdaptiveIn"
            in_dir.mkdir()
            _write_test_wav(in_dir / "01.wav", sample_rate=44100, seconds=0.25, freq=1000.0)

            ins_nyq = inspect_input(binary, in_dir, UpsamplerConfig(filter_profile="adaptive"))
            self.assertEqual(ins_nyq.filter_profile, "adaptive")
            self.assertEqual(ins_nyq.tracks[0].adaptive_stat_poly_taps, 1025)
            self.assertEqual(ins_nyq.tracks[0].adaptive_trans_poly_taps, 109)
            self.assertEqual(ins_nyq.tracks[0].adaptive_trans_rolloff, "nyquist_20k")
            self.assertAlmostEqual(ins_nyq.tracks[0].adaptive_a_eff_db, 150.0)
            self.assertTrue(ins_nyq.tracks[0].adaptive_override_note)
            self.assertFalse(ins_nyq.tracks[0].adaptive_bypassed)

            ins_str = inspect_input(
                binary,
                in_dir,
                UpsamplerConfig(filter_profile="adaptive", adaptive_trans_rolloff="strict"),
            )
            self.assertEqual(ins_str.tracks[0].adaptive_trans_poly_taps, 215)
            self.assertEqual(ins_str.tracks[0].adaptive_trans_rolloff, "strict")

            # CLI --profile adaptive --adaptive-mode balanced --dump-alpha
            out_dir = Path(td) / "AdaptiveOut"
            alpha_csv = Path(td) / "alpha.csv"
            r = subprocess.run(
                [
                    str(binary),
                    str(in_dir / "01.wav"),
                    str(out_dir),
                    "--profile",
                    "adaptive",
                    "--adaptive-mode",
                    "balanced",
                    "--precision",
                    "double",
                    "--dump-alpha",
                    str(alpha_csv),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((out_dir / "01.flac").is_file())
            self.assertTrue(alpha_csv.is_file())
            first_line = alpha_csv.read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(first_line, "time_sec,input_sample,alpha")


if __name__ == "__main__":
    unittest.main(verbosity=2)
