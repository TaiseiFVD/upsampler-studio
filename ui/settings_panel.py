"""Settings and preset management panel covering all V2 Phase 1 config.toml parameters."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import wx
from wx.lib.scrolledpanel import ScrolledPanel

from .backend import get_system_ram_gb
from .config_io import (
    BUILTIN_PRESETS,
    delete_user_preset,
    list_user_presets,
    load_toml_config,
    load_ui_prefs,
    save_toml_config,
    save_ui_prefs,
    save_user_preset,
)
from .models import (
    ADAPTIVE_MODE_OPTIONS,
    ADAPTIVE_ROLLOFF_OPTIONS,
    DEFAULT_TAP_LENGTH,
    DITHER_OPTIONS,
    DSD_LPF_PASSBAND_PRESETS,
    FILTER_PROFILE_OPTIONS,
    FLAC_SUBSET_MAX_RATE,
    OUTPUT_FORMAT_OPTIONS,
    PASS1_MODE_OPTIONS,
    PRECISION_OPTIONS,
    RATE_44K_OPTIONS,
    RATE_48K_OPTIONS,
    UI_SPIN_MAX_TAP_LENGTH,
    UpsamplerConfig,
    match_dsd_lpf_preset,
)
from .theme import Palette, make_bold_font

_FLAC_SAMPLE_MODES: list[tuple[str, int, str]] = [
    ("24-bit 整数 (int / 高互換)", 24, "int"),
    ("32-bit 整数 (int / フル精度・libFLAC 1.4+)", 32, "int"),
]

_WAV_SAMPLE_MODES: list[tuple[str, int, str]] = [
    ("24-bit 整数 (PCM int)", 24, "int"),
    ("32-bit 整数 (PCM int)", 32, "int"),
    ("32-bit 浮動小数点 (IEEE float)", 32, "float"),
    ("64-bit 浮動小数点 (IEEE double)", 64, "float"),
]

_WV_SAMPLE_MODES: list[tuple[str, int, str]] = [
    ("32-bit 浮動小数点 (IEEE float / ロスレス圧縮・既定)", 32, "float"),
    ("32-bit 整数 (int / ロスレス圧縮・フル精度)", 32, "int"),
    ("24-bit 整数 (int / ロスレス圧縮・高互換)", 24, "int"),
]

# DSD LPF passband-edge presets (anchored at passband edge fp; lowpass_hz = fp + transition_hz)
_DSD_LPF_PRESETS = DSD_LPF_PASSBAND_PRESETS

_TAP_QUICK_PRESETS: list[tuple[str, int | None]] = [
    ("実用標準 16,384 (16倍時 262,145タップ)", 16384),
    ("高分解能 65,536 (16倍時 1,048,577タップ)", 65536),
    ("超長 625,000 (16倍時 10,000,001タップ)", 625000),
    ("曲全体長 0 (トラック別完全長 / 2*L*N+1タップ)", 0),
    ("カスタム指定", None),
]


class SettingsPanel(ScrolledPanel):
    """Scrollable settings form for all config.toml options, presets, and output dir rules."""

    def __init__(
        self,
        parent: wx.Window,
        palette: Palette,
        on_config_changed: Callable[[UpsamplerConfig], None],
        on_output_rule_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent, style=wx.TAB_TRAVERSAL | wx.VSCROLL)
        self._palette = palette
        self._on_config_changed = on_config_changed
        self._on_output_rule_changed = on_output_rule_changed
        self._suppress_events = False
        self._user_presets: dict[str, Path] = {}
        self._editable_controls: list[wx.Window] = []
        self._last_toml_dir: str = ""
        self._override_tap_length: int | None = None  # Preserves out-of-spin-range / 0 values from TOML until edited
        self._adaptive_extra: dict[str, float | int] = {
            "adaptive_trans_passband_hz": 20000.0,
            "adaptive_trans_poly_taps": 0,
            "adaptive_pre_attack_ms": 2.5,
            "adaptive_release_ms": 12.0,
            "adaptive_smooth_hz": 100.0,
            "adaptive_crossover_hz": 2000.0,
        }

        self._build_ui()
        self._reload_presets()
        self.set_config(UpsamplerConfig(), notify=False)
        self.SetupScrolling(scroll_x=False, scroll_y=True, rate_y=20)

    def _register(self, ctrl: wx.Window) -> wx.Window:
        self._editable_controls.append(ctrl)
        return ctrl

    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)
        pad = self.FromDIP(8)

        # ---- Presets & TOML I/O ----
        preset_box = wx.StaticBox(self, label="プリセット / TOML設定ファイル")
        preset_sizer = wx.StaticBoxSizer(preset_box, wx.VERTICAL)

        row_p1 = wx.BoxSizer(wx.HORIZONTAL)
        self.preset_choice = self._register(wx.Choice(self))
        self.preset_choice.Bind(wx.EVT_CHOICE, self._on_preset_selected)
        self.btn_save_preset = self._register(wx.Button(self, label="保存", size=(self.FromDIP(58), -1)))
        self.btn_save_preset.SetToolTip("現在の設定をユーザープリセットとして保存")
        self.btn_save_preset.Bind(wx.EVT_BUTTON, self._on_save_preset)
        self.btn_del_preset = self._register(wx.Button(self, label="削除", size=(self.FromDIP(58), -1)))
        self.btn_del_preset.SetToolTip("選択中のユーザープリセットを削除")
        self.btn_del_preset.Bind(wx.EVT_BUTTON, self._on_delete_preset)
        row_p1.Add(self.preset_choice, 1, wx.EXPAND | wx.RIGHT, 4)
        row_p1.Add(self.btn_save_preset, 0, wx.RIGHT, 4)
        row_p1.Add(self.btn_del_preset, 0)

        row_p2 = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_load_toml = self._register(wx.Button(self, label="TOML読込..."))
        self.btn_load_toml.Bind(wx.EVT_BUTTON, self._on_load_toml)
        self.btn_save_toml = self._register(wx.Button(self, label="TOML書出..."))
        self.btn_save_toml.Bind(wx.EVT_BUTTON, self._on_save_toml)
        self.btn_reset = self._register(wx.Button(self, label="既定に戻す"))
        self.btn_reset.Bind(wx.EVT_BUTTON, self._on_reset_defaults)
        row_p2.Add(self.btn_load_toml, 1, wx.EXPAND | wx.RIGHT, 4)
        row_p2.Add(self.btn_save_toml, 1, wx.EXPAND | wx.RIGHT, 4)
        row_p2.Add(self.btn_reset, 0)

        preset_sizer.Add(row_p1, 0, wx.EXPAND | wx.ALL, 4)
        preset_sizer.Add(row_p2, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 4)
        root.Add(preset_sizer, 0, wx.EXPAND | wx.ALL, pad)

        # ---- [output] ----
        out_box = wx.StaticBox(self, label="出力フォーマット [output]")
        out_sizer = wx.StaticBoxSizer(out_box, wx.VERTICAL)
        out_grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=10)
        out_grid.AddGrowableCol(1, 1)

        out_grid.Add(wx.StaticText(self, label="出力コンテナ (format):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.format_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "FLAC (既定・ロスレス圧縮 level 0〜8 / 整数のみ)",
                    "WAV / RF64 (無圧縮 / 整数・浮動小数点対応)",
                    "WavPack (.wv / ロスレス圧縮 / 32f・24/32i・APEv2 16MB対応)",
                ],
            )
        )
        self.format_choice.Bind(wx.EVT_CHOICE, self._on_format_changed)
        out_grid.Add(self.format_choice, 1, wx.EXPAND)

        out_grid.Add(wx.StaticText(self, label="ビット深度・サンプル形式:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.sample_mode_choice = self._register(wx.Choice(self, choices=[]))
        self.sample_mode_choice.Bind(wx.EVT_CHOICE, self._on_sample_mode_changed)
        out_grid.Add(self.sample_mode_choice, 1, wx.EXPAND)

        out_grid.Add(wx.StaticText(self, label="FLAC 圧縮レベル (0〜8):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.flac_comp_spin = self._register(wx.SpinCtrl(self, min=0, max=8, initial=5))
        self.flac_comp_spin.SetToolTip(
            "FLAC 出力時のロスレス圧縮レベル (0=無圧縮・最速 / 5=既定バランス / 8=最大圧縮)。\n"
            "※ すべてのレベルで完全可逆（PCM ビット一致）であり、再生互換性には影響しません。WavPack/WAV では無視されます。"
        )
        self.flac_comp_spin.Bind(wx.EVT_SPINCTRL, self._on_any_change)
        out_grid.Add(self.flac_comp_spin, 1, wx.EXPAND)

        out_grid.Add(wx.StaticText(self, label="44.1kHz系 出力レート:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.rate_44k = self._register(
            wx.Choice(
                self,
                choices=[
                    "88.2 kHz (88200 / 2x)",
                    "176.4 kHz (176400 / 4x 既定)",
                    "352.8 kHz (352800 / 8x)",
                    "705.6 kHz (705600 / 16x)",
                ],
            )
        )
        self.rate_44k.SetToolTip(
            "44.1kHz系ターゲットレート (既定: 176.4 kHz / 4倍)。\n"
            "※ 16倍 (705.6 kHz) 時の Phase 1 実効曲長目安 (24 GB RAM 環境): PCM dd107 約 25 分 / fp256 約 12 分 (Phase 2 ストリーミング化で解消予定)。"
        )
        self.rate_44k.Bind(wx.EVT_CHOICE, self._on_any_change)
        out_grid.Add(self.rate_44k, 1, wx.EXPAND)

        out_grid.Add(wx.StaticText(self, label="48kHz系 出力レート:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.rate_48k = self._register(
            wx.Choice(
                self,
                choices=[
                    "96 kHz (96000 / 2x)",
                    "192 kHz (192000 / 4x 既定)",
                    "384 kHz (384000 / 8x)",
                    "768 kHz (768000 / 16x)",
                ],
            )
        )
        self.rate_48k.SetToolTip(
            "48kHz系ターゲットレート (既定: 192 kHz / 4倍)。\n"
            "※ 16倍 (768 kHz) 時の Phase 1 実効曲長目安 (24 GB RAM 環境): PCM dd107 約 25 分 / fp256 約 12 分 (Phase 2 ストリーミング化で解消予定)。"
        )
        self.rate_48k.Bind(wx.EVT_CHOICE, self._on_any_change)
        out_grid.Add(self.rate_48k, 1, wx.EXPAND)

        out_grid.Add(wx.StaticText(self, label="ダウンサンプリング:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.allow_downsample_cb = self._register(
            wx.CheckBox(self, label="整数比 PCM ダウンサンプリングを許可 (例: 384→192kHz / 352.8→176.4kHz)")
        )
        self.allow_downsample_cb.SetToolTip(
            "オフ (既定): 入力レートが出力レート以上の場合はフィルタをバイパスし入力レートを維持します。\n"
            "オン: 入力レートが出力レートの整数倍 (2x/4x/8x) の場合、零位相アンチエイリアシング LPF でダウンサンプリングします。"
        )
        self.allow_downsample_cb.Bind(wx.EVT_CHECKBOX, self._on_any_change)
        out_grid.Add(self.allow_downsample_cb, 1, wx.EXPAND)

        out_grid.Add(wx.StaticText(self, label="量子化ディザ (整数のみ):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.dither_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "none (最近接偶数丸め RNE・ノイズシェーピング無し)",
                    "tpdf (±1 LSB フラットTPDFディザ)",
                ],
            )
        )
        self.dither_choice.Bind(wx.EVT_CHOICE, self._on_any_change)
        out_grid.Add(self.dither_choice, 1, wx.EXPAND)

        self.fmt_note = wx.StaticText(self, label="")
        self.fmt_note.SetForegroundColour(self._palette.muted_fg)

        out_sizer.Add(out_grid, 0, wx.EXPAND | wx.ALL, 6)
        out_sizer.Add(self.fmt_note, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        root.Add(out_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        # ---- [dsp] ----
        dsp_box = wx.StaticBox(self, label="DSP リニアフェーズ / DPSS 最適フィルタ [dsp]")
        dsp_sizer = wx.StaticBoxSizer(dsp_box, wx.VERTICAL)
        dsp_grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=10)
        dsp_grid.AddGrowableCol(1, 1)

        dsp_grid.Add(wx.StaticText(self, label="内部演算精度 (precision):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.precision_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "double (64-bit 倍精度 / 高速)",
                    "dd107 (107-bit Double-Double / 標準既定)",
                    "fp128 (128-bit 拡張精度 / 仮数部159-bit)",
                    "fp256 (256-bit 超高精度 / 仮数部265-bit)",
                ],
            )
        )
        self.precision_choice.Bind(wx.EVT_CHOICE, self._on_any_change)
        dsp_grid.Add(self.precision_choice, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="フィルタプロファイル:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.profile_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "linear_sharp (最小遷移幅・理論限界)",
                    "apodizing (20kHz相当まで遷移・リンギング抑制)",
                    "adaptive (過渡適応デュアルFIR・プリリンギング抑制)",
                ],
            )
        )
        self.profile_choice.SetToolTip(
            "linear_sharp / apodizing: 単一リニアフェーズ FIR。\n"
            "adaptive: 定常フィルタ H_stat と短タップ過渡フィルタ H_trans を連続ブレンドします。\n"
            "※ adaptive 選択時は dsp.tap_length ではなく stat_poly_taps (既定 1025) が使用され、"
            "DSD 入力時は自動バイパスされます。"
        )
        self.profile_choice.Bind(wx.EVT_CHOICE, self._on_profile_changed)
        dsp_grid.Add(self.profile_choice, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="  Adaptive 検出モード:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.adaptive_mode_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "balanced (標準: 弦楽ビブラート誤反応ゼロ・打楽器追従)",
                    "conservative (保守的: 明確な打撃のみ反応)",
                    "sensitive (高感度: 繊細な撥弦・弱音アタックも追従)",
                ],
            )
        )
        self.adaptive_mode_choice.SetToolTip(
            "filter_profile = \"adaptive\" 時の 4段階非因果トランジェント検出器プリセット。"
        )
        self.adaptive_mode_choice.Bind(wx.EVT_CHOICE, self._on_any_change)
        dsp_grid.Add(self.adaptive_mode_choice, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="  Adaptive 過渡ロールオフ:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.adaptive_rolloff_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "nyquist_20k (既定: 20kHzフラット・109/61/33タップ・p=0最適化)",
                    "strict (ナイキスト厳格阻止・タップ数約2倍)",
                ],
            )
        )
        self.adaptive_rolloff_choice.SetToolTip(
            "• nyquist_20k (既定): 通過域 20 kHz フラットを維持しつつ f_s,in - 20 kHz 以上を完全阻止 "
            "(44.1kHz/150dB で 109 タップ、Nyquist-L p=0 最適化対応)。\n"
            "• strict: 入力ナイキスト周波数 f_s,in/2 以上を厳格阻止。20 kHz フラット保証のため "
            "nyquist_20k の約 2 倍のタップ数 (44.1kHz/150dB で 215 タップ) となり、"
            "プリリンギング短縮効果は nyquist_20k より減少します。"
        )
        self.adaptive_rolloff_choice.Bind(wx.EVT_CHOICE, self._on_any_change)
        dsp_grid.Add(self.adaptive_rolloff_choice, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="  Adaptive 定常タップ (stat_poly_taps):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.adaptive_stat_taps_spin = self._register(
            wx.SpinCtrl(self, min=65, max=65535, initial=1025)
        )
        self.adaptive_stat_taps_spin.SetToolTip(
            "adaptive モード時の定常フィルタ H_stat の入力換算ポリフェーズタップ数 (奇数・既定 1025)。\n"
            "※ adaptive 時は通常の dsp.tap_length (既定 16384) を上書きし、linear_sharp 16384 より緩やかな遷移幅になります。"
        )
        self.adaptive_stat_taps_spin.Bind(wx.EVT_SPINCTRL, self._on_any_change)
        dsp_grid.Add(self.adaptive_stat_taps_spin, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="  Adaptive 2帯域独立ブレンド:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.adaptive_multiband_cb = self._register(
            wx.CheckBox(self, label="2帯域 PR クロスオーバー分離 (オプトイン / 2 kHz)")
        )
        self.adaptive_multiband_cb.SetToolTip(
            "有効化すると 2 kHz 相補的 PR クロスオーバーで低域/高域の α を独立制御します。\n"
            "低域打楽器アタックと高域弦持続音の同時発音時の分離性が向上します (過渡チャンクのみ追加FFTあり)。"
        )
        self.adaptive_multiband_cb.Bind(wx.EVT_CHECKBOX, self._on_any_change)
        dsp_grid.Add(self.adaptive_multiband_cb, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="タップ長プリセット:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.tap_preset_choice = self._register(
            wx.Choice(self, choices=[label for label, _ in _TAP_QUICK_PRESETS])
        )
        self.tap_preset_choice.Bind(wx.EVT_CHOICE, self._on_tap_preset_changed)
        dsp_grid.Add(self.tap_preset_choice, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="入力換算タップ長 (tap_length):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.tap_spin = self._register(
            wx.SpinCtrlDouble(
                self,
                min=0.0,
                max=float(UI_SPIN_MAX_TAP_LENGTH),
                initial=float(DEFAULT_TAP_LENGTH),
                inc=4096.0,
            )
        )
        self.tap_spin.SetDigits(0)
        self.tap_spin.SetToolTip(
            "入力レート換算タップ長 N_tap,in (既定 16384 / 0 = 曲全体長・トラック別完全カバー R=N_in)。\n"
            "出力タップ長は倍率 L に連動して 2*L*floor(N/2)+1 (0時は 2*L*N_in+1) へ自動スケーリングされ、"
            "超長タップ時は Polyphase UPOLS へ自動切替されます。"
        )
        self.tap_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_tap_spin_changed)
        dsp_grid.Add(self.tap_spin, 1, wx.EXPAND)

        dsp_grid.Add(wx.StaticText(self, label="ストップバンド減衰 (dB):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.stopband_spin = self._register(
            wx.SpinCtrlDouble(self, min=60.0, max=300.0, initial=150.0, inc=5.0)
        )
        self.stopband_spin.SetDigits(1)
        self.stopband_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_any_change)
        dsp_grid.Add(self.stopband_spin, 1, wx.EXPAND)

        self.tap_info_lbl = wx.StaticText(self, label="")
        self.tap_info_lbl.SetForegroundColour(self._palette.muted_fg)

        dsp_sizer.Add(dsp_grid, 0, wx.EXPAND | wx.ALL, 6)
        dsp_sizer.Add(self.tap_info_lbl, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        root.Add(dsp_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        # ---- [dsd] ----
        dsd_box = wx.StaticBox(self, label="DSD → PCM デシメーション (DPSS 多段間引き) [dsd]")
        dsd_sizer = wx.StaticBoxSizer(dsd_box, wx.VERTICAL)
        dsd_grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=10)
        dsd_grid.AddGrowableCol(1, 1)

        dsd_grid.Add(wx.StaticText(self, label="LPF 通過域端プリセット:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.dsd_preset_choice = self._register(
            wx.Choice(self, choices=[label for label, _ in _DSD_LPF_PRESETS])
        )
        self.dsd_preset_choice.SetToolTip(
            "プリセット周波数は通過域端 (fp) 基準です。選択時は現在の遷移幅 (transition_hz) と連動して\n"
            "阻止域開始周波数 lowpass_hz = 通過域端 + transition_hz へ自動更新されます (既定遷移幅 4 kHz 時):\n"
            "• 24 kHz: 通過域端 24 kHz / 阻止域開始 28 kHz (可聴帯域重視・急峻カット)\n"
            "• 30 kHz: 通過域端 30 kHz / 阻止域開始 34 kHz (バランス標準)\n"
            "• 36 kHz: 通過域端 36 kHz / 阻止域開始 40 kHz (標準既定)\n"
            "• 50 kHz: 通過域端 50 kHz / 阻止域開始 54 kHz (広帯域ハイレゾ重視)"
        )
        self.dsd_preset_choice.Bind(wx.EVT_CHOICE, self._on_dsd_preset_changed)
        dsd_grid.Add(self.dsd_preset_choice, 1, wx.EXPAND)

        dsd_grid.Add(wx.StaticText(self, label="基準レベル補正 (dB):"), 0, wx.ALIGN_CENTER_VERTICAL)
        gain_row = wx.BoxSizer(wx.HORIZONTAL)
        self.dsd_gain_toggle = self._register(wx.CheckBox(self, label="+6.0 dB 補正"))
        self.dsd_gain_toggle.SetToolTip("SACD / Scarlet Book 基準レベル補正 (+6.0 dB ⇔ 0.0 dB ワンクリック切替)")
        self.dsd_gain_toggle.Bind(wx.EVT_CHECKBOX, self._on_dsd_gain_toggle)
        self.dsd_gain_spin = self._register(
            wx.SpinCtrlDouble(self, min=-24.0, max=24.0, initial=6.0, inc=0.5)
        )
        self.dsd_gain_spin.SetDigits(1)
        self.dsd_gain_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_dsd_gain_spin)
        gain_row.Add(self.dsd_gain_toggle, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        gain_row.Add(self.dsd_gain_spin, 1, wx.EXPAND)
        dsd_grid.Add(gain_row, 1, wx.EXPAND)

        dsd_grid.Add(wx.StaticText(self, label="阻止域開始周波数 (lowpass_hz):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.dsd_lp_spin = self._register(
            wx.SpinCtrlDouble(self, min=10000.0, max=150000.0, initial=40000.0, inc=1000.0)
        )
        self.dsd_lp_spin.SetDigits(0)
        self.dsd_lp_spin.SetToolTip("阻止帯域開始周波数 f_stop (Hz)。カットオフ fc = lowpass_hz - transition_hz/2")
        self.dsd_lp_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_dsd_param_spin)
        dsd_grid.Add(self.dsd_lp_spin, 1, wx.EXPAND)

        dsd_grid.Add(wx.StaticText(self, label="遷移帯域幅 (transition_hz):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.dsd_trans_spin = self._register(
            wx.SpinCtrlDouble(self, min=500.0, max=50000.0, initial=4000.0, inc=500.0)
        )
        self.dsd_trans_spin.SetDigits(0)
        self.dsd_trans_spin.SetToolTip("通過域端 f_pass (= lowpass_hz - transition_hz) から阻止域開始までの遷移幅 (Hz)")
        self.dsd_trans_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_dsd_param_spin)
        dsd_grid.Add(self.dsd_trans_spin, 1, wx.EXPAND)

        self.dsd_info_lbl = wx.StaticText(self, label="")
        self.dsd_info_lbl.SetForegroundColour(self._palette.muted_fg)

        dsd_sizer.Add(dsd_grid, 0, wx.EXPAND | wx.ALL, 6)
        dsd_sizer.Add(self.dsd_info_lbl, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        root.Add(dsd_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        # ---- [album] ----
        alb_box = wx.StaticBox(self, label="アルバム処理・ピーク統一・ヘッドルーム [album]")
        alb_sizer = wx.StaticBoxSizer(alb_box, wx.VERTICAL)

        self.gapless_cb = self._register(wx.CheckBox(self, label="ギャップレス連続畳み込み (前後トラック境界の連結)"))
        self.gapless_cb.Bind(wx.EVT_CHECKBOX, self._on_any_change)

        self.norm_cb = self._register(wx.CheckBox(self, label="アルバム単位ピーク統一 (2パス・インターサンプルピーク対策)"))
        self.norm_cb.Bind(wx.EVT_CHECKBOX, self._on_norm_toggle)

        alb_grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=10)
        alb_grid.AddGrowableCol(1, 1)

        alb_grid.Add(wx.StaticText(self, label="  Pass 1 解析方式:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.pass1_mode_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "exact (既定: 内部精度Tで完全一致計測・超過ゼロ)",
                    "fast_double (高速: Pass 1のみFP64計測 + 10⁻⁹ガード)",
                ],
            )
        )
        self.pass1_mode_choice.SetToolTip(
            "2パス正規化 (normalize_peaks = true) 時の Pass 1 ピーク計測方式を選択します。\n"
            "• exact: Pass 1/2 で同一精度・同一Overlap-Saveプランを使用（SSD一時書込 0 B・超過リスクゼロ）\n"
            "• fast_double: Pass 1のみ高速なFP64(独自Stockham FFT)で計測し 10^-9 安全ガードを付与（Pass 2で実ピーク監視）"
        )
        self.pass1_mode_choice.Bind(wx.EVT_CHOICE, self._on_any_change)
        alb_grid.Add(self.pass1_mode_choice, 1, wx.EXPAND)

        alb_grid.Add(wx.StaticText(self, label="  最大ピーク上限 (dBFS):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.peak_spin = self._register(
            wx.SpinCtrlDouble(self, min=-24.0, max=0.0, initial=-0.1, inc=0.1)
        )
        self.peak_spin.SetDigits(2)
        self.peak_spin.SetToolTip("2パス正規化時の目標ピーク上限 (<= 0.0 dBFS)")
        self.peak_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_any_change)
        alb_grid.Add(self.peak_spin, 1, wx.EXPAND)

        alb_grid.Add(wx.StaticText(self, label="  固定ヘッドルーム (headroom_db):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.headroom_spin = self._register(
            wx.SpinCtrlDouble(self, min=-36.0, max=0.0, initial=0.0, inc=0.5)
        )
        self.headroom_spin.SetDigits(2)
        self.headroom_spin.SetToolTip(
            "ピーク正規化ゲインに追加で一律適用する固定減衰 (<= 0.0 dB、例: -3.0 / -6.0 dB)。\n"
            "DAC内蔵DSP向けマージン確保や、ピーク統一OFF時の1パス固定減衰運用に利用できます。"
        )
        self.headroom_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_any_change)
        alb_grid.Add(self.headroom_spin, 1, wx.EXPAND)

        self.copy_art_cb = self._register(wx.CheckBox(self, label="外部カバーアート (cover.jpg / folder.png 等) をコピー"))
        self.copy_art_cb.Bind(wx.EVT_CHECKBOX, self._on_any_change)

        alb_sizer.Add(self.gapless_cb, 0, wx.EXPAND | wx.ALL, 5)
        alb_sizer.Add(self.norm_cb, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        alb_sizer.Add(alb_grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        alb_sizer.Add(self.copy_art_cb, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        root.Add(alb_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        # ---- [system] ----
        sys_box = wx.StaticBox(self, label="システムリソース [system]")
        sys_sizer = wx.StaticBoxSizer(sys_box, wx.VERTICAL)
        sys_grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=10)
        sys_grid.AddGrowableCol(1, 1)

        ram_gb = get_system_ram_gb()
        ram_hint = f" (搭載物理RAM: {ram_gb:.1f} GiB)" if ram_gb else ""

        cpu_cnt = os.cpu_count() or 1
        sys_grid.Add(wx.StaticText(self, label="演算スレッド数:"), 0, wx.ALIGN_CENTER_VERTICAL)
        thr_row = wx.BoxSizer(wx.HORIZONTAL)
        self.threads_auto = self._register(wx.CheckBox(self, label=f"全コア自動 ({cpu_cnt})"))
        self.threads_auto.Bind(wx.EVT_CHECKBOX, self._on_threads_auto_toggle)
        self.threads_spin = self._register(wx.SpinCtrl(self, min=1, max=256, initial=cpu_cnt))
        self.threads_spin.Bind(wx.EVT_SPINCTRL, self._on_any_change)
        thr_row.Add(self.threads_auto, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        thr_row.Add(self.threads_spin, 1, wx.EXPAND)
        sys_grid.Add(thr_row, 1, wx.EXPAND)

        sys_note = wx.StaticText(
            self,
            label=f"FFTサイズはRAM予算非依存の決定論的 Overlap-Save で自動決定します{ram_hint}",
        )
        sys_note.SetForegroundColour(self._palette.muted_fg)

        sys_sizer.Add(sys_grid, 0, wx.EXPAND | wx.ALL, 6)
        sys_sizer.Add(sys_note, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        root.Add(sys_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        # ---- Default output directory rule ----
        dir_box = wx.StaticBox(self, label="出力先の既定ルール (新規ジョブ追加時)")
        dir_sizer = wx.StaticBoxSizer(dir_box, wx.VERTICAL)

        self.out_mode_choice = self._register(
            wx.Choice(
                self,
                choices=[
                    "入力と同じ親フォルダにサブフォルダ作成 (<名前>_upsampled)",
                    "指定したベース出力フォルダ配下に作成",
                ],
            )
        )
        self.out_mode_choice.SetSelection(0)
        self.out_mode_choice.Bind(wx.EVT_CHOICE, self._on_out_rule_change)

        base_row = wx.BoxSizer(wx.HORIZONTAL)
        self.base_dir_txt = self._register(wx.TextCtrl(self, value=""))
        self.base_dir_txt.SetHint("ベース出力フォルダを選択...")
        self.base_dir_txt.Bind(wx.EVT_TEXT, self._on_out_rule_change)
        self.btn_browse_base = self._register(wx.Button(self, label="参照...", size=(self.FromDIP(64), -1)))
        self.btn_browse_base.Bind(wx.EVT_BUTTON, self._on_browse_base_dir)
        base_row.Add(self.base_dir_txt, 1, wx.EXPAND | wx.RIGHT, 4)
        base_row.Add(self.btn_browse_base, 0)

        suf_row = wx.BoxSizer(wx.HORIZONTAL)
        suf_row.Add(wx.StaticText(self, label="フォルダ名サフィックス:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.suffix_txt = self._register(wx.TextCtrl(self, value="_upsampled"))
        self.suffix_txt.Bind(wx.EVT_TEXT, self._on_out_rule_change)
        suf_row.Add(self.suffix_txt, 1, wx.EXPAND)

        dir_sizer.Add(self.out_mode_choice, 0, wx.EXPAND | wx.ALL, 5)
        dir_sizer.Add(base_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        dir_sizer.Add(suf_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        root.Add(dir_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        # Validation / advisory warning banner
        self.validation_lbl = wx.StaticText(self, label="")
        self.validation_lbl.SetFont(make_bold_font(self))
        self.validation_lbl.SetForegroundColour(self._palette.err)
        self.validation_lbl.Hide()
        root.Add(self.validation_lbl, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)

        self.SetSizer(root)
        self._update_output_rule_enable()

    def _current_sample_modes(self) -> list[tuple[str, int, str]]:
        sel = self.format_choice.GetSelection()
        if sel == 1:
            return _WAV_SAMPLE_MODES
        if sel == 2:
            return _WV_SAMPLE_MODES
        return _FLAC_SAMPLE_MODES

    def _populate_sample_modes(self, bit_depth: int, sample_format: str) -> None:
        modes = self._current_sample_modes()
        self.sample_mode_choice.Set([label for label, _, _ in modes])
        sel = 0
        for i, (_, bd, sf) in enumerate(modes):
            if bd == bit_depth and sf == sample_format:
                sel = i
                break
        else:
            # Prefer 32-bit float if float was requested and available (e.g. WAV 64f -> WV 32f), else 32-bit int
            target_sf = sample_format
            found = False
            for i, (_, bd, sf) in enumerate(modes):
                if bd == 32 and sf == target_sf:
                    sel = i
                    found = True
                    break
            if not found:
                for i, (_, bd, sf) in enumerate(modes):
                    if bd == 32 and sf == "int":
                        sel = i
                        break
        self.sample_mode_choice.SetSelection(sel)
        self._update_dither_enable()

    def _update_dither_enable(self) -> None:
        modes = self._current_sample_modes()
        idx = max(0, min(self.sample_mode_choice.GetSelection(), len(modes) - 1))
        _, _, sf = modes[idx]
        self.dither_choice.Enable(sf == "int")
        fmt_idx = max(0, min(self.format_choice.GetSelection(), len(OUTPUT_FORMAT_OPTIONS) - 1))
        self.flac_comp_spin.Enable(OUTPUT_FORMAT_OPTIONS[fmt_idx] == "flac")

    def _update_adaptive_enable(self) -> None:
        prof_idx = max(0, min(self.profile_choice.GetSelection(), len(FILTER_PROFILE_OPTIONS) - 1))
        is_adaptive = FILTER_PROFILE_OPTIONS[prof_idx] == "adaptive"
        self.adaptive_mode_choice.Enable(is_adaptive)
        self.adaptive_rolloff_choice.Enable(is_adaptive)
        self.adaptive_stat_taps_spin.Enable(is_adaptive)
        self.adaptive_multiband_cb.Enable(is_adaptive)

    def _on_profile_changed(self, _evt: wx.CommandEvent) -> None:
        self._update_adaptive_enable()
        self._on_any_change(None)

    def _on_format_changed(self, _evt: wx.CommandEvent) -> None:
        old_sel = self.sample_mode_choice.GetSelection()
        old_label = self.sample_mode_choice.GetString(old_sel) if old_sel != wx.NOT_FOUND else ""
        bd = 24 if "24-bit" in old_label else (64 if "64-bit" in old_label else 32)
        sf = "float" if "浮動小数点" in old_label else "int"
        self._populate_sample_modes(bd, sf)
        self._on_any_change(None)

    def _on_sample_mode_changed(self, _evt: wx.CommandEvent) -> None:
        self._update_dither_enable()
        self._on_any_change(None)

    def _sync_tap_preset_choice(self, tap_len: int) -> None:
        for idx, (_, val) in enumerate(_TAP_QUICK_PRESETS):
            if val is not None and val == tap_len:
                self.tap_preset_choice.SetSelection(idx)
                return
        self.tap_preset_choice.SetSelection(len(_TAP_QUICK_PRESETS) - 1)

    def _sync_dsd_preset_choice(self, lp_hz: float, trans_hz: float) -> None:
        self.dsd_preset_choice.SetSelection(match_dsd_lpf_preset(lp_hz, trans_hz))

    def _update_dynamic_notes(self, cfg: UpsamplerConfig) -> None:
        # Output format & FLAC compatibility note
        if cfg.output_format == "flac":
            is_16x = cfg.target_rate_44k > FLAC_SUBSET_MAX_RATE or cfg.target_rate_48k > FLAC_SUBSET_MAX_RATE
            if is_16x:
                self.fmt_note.SetLabel(
                    "⚠ 16倍 FLAC (705.6/768kHz) は非Subset (libFLAC 1.4+) のため一部再生機で再生不可。高互換には WavPack (.wv) 推奨"
                )
                self.fmt_note.SetForegroundColour(self._palette.warn)
            elif cfg.bit_depth == 32:
                self.fmt_note.SetLabel(
                    "ℹ 32-bit 整数 FLAC は libFLAC 1.4+ 対応デコーダが必要 (再生機互換重視時は 24-bit または WavPack 推奨)"
                )
                self.fmt_note.SetForegroundColour(self._palette.warn)
            else:
                self.fmt_note.SetLabel("FLAC 24-bit int: 無圧縮 level 0 / Vorbis Comment + カバーアート保持 (高互換)")
                self.fmt_note.SetForegroundColour(self._palette.muted_fg)
        elif cfg.output_format == "wv":
            self.fmt_note.SetLabel(
                "WavPack (.wv): 16倍 (705.6/768kHz) & 24/32i・32f ネイティブ対応 / APEv2 タグ + 最大 16 MB カバーアート保持"
            )
            self.fmt_note.SetForegroundColour(self._palette.accent)
        else:
            self.fmt_note.SetLabel("WAV / RF64: 3.8 GiB 超は自動 RF64 切替 (RF64 時はタグ非埋込のため 16倍タグ保持は WavPack 推奨)")
            self.fmt_note.SetForegroundColour(self._palette.muted_fg)

        # Tap length scaling summary
        if cfg.filter_profile == "adaptive":
            a_eff = max(cfg.stopband_db, 150.0)
            st = cfg.adaptive_stat_poly_taps | 1
            self.tap_info_lbl.SetLabel(
                f"Adaptive 実効: H_stat={st} taps (dsp.tap_length 上書き / A_eff={a_eff:.0f} dB, rolloff={cfg.adaptive_trans_rolloff})"
            )
        elif cfg.tap_length > 0:
            r = max(1, cfg.tap_length // 2)
            taps_4x = 2 * 4 * r + 1
            taps_8x = 2 * 8 * r + 1
            taps_16x = 2 * 16 * r + 1
            ms_44k = (r / 44100.0) * 1000.0
            self.tap_info_lbl.SetLabel(
                f"出力タップ長: 4倍={taps_4x:,} / 8倍={taps_8x:,} / 16倍={taps_16x:,} (44.1kHz片側 {ms_44k:.1f} ms)"
            )
        else:
            self.tap_info_lbl.SetLabel(
                "曲全体長モード (tap_length = 0): トラック毎に R = N_in (出力 2*L*N_in+1 タップ, Polyphase UPOLS 自動切替)"
            )

        # DSD LPF cutoff / passband / stopband summary
        fp = max(0.0, cfg.dsd_lowpass_hz - cfg.dsd_transition_hz)
        fc = cfg.dsd_lowpass_hz - 0.5 * cfg.dsd_transition_hz
        fs = cfg.dsd_lowpass_hz
        self.dsd_info_lbl.SetLabel(
            f"実効特性: カットオフ (-6dB) = {fc / 1000.0:.1f} kHz  |  通過域端 = {fp / 1000.0:.1f} kHz  |  阻止域開始 = {fs / 1000.0:.1f} kHz"
        )

    # ---- Public API ----

    def get_config(self) -> UpsamplerConfig:
        fmt_idx = max(0, min(self.format_choice.GetSelection(), len(OUTPUT_FORMAT_OPTIONS) - 1))
        out_fmt = OUTPUT_FORMAT_OPTIONS[fmt_idx]
        modes = self._current_sample_modes()
        sm_idx = max(0, min(self.sample_mode_choice.GetSelection(), len(modes) - 1))
        _, bit_depth, sample_format = modes[sm_idx]

        r44_idx = max(0, min(self.rate_44k.GetSelection(), len(RATE_44K_OPTIONS) - 1))
        r48_idx = max(0, min(self.rate_48k.GetSelection(), len(RATE_48K_OPTIONS) - 1))
        dith_idx = max(0, min(self.dither_choice.GetSelection(), len(DITHER_OPTIONS) - 1))
        prec_idx = max(0, min(self.precision_choice.GetSelection(), len(PRECISION_OPTIONS) - 1))
        prof_idx = max(0, min(self.profile_choice.GetSelection(), len(FILTER_PROFILE_OPTIONS) - 1))
        amode_idx = max(0, min(self.adaptive_mode_choice.GetSelection(), len(ADAPTIVE_MODE_OPTIONS) - 1))
        aroll_idx = max(0, min(self.adaptive_rolloff_choice.GetSelection(), len(ADAPTIVE_ROLLOFF_OPTIONS) - 1))
        p1_idx = max(0, min(self.pass1_mode_choice.GetSelection(), len(PASS1_MODE_OPTIONS) - 1))

        tap_val = (
            self._override_tap_length
            if self._override_tap_length is not None
            else int(round(self.tap_spin.GetValue()))
        )

        return UpsamplerConfig(
            threads=0 if self.threads_auto.GetValue() else int(self.threads_spin.GetValue()),
            output_format=out_fmt,
            bit_depth=bit_depth,
            sample_format=sample_format,
            flac_compression_level=int(self.flac_comp_spin.GetValue()),
            target_rate_44k=RATE_44K_OPTIONS[r44_idx],
            target_rate_48k=RATE_48K_OPTIONS[r48_idx],
            allow_downsample=bool(self.allow_downsample_cb.GetValue()),
            dither=DITHER_OPTIONS[dith_idx],
            precision=PRECISION_OPTIONS[prec_idx],
            filter_profile=FILTER_PROFILE_OPTIONS[prof_idx],
            tap_length=tap_val,
            stopband_db=float(self.stopband_spin.GetValue()),
            adaptive_mode=ADAPTIVE_MODE_OPTIONS[amode_idx],
            adaptive_trans_rolloff=ADAPTIVE_ROLLOFF_OPTIONS[aroll_idx],
            adaptive_trans_passband_hz=float(self._adaptive_extra["adaptive_trans_passband_hz"]),
            adaptive_stat_poly_taps=int(self.adaptive_stat_taps_spin.GetValue()),
            adaptive_trans_poly_taps=int(self._adaptive_extra["adaptive_trans_poly_taps"]),
            adaptive_pre_attack_ms=float(self._adaptive_extra["adaptive_pre_attack_ms"]),
            adaptive_release_ms=float(self._adaptive_extra["adaptive_release_ms"]),
            adaptive_smooth_hz=float(self._adaptive_extra["adaptive_smooth_hz"]),
            adaptive_multiband=bool(self.adaptive_multiband_cb.GetValue()),
            adaptive_crossover_hz=float(self._adaptive_extra["adaptive_crossover_hz"]),
            dsd_gain_db=float(self.dsd_gain_spin.GetValue()),
            dsd_lowpass_hz=float(self.dsd_lp_spin.GetValue()),
            dsd_transition_hz=float(self.dsd_trans_spin.GetValue()),
            gapless=bool(self.gapless_cb.GetValue()),
            normalize_peaks=bool(self.norm_cb.GetValue()),
            pass1_mode=PASS1_MODE_OPTIONS[p1_idx],
            target_peak_dbfs=float(self.peak_spin.GetValue()),
            headroom_db=float(self.headroom_spin.GetValue()),
            copy_artwork_files=bool(self.copy_art_cb.GetValue()),
        )

    def set_config(self, cfg: UpsamplerConfig, notify: bool = True) -> None:
        self._suppress_events = True
        try:
            self.format_choice.SetSelection(
                OUTPUT_FORMAT_OPTIONS.index(cfg.output_format) if cfg.output_format in OUTPUT_FORMAT_OPTIONS else 0
            )
            self._populate_sample_modes(cfg.bit_depth, cfg.sample_format)
            self.flac_comp_spin.SetValue(max(0, min(8, int(cfg.flac_compression_level))))
            self.rate_44k.SetSelection(
                RATE_44K_OPTIONS.index(cfg.target_rate_44k) if cfg.target_rate_44k in RATE_44K_OPTIONS else 1
            )
            self.rate_48k.SetSelection(
                RATE_48K_OPTIONS.index(cfg.target_rate_48k) if cfg.target_rate_48k in RATE_48K_OPTIONS else 1
            )
            self.allow_downsample_cb.SetValue(bool(cfg.allow_downsample))
            self.dither_choice.SetSelection(
                DITHER_OPTIONS.index(cfg.dither) if cfg.dither in DITHER_OPTIONS else 0
            )
            self.precision_choice.SetSelection(
                PRECISION_OPTIONS.index(cfg.precision) if cfg.precision in PRECISION_OPTIONS else 1
            )
            self.profile_choice.SetSelection(
                FILTER_PROFILE_OPTIONS.index(cfg.filter_profile)
                if cfg.filter_profile in FILTER_PROFILE_OPTIONS
                else 0
            )
            self.adaptive_mode_choice.SetSelection(
                ADAPTIVE_MODE_OPTIONS.index(cfg.adaptive_mode)
                if cfg.adaptive_mode in ADAPTIVE_MODE_OPTIONS
                else 0
            )
            self.adaptive_rolloff_choice.SetSelection(
                ADAPTIVE_ROLLOFF_OPTIONS.index(cfg.adaptive_trans_rolloff)
                if cfg.adaptive_trans_rolloff in ADAPTIVE_ROLLOFF_OPTIONS
                else 0
            )
            self.adaptive_stat_taps_spin.SetValue(max(65, min(65535, int(cfg.adaptive_stat_poly_taps))))
            self.adaptive_multiband_cb.SetValue(bool(cfg.adaptive_multiband))
            self._adaptive_extra = {
                "adaptive_trans_passband_hz": float(cfg.adaptive_trans_passband_hz),
                "adaptive_trans_poly_taps": int(cfg.adaptive_trans_poly_taps),
                "adaptive_pre_attack_ms": float(cfg.adaptive_pre_attack_ms),
                "adaptive_release_ms": float(cfg.adaptive_release_ms),
                "adaptive_smooth_hz": float(cfg.adaptive_smooth_hz),
                "adaptive_crossover_hz": float(cfg.adaptive_crossover_hz),
            }
            self._update_adaptive_enable()
            if 0 <= cfg.tap_length <= UI_SPIN_MAX_TAP_LENGTH:
                self._override_tap_length = None
                self.tap_spin.SetValue(float(cfg.tap_length))
            else:
                self._override_tap_length = cfg.tap_length
                self.tap_spin.SetValue(float(max(0, min(UI_SPIN_MAX_TAP_LENGTH, cfg.tap_length))))
            self._sync_tap_preset_choice(cfg.tap_length)
            self.stopband_spin.SetValue(cfg.stopband_db)

            self.dsd_gain_spin.SetValue(cfg.dsd_gain_db)
            self.dsd_gain_toggle.SetValue(abs(cfg.dsd_gain_db - 6.0) < 0.05)
            self.dsd_lp_spin.SetValue(cfg.dsd_lowpass_hz)
            self.dsd_trans_spin.SetValue(cfg.dsd_transition_hz)
            self._sync_dsd_preset_choice(cfg.dsd_lowpass_hz, cfg.dsd_transition_hz)

            self.gapless_cb.SetValue(cfg.gapless)
            self.norm_cb.SetValue(cfg.normalize_peaks)
            self.pass1_mode_choice.SetSelection(
                PASS1_MODE_OPTIONS.index(cfg.pass1_mode) if cfg.pass1_mode in PASS1_MODE_OPTIONS else 0
            )
            self.pass1_mode_choice.Enable(cfg.normalize_peaks)
            self.peak_spin.SetValue(cfg.target_peak_dbfs)
            self.peak_spin.Enable(cfg.normalize_peaks)
            self.headroom_spin.SetValue(cfg.headroom_db)
            self.copy_art_cb.SetValue(cfg.copy_artwork_files)

            self.threads_auto.SetValue(cfg.threads == 0)
            if cfg.threads > 0:
                self.threads_spin.SetValue(cfg.threads)
            self.threads_spin.Enable(cfg.threads != 0)
        finally:
            self._suppress_events = False

        self._update_dynamic_notes(cfg)
        self._refresh_validation(cfg)
        if notify:
            self._on_config_changed(cfg)

    def get_output_rule(self) -> tuple[str, Path | None, str]:
        mode = "base" if self.out_mode_choice.GetSelection() == 1 else "sibling"
        raw = self.base_dir_txt.GetValue().strip()
        base_dir = Path(raw) if raw else None
        suffix = self.suffix_txt.GetValue()
        return mode, base_dir, suffix

    def set_output_rule(self, mode: str, base_dir: str, suffix: str) -> None:
        self._suppress_events = True
        try:
            self.out_mode_choice.SetSelection(1 if mode == "base" else 0)
            self.base_dir_txt.SetValue(base_dir)
            self.suffix_txt.SetValue(suffix)
            self._update_output_rule_enable()
        finally:
            self._suppress_events = False

    def set_editable(self, editable: bool) -> None:
        for ctrl in self._editable_controls:
            ctrl.Enable(editable)
        if editable:
            self.peak_spin.Enable(self.norm_cb.GetValue())
            self.pass1_mode_choice.Enable(self.norm_cb.GetValue())
            self.threads_spin.Enable(not self.threads_auto.GetValue())
            self._update_dither_enable()
            self._update_adaptive_enable()
            self._update_output_rule_enable()
            self._update_delete_preset_enable()

    def get_last_toml_dir(self) -> str:
        return self._last_toml_dir

    def set_last_toml_dir(self, path: str | Path) -> None:
        if not path:
            self._last_toml_dir = ""
            return
        p = Path(path)
        if p.is_file():
            p = p.parent
        self._last_toml_dir = str(p)

    def _resolve_toml_default_dir(self) -> str:
        candidates: list[str] = []
        if self._last_toml_dir:
            candidates.append(self._last_toml_dir)
        else:
            saved = str(load_ui_prefs().get("last_toml_dir", ""))
            if saved:
                candidates.append(saved)
        for cand in candidates:
            p = Path(cand).expanduser()
            if p.is_file():
                p = p.parent
            if p.is_dir():
                return str(p.resolve())
        return ""

    def _remember_toml_dir(self, chosen_file: Path) -> None:
        parent = str(chosen_file.resolve().parent)
        self._last_toml_dir = parent
        prefs = load_ui_prefs()
        prefs["last_toml_dir"] = parent
        save_ui_prefs(prefs)

    def load_toml_from_dialog(self) -> None:
        self._on_load_toml(None)

    def save_toml_from_dialog(self) -> None:
        self._on_save_toml(None)

    # ---- Presets ----

    def _reload_presets(self, select_label: str | None = None) -> None:
        self._user_presets = list_user_presets()
        labels: list[str] = list(BUILTIN_PRESETS.keys())
        for name in self._user_presets:
            labels.append(f"[ユーザー] {name}")
        self.preset_choice.Set(labels)
        if select_label and select_label in labels:
            self.preset_choice.SetStringSelection(select_label)
        elif labels:
            self.preset_choice.SetSelection(0)
        self._update_delete_preset_enable()

    def _selected_user_preset_name(self) -> str | None:
        sel = self.preset_choice.GetStringSelection()
        prefix = "[ユーザー] "
        if sel.startswith(prefix):
            return sel[len(prefix) :]
        return None

    def _update_delete_preset_enable(self) -> None:
        self.btn_del_preset.Enable(self._selected_user_preset_name() is not None)

    def _on_preset_selected(self, _evt: wx.CommandEvent) -> None:
        sel = self.preset_choice.GetStringSelection()
        self._update_delete_preset_enable()
        if sel in BUILTIN_PRESETS:
            self.set_config(BUILTIN_PRESETS[sel].clone(), notify=True)
            return
        user_name = self._selected_user_preset_name()
        if user_name and user_name in self._user_presets:
            try:
                cfg = load_toml_config(self._user_presets[user_name])
                self.set_config(cfg, notify=True)
            except Exception as exc:
                wx.MessageBox(f"プリセットの読み込みに失敗しました:\n{exc}", "エラー", wx.OK | wx.ICON_ERROR, self)

    def _on_save_preset(self, _evt: wx.CommandEvent) -> None:
        cfg = self.get_config()
        errs = cfg.validate()
        if errs:
            wx.MessageBox("\n".join(errs), "設定値エラー", wx.OK | wx.ICON_WARNING, self)
            return
        dlg = wx.TextEntryDialog(self, "保存するプリセット名を入力してください:", "プリセット保存")
        if dlg.ShowModal() == wx.ID_OK:
            name = dlg.GetValue().strip()
            if name:
                try:
                    save_user_preset(name, cfg)
                    self._reload_presets(select_label=f"[ユーザー] {name}")
                except Exception as exc:
                    wx.MessageBox(f"保存に失敗しました:\n{exc}", "エラー", wx.OK | wx.ICON_ERROR, self)
        dlg.Destroy()

    def _on_delete_preset(self, _evt: wx.CommandEvent) -> None:
        name = self._selected_user_preset_name()
        if not name:
            return
        res = wx.MessageBox(
            f"ユーザープリセット「{name}」を削除しますか？",
            "プリセット削除",
            wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION,
            self,
        )
        if res == wx.YES:
            delete_user_preset(name)
            self._reload_presets()

    def _on_load_toml(self, _evt: wx.CommandEvent | None) -> None:
        default_dir = self._resolve_toml_default_dir()
        with wx.FileDialog(
            self,
            "TOML設定ファイルを開く",
            defaultDir=default_dir,
            wildcard="TOML files (*.toml)|*.toml|All files (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dlg:
            if default_dir:
                dlg.SetDirectory(default_dir)
            if dlg.ShowModal() == wx.ID_OK:
                chosen = Path(dlg.GetPath())
                self._remember_toml_dir(chosen)
                try:
                    cfg = load_toml_config(chosen)
                    self.set_config(cfg, notify=True)
                    warns = cfg.advisory_warnings()
                    if any("タップ長移行案内" in w for w in warns):
                        wx.MessageBox(
                            "\n\n".join(w for w in warns if "タップ長移行案内" in w),
                            "TOML タップ長仕様の確認",
                            wx.OK | wx.ICON_INFORMATION,
                            self,
                        )
                except Exception as exc:
                    wx.MessageBox(f"TOMLの読み込みに失敗しました:\n{exc}", "エラー", wx.OK | wx.ICON_ERROR, self)

    def _on_save_toml(self, _evt: wx.CommandEvent | None) -> None:
        cfg = self.get_config()
        errs = cfg.validate()
        if errs:
            wx.MessageBox("\n".join(errs), "設定値エラー", wx.OK | wx.ICON_WARNING, self)
            return
        default_dir = self._resolve_toml_default_dir()
        with wx.FileDialog(
            self,
            "TOML設定ファイルを保存",
            defaultDir=default_dir,
            defaultFile="config.toml",
            wildcard="TOML files (*.toml)|*.toml|All files (*.*)|*.*",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as dlg:
            if default_dir:
                dlg.SetDirectory(default_dir)
                dlg.SetFilename("config.toml")
            if dlg.ShowModal() == wx.ID_OK:
                chosen = Path(dlg.GetPath())
                self._remember_toml_dir(chosen)
                try:
                    save_toml_config(cfg, chosen)
                except Exception as exc:
                    wx.MessageBox(f"TOMLの保存に失敗しました:\n{exc}", "エラー", wx.OK | wx.ICON_ERROR, self)

    def _on_reset_defaults(self, _evt: wx.CommandEvent) -> None:
        self.preset_choice.SetSelection(0)
        self._update_delete_preset_enable()
        self.set_config(UpsamplerConfig(), notify=True)

    # ---- Control Handlers ----

    def _on_tap_preset_changed(self, _evt: wx.CommandEvent) -> None:
        idx = self.tap_preset_choice.GetSelection()
        if 0 <= idx < len(_TAP_QUICK_PRESETS):
            _, val = _TAP_QUICK_PRESETS[idx]
            if val is not None:
                self._override_tap_length = None
                self.tap_spin.SetValue(float(val))
                self._on_any_change(None)

    def _on_tap_spin_changed(self, _evt: wx.CommandEvent) -> None:
        self._override_tap_length = None
        val = int(round(self.tap_spin.GetValue()))
        self._sync_tap_preset_choice(val)
        self._on_any_change(None)

    def _on_dsd_preset_changed(self, _evt: wx.CommandEvent) -> None:
        idx = self.dsd_preset_choice.GetSelection()
        if 0 <= idx < len(_DSD_LPF_PRESETS):
            _, passband_hz = _DSD_LPF_PRESETS[idx]
            if passband_hz is not None:
                tr = float(self.dsd_trans_spin.GetValue())
                self._suppress_events = True
                try:
                    self.dsd_lp_spin.SetValue(passband_hz + tr)
                finally:
                    self._suppress_events = False
                self._on_any_change(None)

    def _on_dsd_param_spin(self, _evt: wx.CommandEvent) -> None:
        self._sync_dsd_preset_choice(float(self.dsd_lp_spin.GetValue()), float(self.dsd_trans_spin.GetValue()))
        self._on_any_change(None)

    def _on_dsd_gain_toggle(self, _evt: wx.CommandEvent) -> None:
        self._suppress_events = True
        try:
            self.dsd_gain_spin.SetValue(6.0 if self.dsd_gain_toggle.GetValue() else 0.0)
        finally:
            self._suppress_events = False
        self._on_any_change(None)

    def _on_dsd_gain_spin(self, _evt: wx.CommandEvent) -> None:
        self._suppress_events = True
        try:
            self.dsd_gain_toggle.SetValue(abs(float(self.dsd_gain_spin.GetValue()) - 6.0) < 0.05)
        finally:
            self._suppress_events = False
        self._on_any_change(None)

    def _on_norm_toggle(self, _evt: wx.CommandEvent) -> None:
        enabled = self.norm_cb.GetValue()
        self.peak_spin.Enable(enabled)
        self.pass1_mode_choice.Enable(enabled)
        self._on_any_change(None)

    def _on_threads_auto_toggle(self, _evt: wx.CommandEvent) -> None:
        self.threads_spin.Enable(not self.threads_auto.GetValue())
        self._on_any_change(None)

    def _update_output_rule_enable(self) -> None:
        is_base = self.out_mode_choice.GetSelection() == 1
        self.base_dir_txt.Enable(is_base)
        self.btn_browse_base.Enable(is_base)

    def _on_out_rule_change(self, _evt: wx.CommandEvent) -> None:
        self._update_output_rule_enable()
        if not self._suppress_events and self._on_output_rule_changed:
            self._on_output_rule_changed()

    def _on_browse_base_dir(self, _evt: wx.CommandEvent) -> None:
        with wx.DirDialog(self, "ベース出力フォルダを選択", style=wx.DD_DEFAULT_STYLE) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self.base_dir_txt.SetValue(dlg.GetPath())
                if self._on_output_rule_changed:
                    self._on_output_rule_changed()

    def _refresh_validation(self, cfg: UpsamplerConfig) -> None:
        errs = cfg.validate()
        if errs:
            self.validation_lbl.SetForegroundColour(self._palette.err)
            self.validation_lbl.SetLabel("⚠ " + errs[0])
            self.validation_lbl.Show()
        else:
            warns = cfg.advisory_warnings()
            tap_warns = [w for w in warns if "タップ長移行案内" in w]
            if tap_warns:
                self.validation_lbl.SetForegroundColour(self._palette.warn)
                self.validation_lbl.SetLabel("ℹ " + tap_warns[0])
                self.validation_lbl.Show()
            else:
                self.validation_lbl.SetLabel("")
                self.validation_lbl.Hide()
        self.Layout()

    def _on_any_change(self, _evt: wx.CommandEvent | None) -> None:
        if self._suppress_events:
            return
        cfg = self.get_config()
        self._update_dynamic_notes(cfg)
        self._refresh_validation(cfg)
        self._on_config_changed(cfg)
