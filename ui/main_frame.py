"""Main wxPython application window for the upsampler GUI."""

from __future__ import annotations

import datetime
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import wx

from . import __version__
from .backend import (
    BackendError,
    JobRunner,
    build_library_index,
    find_default_config_toml,
    find_tests_binary,
    find_upsampler_binary,
    get_system_ram_gb,
    inspect_input,
)
from .config_io import (
    get_app_config_dir,
    load_toml_config,
    load_ui_prefs,
    save_ui_prefs,
)
from .inspector_panel import InspectorPanel
from .models import (
    DEFAULT_TAP_LENGTH,
    SUPPORTED_AUDIO_EXTS,
    JobItem,
    JobStatus,
    UpsamplerConfig,
    discover_audio_dirs,
    format_bytes,
    format_duration,
    output_dir_for_discovered,
)
from .monitor_panel import SystemMonitorPanel
from .queue_panel import QueuePanel
from .settings_panel import SettingsPanel
from .theme import Palette, make_bold_font, make_mono_font
from .widgets import PathDropTarget


def _open_in_file_manager(path: str) -> None:
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


class MainFrame(wx.Frame):
    """Top-level window combining queue, inspector, settings, log, and execution bar."""

    def __init__(self) -> None:
        super().__init__(
            None,
            title=f"upsampler Studio — Hi-Res Linear-Phase Audio Upsampler v{__version__}",
            size=(1360, 860),
        )
        self.SetMinSize((self.FromDIP(980), self.FromDIP(640)))
        self._palette = Palette()
        self._prefs = load_ui_prefs()

        appdir = os.environ.get("APPDIR")
        pref_bin = None if appdir else self._prefs.get("binary_path")
        self._binary: Path | None = find_upsampler_binary(pref_bin)
        self._jobs: list[JobItem] = []
        self._next_job_id = 1
        self._inspect_gen = 0
        self._stale_job_ids: set[int] = set()
        self._inspect_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="inspect")

        self._running = False
        self._cancel_requested = False
        self._active_runner: JobRunner | None = None
        self._active_runners_lock = threading.Lock()
        self._active_runners: set[JobRunner] = set()
        self._batch_start_time: float = 0.0

        self._replan_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_replan_timer, self._replan_timer)

        self._clock_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_clock_timer, self._clock_timer)

        self._build_menu()
        self._build_ui()
        self._restore_state()

        self.SetDropTarget(PathDropTarget(self._on_drop_paths))
        self.queue_panel.SetDropTarget(PathDropTarget(self._on_drop_paths))
        self.inspector_panel.SetDropTarget(PathDropTarget(self._on_drop_paths))
        self.inspector_panel.track_list.SetDropTarget(PathDropTarget(self._on_drop_paths))
        self.Bind(wx.EVT_CLOSE, self._on_close)

        self._refresh_engine_banner()
        self._log_info(f"upsampler Studio v{__version__} を起動しました。")
        if self._binary:
            self._log_info(f"エンジン検出: {self._binary}")
        else:
            self._log_warn("upsampler バイナリが見つかりません。[ツール] → [バイナリパス設定] から指定してください。")

    # ---- Menu ----

    def _build_menu(self) -> None:
        mb = wx.MenuBar()

        # File menu
        m_file = wx.Menu()
        mi_add_dir = m_file.Append(wx.ID_ANY, "アルバムフォルダを追加...\tCtrl+O")
        mi_add_files = m_file.Append(wx.ID_ANY, "オーディオファイルを追加...\tCtrl+Shift+O")
        m_file.AppendSeparator()
        mi_load_toml = m_file.Append(wx.ID_ANY, "TOML設定を読み込む...")
        mi_save_toml = m_file.Append(wx.ID_ANY, "TOML設定を保存...")
        m_file.AppendSeparator()
        mi_exit = m_file.Append(wx.ID_EXIT, "終了\tCtrl+Q")
        mb.Append(m_file, "ファイル(&F)")

        # Queue menu
        m_queue = wx.Menu()
        self.mi_start_all = m_queue.Append(wx.ID_ANY, "キューをすべて開始\tF5")
        self.mi_start_sel = m_queue.Append(wx.ID_ANY, "選択ジョブのみ開始\tShift+F5")
        self.mi_analyze_all = m_queue.Append(wx.ID_ANY, "要約JSONを一括出力 (AIプロファイル用)...")
        self.mi_cancel = m_queue.Append(wx.ID_ANY, "キャンセル\tEsc")
        m_queue.AppendSeparator()
        mi_clear_done = m_queue.Append(wx.ID_ANY, "完了済みジョブをクリア")
        mi_clear_all = m_queue.Append(wx.ID_ANY, "キューをすべてクリア")
        mb.Append(m_queue, "キュー(&Q)")

        # Tools menu
        m_tools = wx.Menu()
        self.mi_show_monitor = m_tools.AppendCheckItem(wx.ID_ANY, "CPU / メモリモニターを表示\tCtrl+M")
        self.mi_show_monitor.Check(True)
        m_tools.AppendSeparator()
        mi_set_bin = m_tools.Append(wx.ID_ANY, "upsampler バイナリパスを設定...")
        self.mi_run_tests = m_tools.Append(wx.ID_ANY, "自動検証テストを実行 (upsampler_tests)")
        m_tools.AppendSeparator()
        mi_open_cfg_dir = m_tools.Append(wx.ID_ANY, "設定・プリセットフォルダを開く")
        mb.Append(m_tools, "ツール(&T)")

        # Help menu
        m_help = wx.Menu()
        mi_about = m_help.Append(wx.ID_ABOUT, "バージョン情報")
        mb.Append(m_help, "ヘルプ(&H)")

        self.SetMenuBar(mb)

        self.Bind(wx.EVT_MENU, lambda _e: self._add_album_dialog(), mi_add_dir)
        self.Bind(wx.EVT_MENU, lambda _e: self._add_files_dialog(), mi_add_files)
        self.Bind(wx.EVT_MENU, lambda _e: self.settings_panel.load_toml_from_dialog(), mi_load_toml)
        self.Bind(wx.EVT_MENU, lambda _e: self.settings_panel.save_toml_from_dialog(), mi_save_toml)
        self.Bind(wx.EVT_MENU, lambda _e: self.Close(), mi_exit)

        self.Bind(wx.EVT_MENU, lambda _e: self._start_queue(selected_only=False), self.mi_start_all)
        self.Bind(wx.EVT_MENU, lambda _e: self._start_queue(selected_only=True), self.mi_start_sel)
        self.Bind(wx.EVT_MENU, lambda _e: self._start_analyze_queue(), self.mi_analyze_all)
        self.Bind(wx.EVT_MENU, lambda _e: self._cancel_execution(), self.mi_cancel)
        self.Bind(wx.EVT_MENU, lambda _e: self._clear_finished_jobs(), mi_clear_done)
        self.Bind(wx.EVT_MENU, lambda _e: self._clear_all_jobs(), mi_clear_all)

        self.Bind(wx.EVT_MENU, self._on_toggle_monitor, self.mi_show_monitor)
        self.Bind(wx.EVT_MENU, lambda _e: self._choose_binary_dialog(), mi_set_bin)
        self.Bind(wx.EVT_MENU, lambda _e: self._run_verification_tests(), self.mi_run_tests)
        self.Bind(wx.EVT_MENU, lambda _e: _open_in_file_manager(str(get_app_config_dir())), mi_open_cfg_dir)
        self.Bind(wx.EVT_MENU, lambda _e: self._show_about(), mi_about)

    # ---- Layout ----

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        root = wx.BoxSizer(wx.VERTICAL)

        # ---- Top Status Header ----
        header_panel = wx.Panel(panel)
        header_panel.SetBackgroundColour(self._palette.card_bg)
        hs = wx.BoxSizer(wx.HORIZONTAL)

        title_lbl = wx.StaticText(header_panel, label="upsampler Studio")
        title_lbl.SetFont(make_bold_font(header_panel, +3))
        sub_lbl = wx.StaticText(
            header_panel,
            label="64 / 107 / 128 / 256-bit Linear-Phase & DPSS / Up to 16x (768kHz) / WavPack & DSD→PCM",
        )
        sub_lbl.SetForegroundColour(self._palette.muted_fg)

        title_col = wx.BoxSizer(wx.VERTICAL)
        title_col.Add(title_lbl, 0)
        title_col.Add(sub_lbl, 0)

        self.engine_lbl = wx.StaticText(header_panel, label="")
        self.engine_lbl.SetFont(make_bold_font(header_panel))

        ram_gb = get_system_ram_gb()
        cpu_cnt = os.cpu_count() or 1
        sys_txt = f"CPU: {cpu_cnt} スレッド" + (f"  |  RAM: {ram_gb:.1f} GiB" if ram_gb else "")
        sys_lbl = wx.StaticText(header_panel, label=sys_txt)
        sys_lbl.SetForegroundColour(self._palette.muted_fg)

        right_col = wx.BoxSizer(wx.VERTICAL)
        right_col.Add(self.engine_lbl, 0, wx.ALIGN_RIGHT)
        right_col.Add(sys_lbl, 0, wx.ALIGN_RIGHT)

        hs.Add(title_col, 1, wx.ALIGN_CENTER_VERTICAL | wx.ALL, self.FromDIP(10))
        hs.Add(right_col, 0, wx.ALIGN_CENTER_VERTICAL | wx.ALL, self.FromDIP(10))
        header_panel.SetSizer(hs)
        root.Add(header_panel, 0, wx.EXPAND)
        root.Add(wx.StaticLine(panel), 0, wx.EXPAND)

        # ---- Main Horizontal Splitter ----
        self.h_splitter = wx.SplitterWindow(panel, style=wx.SP_LIVE_UPDATE | wx.SP_3DSASH)
        self.h_splitter.SetMinimumPaneSize(self.FromDIP(340))

        # Left side: Vertical splitter (Queue top, Inspector bottom)
        self.v_splitter = wx.SplitterWindow(self.h_splitter, style=wx.SP_LIVE_UPDATE | wx.SP_3DSASH)
        self.v_splitter.SetMinimumPaneSize(self.FromDIP(200))

        self.queue_panel = QueuePanel(
            self.v_splitter,
            self._palette,
            on_add_folder=self._add_album_dialog,
            on_add_files=self._add_files_dialog,
            on_drop_paths=self._on_drop_paths,
            on_selection_changed=self._on_queue_selection_changed,
            on_change_output_dir=self._change_job_output_dir,
            on_move_job=self._move_job,
            on_remove_jobs=self._remove_jobs,
            on_clear_finished=self._clear_finished_jobs,
            on_reinspect_selected=self._reinspect_job,
            on_run_selected=lambda jid: self._start_queue(selected_only=True, target_job_id=jid),
            on_reset_job=self._reset_job_status,
            on_open_path=_open_in_file_manager,
        )
        self.inspector_panel = InspectorPanel(self.v_splitter, self._palette)
        self.v_splitter.SplitHorizontally(self.queue_panel, self.inspector_panel, self.FromDIP(310))
        self.v_splitter.SetSashGravity(0.48)

        # Right side: Notebook (Settings + Execution Log) + Live CPU/Memory Monitor
        self.right_container = wx.Panel(self.h_splitter)
        right_sizer = wx.BoxSizer(wx.VERTICAL)

        self.right_nb = wx.Notebook(self.right_container)
        self.settings_panel = SettingsPanel(
            self.right_nb,
            self._palette,
            on_config_changed=self._on_config_changed,
            on_output_rule_changed=self._on_output_rule_changed,
        )
        self.log_panel = self._build_log_panel(self.right_nb)
        self.right_nb.AddPage(self.settings_panel, "設定 & プリセット")
        self.right_nb.AddPage(self.log_panel, "実行ログ")

        self.monitor_panel = SystemMonitorPanel(
            self.right_container,
            self._palette,
            get_child_pid=self._get_active_child_pid,
            interval_ms=1000,
        )

        right_sizer.Add(self.right_nb, 1, wx.EXPAND)
        right_sizer.Add(self.monitor_panel, 0, wx.EXPAND | wx.ALL, self.FromDIP(6))
        self.right_container.SetSizer(right_sizer)

        self.h_splitter.SplitVertically(self.v_splitter, self.right_container, self.FromDIP(800))
        self.h_splitter.SetSashGravity(0.62)

        root.Add(self.h_splitter, 1, wx.EXPAND)
        root.Add(wx.StaticLine(panel), 0, wx.EXPAND)

        # ---- Bottom Execution & Progress Bar ----
        footer = wx.Panel(panel)
        footer.SetBackgroundColour(self._palette.card_bg)
        fs = wx.BoxSizer(wx.VERTICAL)

        info_row = wx.BoxSizer(wx.HORIZONTAL)
        self.status_lbl = wx.StaticText(footer, label="待機中 — アルバムフォルダまたはオーディオファイルを追加してください")
        self.status_lbl.SetFont(make_bold_font(footer))

        self.peak_badge_lbl = wx.StaticText(footer, label="")
        self.peak_badge_lbl.SetForegroundColour(self._palette.accent)
        self.peak_badge_lbl.SetFont(make_bold_font(footer))

        self.elapsed_lbl = wx.StaticText(footer, label="")
        self.elapsed_lbl.SetForegroundColour(self._palette.muted_fg)

        info_row.Add(self.status_lbl, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        info_row.Add(self.peak_badge_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        info_row.Add(self.elapsed_lbl, 0, wx.ALIGN_CENTER_VERTICAL)

        ctrl_row = wx.BoxSizer(wx.HORIZONTAL)
        self.progress_gauge = wx.Gauge(footer, range=1000, size=(-1, self.FromDIP(22)))
        self.pct_lbl = wx.StaticText(footer, label="0%", size=(self.FromDIP(46), -1), style=wx.ALIGN_RIGHT)
        self.pct_lbl.SetFont(make_bold_font(footer))

        self.btn_analyze_json = wx.Button(footer, label="要約JSON一括出力")
        self.btn_analyze_json.SetToolTip(
            "キュー内の全アルバムを並列解析し、各曲フォルダへ <アルバム名>.upsampler.json と 1アルバム分の library_index.upsampler.json を出力します"
        )
        self.btn_analyze_json.Bind(wx.EVT_BUTTON, lambda _e: self._start_analyze_queue())

        self.btn_start_sel = wx.Button(footer, label="選択のみ実行")
        self.btn_start_sel.Bind(wx.EVT_BUTTON, lambda _e: self._start_queue(selected_only=True))

        self.btn_start = wx.Button(footer, label="▶ 変換開始 (キュー)")
        self.btn_start.SetFont(make_bold_font(footer))
        self.btn_start.SetMinSize((self.FromDIP(160), self.FromDIP(34)))
        self.btn_start.Bind(wx.EVT_BUTTON, lambda _e: self._start_queue(selected_only=False))

        self.btn_cancel = wx.Button(footer, label="■ キャンセル")
        self.btn_cancel.SetMinSize((self.FromDIP(110), self.FromDIP(34)))
        self.btn_cancel.Bind(wx.EVT_BUTTON, lambda _e: self._cancel_execution())
        self.btn_cancel.Enable(False)

        ctrl_row.Add(self.progress_gauge, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        ctrl_row.Add(self.pct_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 14)
        ctrl_row.Add(self.btn_analyze_json, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        ctrl_row.Add(self.btn_start_sel, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        ctrl_row.Add(self.btn_start, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        ctrl_row.Add(self.btn_cancel, 0, wx.ALIGN_CENTER_VERTICAL)

        fs.Add(info_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, self.FromDIP(8))
        fs.Add(ctrl_row, 0, wx.EXPAND | wx.ALL, self.FromDIP(8))
        footer.SetSizer(fs)
        root.Add(footer, 0, wx.EXPAND)

        panel.SetSizer(root)
        self._update_execution_buttons()

    def _build_log_panel(self, parent: wx.Window) -> wx.Panel:
        p = wx.Panel(parent)
        s = wx.BoxSizer(wx.VERTICAL)

        bar = wx.BoxSizer(wx.HORIZONTAL)
        btn_clear = wx.Button(p, label="クリア")
        btn_clear.Bind(wx.EVT_BUTTON, lambda _e: self.log_text.Clear())
        btn_copy = wx.Button(p, label="コピー")
        btn_copy.Bind(wx.EVT_BUTTON, self._on_copy_log)
        btn_save = wx.Button(p, label="ログ保存...")
        btn_save.Bind(wx.EVT_BUTTON, self._on_save_log)
        bar.Add(btn_clear, 0, wx.RIGHT, 4)
        bar.Add(btn_copy, 0, wx.RIGHT, 4)
        bar.Add(btn_save, 0)
        bar.AddStretchSpacer(1)

        self.log_text = wx.TextCtrl(
            p,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2 | wx.HSCROLL,
        )
        self.log_text.SetFont(make_mono_font(self))
        self.log_text.SetBackgroundColour(self._palette.log_bg)
        self.log_text.SetForegroundColour(self._palette.log_fg)

        s.Add(bar, 0, wx.EXPAND | wx.ALL, 6)
        s.Add(self.log_text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        p.SetSizer(s)
        return p

    # ---- Persistence ----

    def _restore_state(self) -> None:
        w = int(self._prefs.get("win_w", 1360))
        h = int(self._prefs.get("win_h", 860))
        disp = wx.GetClientDisplayRect()
        self.SetSize((min(w, disp.width), min(h, disp.height)))
        self.Centre()

        if "h_sash" in self._prefs:
            wx.CallAfter(self.h_splitter.SetSashPosition, int(self._prefs["h_sash"]))
        if "v_sash" in self._prefs:
            wx.CallAfter(self.v_splitter.SetSashPosition, int(self._prefs["v_sash"]))

        self.settings_panel.set_output_rule(
            str(self._prefs.get("out_mode", "sibling")),
            str(self._prefs.get("out_base_dir", "")),
            str(self._prefs.get("out_suffix", "_upsampled")),
        )
        self.settings_panel.set_last_toml_dir(str(self._prefs.get("last_toml_dir", "")))

        # Load default config.toml, then apply last saved config overrides
        cfg = UpsamplerConfig()
        default_toml = find_default_config_toml()
        if default_toml is not None and default_toml.is_file():
            try:
                cfg = load_toml_config(default_toml)
            except Exception:
                pass
        saved_cfg = self._prefs.get("last_config")
        if isinstance(saved_cfg, dict):
            for k, v in saved_cfg.items():
                if hasattr(cfg, k):
                    try:
                        setattr(cfg, k, type(getattr(cfg, k))(v))
                    except Exception:
                        pass
        self.settings_panel.set_config(cfg, notify=False)

        show_mon = bool(self._prefs.get("show_monitor", True))
        self.mi_show_monitor.Check(show_mon)
        self.monitor_panel.Show(show_mon)
        self.right_container.Layout()

    def _get_active_child_pid(self) -> int | None:
        runner = self._active_runner
        return runner.pid if runner is not None else None

    def _on_toggle_monitor(self, _evt: wx.CommandEvent) -> None:
        show = self.mi_show_monitor.IsChecked()
        self.monitor_panel.Show(show)
        self.right_container.Layout()

    def _save_state(self) -> None:
        w, h = self.GetSize()
        out_mode, base_dir, suffix = self.settings_panel.get_output_rule()
        cfg = self.settings_panel.get_config()
        appdir = os.environ.get("APPDIR")
        saved_bin = ""
        if self._binary:
            b_str = str(self._binary)
            if not (appdir and b_str.startswith(appdir)):
                saved_bin = b_str
        prefs = {
            "win_w": w,
            "win_h": h,
            "h_sash": self.h_splitter.GetSashPosition(),
            "v_sash": self.v_splitter.GetSashPosition(),
            "show_monitor": self.mi_show_monitor.IsChecked(),
            "binary_path": saved_bin,
            "out_mode": out_mode,
            "out_base_dir": str(base_dir) if base_dir else "",
            "out_suffix": suffix,
            "last_toml_dir": self.settings_panel.get_last_toml_dir(),
            "last_config": cfg.__dict__,
        }
        save_ui_prefs(prefs)

    # ---- Logging ----

    def _append_log(self, prefix: str, msg: str, color: wx.Colour | None = None) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {prefix}{msg}\n"
        if color is not None:
            self.log_text.SetDefaultStyle(wx.TextAttr(color, self._palette.log_bg))
        else:
            self.log_text.SetDefaultStyle(wx.TextAttr(self._palette.log_fg, self._palette.log_bg))
        self.log_text.AppendText(line)
        self.log_text.ShowPosition(self.log_text.GetLastPosition())

    def _log_info(self, msg: str) -> None:
        self._append_log("", msg)

    def _log_ok(self, msg: str) -> None:
        self._append_log("✓ ", msg, self._palette.ok)

    def _log_warn(self, msg: str) -> None:
        self._append_log("⚠ ", msg, self._palette.warn)

    def _log_err(self, msg: str) -> None:
        self._append_log("✗ ", msg, self._palette.err)

    def _on_copy_log(self, _evt: wx.CommandEvent) -> None:
        if wx.TheClipboard.Open():
            wx.TheClipboard.SetData(wx.TextDataObject(self.log_text.GetValue()))
            wx.TheClipboard.Close()

    def _on_save_log(self, _evt: wx.CommandEvent) -> None:
        with wx.FileDialog(
            self,
            "ログを保存",
            defaultFile="upsampler.log",
            wildcard="Log files (*.log;*.txt)|*.log;*.txt|All files (*.*)|*.*",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(self.log_text.GetValue(), encoding="utf-8")

    # ---- Engine Status ----

    def _refresh_engine_banner(self) -> None:
        if self._binary and self._binary.is_file():
            self.engine_lbl.SetLabel(f"● エンジン準備完了 ({self._binary.name})")
            self.engine_lbl.SetForegroundColour(self._palette.ok)
            self.engine_lbl.SetToolTip(str(self._binary))
        else:
            self.engine_lbl.SetLabel("● エンジン未検出 (バイナリを設定してください)")
            self.engine_lbl.SetForegroundColour(self._palette.err)
            self.engine_lbl.SetToolTip("build/upsampler をビルドまたは選択してください")
        self.Layout()

    def _choose_binary_dialog(self) -> None:
        with wx.FileDialog(
            self,
            "upsampler 実行ファイルを選択",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self._binary = Path(dlg.GetPath())
                self._refresh_engine_banner()
                self._log_info(f"エンジンパスを変更: {self._binary}")
                for j in self._jobs:
                    self._start_inspect_job(j)

    # ---- Queue Management ----

    def _find_job(self, job_id: int | None) -> JobItem | None:
        if job_id is None:
            return None
        for j in self._jobs:
            if j.job_id == job_id:
                return j
        return None

    def _add_album_dialog(self) -> None:
        if self._running:
            return
        with wx.DirDialog(
            self,
            "アルバムフォルダを選択",
            style=wx.DD_DEFAULT_STYLE | wx.DD_DIR_MUST_EXIST,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self._add_paths([dlg.GetPath()])

    def _add_files_dialog(self) -> None:
        if self._running:
            return
        wildcard = (
            "Audio files (*.wav;*.flac;*.rf64;*.w64;*.wv;*.mp3;*.dsf;*.dff)|"
            "*.wav;*.flac;*.rf64;*.w64;*.wv;*.mp3;*.dsf;*.dff;"
            "*.WAV;*.FLAC;*.RF64;*.W64;*.WV;*.MP3;*.DSF;*.DFF|"
            "All files (*.*)|*.*"
        )
        with wx.FileDialog(
            self,
            "オーディオファイルを選択",
            wildcard=wildcard,
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST | wx.FD_MULTIPLE,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self._add_paths(dlg.GetPaths())

    def _on_drop_paths(self, raw_paths: list[str]) -> None:
        if self._running:
            self._log_warn("変換実行中はキューに追加できません。")
            return
        self._add_paths(raw_paths)

    def _add_paths(self, raw_paths: list[str]) -> None:
        mode, base_dir, suffix = self.settings_panel.get_output_rule()
        # List of (input_path, optional drop_root_dir)
        resolved_inputs: list[tuple[Path, Path | None]] = []
        skipped: list[str] = []

        for rp in raw_paths:
            p = Path(rp).resolve()
            if p.is_dir():
                subdirs = discover_audio_dirs(p)
                if subdirs:
                    for sd in subdirs:
                        resolved_inputs.append((sd, p))
                else:
                    skipped.append(f"{p.name} (対応音声ファイルなし)")
            elif p.is_file():
                if p.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                    resolved_inputs.append((p, None))
                else:
                    skipped.append(f"{p.name} (非対応形式)")

        existing_pending = {
            j.input_path.resolve() for j in self._jobs if j.status in (JobStatus.PENDING, JobStatus.INSPECTING)
        }
        added: list[JobItem] = []
        for inp, drop_root in resolved_inputs:
            if inp in existing_pending:
                continue
            existing_pending.add(inp)
            out_dir = output_dir_for_discovered(
                inp,
                drop_root=drop_root,
                mode=mode,
                base_dir=base_dir,
                suffix=suffix,
            )
            job = JobItem(
                job_id=self._next_job_id,
                input_path=inp,
                output_dir=out_dir,
                status=JobStatus.INSPECTING,
            )
            self._next_job_id += 1
            self._jobs.append(job)
            added.append(job)

        if skipped:
            self._log_warn("スキップ: " + ", ".join(skipped))

        if not added:
            if skipped:
                wx.MessageBox(
                    "追加できる対応ファイル/アルバムがありませんでした:\n" + "\n".join(skipped[:8]),
                    "入力スキップ",
                    wx.OK | wx.ICON_INFORMATION,
                    self,
                )
            return

        first_id = added[0].job_id
        self.queue_panel.refresh_jobs(self._jobs, preserve_selection_id=first_id)
        self.queue_panel.select_job_id(first_id)
        self._on_queue_selection_changed(first_id)
        self._update_execution_buttons()

        for job in added:
            self._log_info(f"キュー追加: {job.input_path} -> {job.output_dir}")
            self._start_inspect_job(job)

    def _change_job_output_dir(self, job_id: int) -> None:
        if self._running:
            return
        job = self._find_job(job_id)
        if not job:
            return
        default_path = str(job.output_dir if job.output_dir.exists() else job.output_dir.parent)
        with wx.DirDialog(
            self,
            f"「{job.display_name}」の出力フォルダを選択",
            defaultPath=default_path,
            style=wx.DD_DEFAULT_STYLE,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                job.output_dir = Path(dlg.GetPath())
                self.queue_panel.update_job_row(job)

    def _move_job(self, job_id: int, delta: int) -> None:
        if self._running:
            return
        idx = next((i for i, j in enumerate(self._jobs) if j.job_id == job_id), -1)
        if idx < 0:
            return
        new_idx = idx + delta
        if 0 <= new_idx < len(self._jobs):
            self._jobs[idx], self._jobs[new_idx] = self._jobs[new_idx], self._jobs[idx]
            self.queue_panel.refresh_jobs(self._jobs, preserve_selection_id=job_id)

    def _remove_jobs(self, job_ids: list[int]) -> None:
        if self._running:
            return
        id_set = set(job_ids)
        self._jobs = [j for j in self._jobs if j.job_id not in id_set]
        self._stale_job_ids -= id_set
        next_sel = self._jobs[0].job_id if self._jobs else None
        self.queue_panel.refresh_jobs(self._jobs, preserve_selection_id=next_sel)
        self._on_queue_selection_changed(next_sel)
        self._update_execution_buttons()

    def _clear_finished_jobs(self) -> None:
        if self._running:
            return
        self._jobs = [
            j for j in self._jobs if j.status not in (JobStatus.DONE, JobStatus.CANCELLED, JobStatus.ERROR)
        ]
        next_sel = self._jobs[0].job_id if self._jobs else None
        self.queue_panel.refresh_jobs(self._jobs, preserve_selection_id=next_sel)
        self._on_queue_selection_changed(next_sel)
        self._update_execution_buttons()

    def _clear_all_jobs(self) -> None:
        if self._running or not self._jobs:
            return
        self._jobs.clear()
        self._stale_job_ids.clear()
        self.queue_panel.refresh_jobs(self._jobs)
        self.inspector_panel.clear()
        self._update_execution_buttons()

    def _reset_job_status(self, job_id: int) -> None:
        if self._running:
            return
        job = self._find_job(job_id)
        if not job:
            return
        job.status = JobStatus.PENDING
        job.progress = 0.0
        job.phase_text = ""
        job.error_message = ""
        self.queue_panel.update_job_row(job)
        self._update_execution_buttons()

    def _on_queue_selection_changed(self, job_id: int | None) -> None:
        job = self._find_job(job_id)
        self.inspector_panel.show_job(job)
        self._update_execution_buttons()
        if job is not None and job.job_id in self._stale_job_ids and not self._running:
            self._stale_job_ids.discard(job.job_id)
            self._start_inspect_job(job)

    # ---- Live Inspection ----

    def _on_config_changed(self, _cfg: UpsamplerConfig) -> None:
        if self._running:
            return
        for j in self._jobs:
            self._stale_job_ids.add(j.job_id)
        self._replan_timer.StartOnce(350)

    def _on_output_rule_changed(self) -> None:
        pass

    def _on_replan_timer(self, _evt: wx.TimerEvent) -> None:
        if self._running:
            return
        sel_id = self.queue_panel.get_selected_job_id()
        if sel_id is not None:
            job = self._find_job(sel_id)
            if job is not None:
                self._stale_job_ids.discard(sel_id)
                self._start_inspect_job(job)

    def _reinspect_job(self, job_id: int) -> None:
        if self._running:
            return
        job = self._find_job(job_id)
        if job is not None:
            self._stale_job_ids.discard(job_id)
            self._start_inspect_job(job)

    def _start_inspect_job(self, job: JobItem) -> None:
        if self._binary is None or not self._binary.is_file():
            job.status = JobStatus.ERROR
            job.error_message = "upsampler バイナリ未検出"
            self.queue_panel.update_job_row(job)
            if self.queue_panel.get_selected_job_id() == job.job_id:
                self.inspector_panel.show_job(job)
            return

        cfg = self.settings_panel.get_config()
        if cfg.validate():
            return

        self._inspect_gen += 1
        gen = self._inspect_gen
        binary = self._binary
        job_id = job.job_id
        input_path = job.input_path
        preserve_status = job.status if job.status in (JobStatus.DONE, JobStatus.CANCELLED) else JobStatus.PENDING

        if job.inspection is None:
            job.status = JobStatus.INSPECTING
            self.queue_panel.update_job_row(job)
            if self.queue_panel.get_selected_job_id() == job_id:
                self.inspector_panel.show_job(job)

        def worker() -> None:
            try:
                ins = inspect_input(binary, input_path, cfg)
                wx.CallAfter(self._on_inspect_success, job_id, ins, preserve_status, gen)
            except Exception as exc:
                wx.CallAfter(self._on_inspect_error, job_id, str(exc))

        self._inspect_pool.submit(worker)

    def _on_inspect_success(
        self,
        job_id: int,
        ins: Any,
        restore_status: JobStatus,
        _gen: int,
    ) -> None:
        job = self._find_job(job_id)
        if job is None:
            return
        job.inspection = ins
        job.error_message = ""
        if job.status == JobStatus.INSPECTING:
            job.status = restore_status
        self.queue_panel.update_job_row(job)
        if self.queue_panel.get_selected_job_id() == job_id:
            self.inspector_panel.show_job(job)
        self._update_execution_buttons()

    def _on_inspect_error(self, job_id: int, err: str) -> None:
        job = self._find_job(job_id)
        if job is None:
            return
        job.status = JobStatus.ERROR
        job.error_message = err
        self.queue_panel.update_job_row(job)
        self._log_err(f"解析失敗 ({job.input_path.name}): {err}")
        if self.queue_panel.get_selected_job_id() == job_id:
            self.inspector_panel.show_job(job)
        self._update_execution_buttons()

    # ---- Batch Execution ----

    def _update_execution_buttons(self) -> None:
        has_jobs = len(self._jobs) > 0
        has_sel = self.queue_panel.get_selected_job_id() is not None
        self.btn_start.Enable((not self._running) and has_jobs)
        self.btn_start_sel.Enable((not self._running) and has_sel)
        self.btn_analyze_json.Enable((not self._running) and has_jobs)
        self.btn_cancel.Enable(self._running)
        self.mi_start_all.Enable((not self._running) and has_jobs)
        self.mi_start_sel.Enable((not self._running) and has_sel)
        self.mi_analyze_all.Enable((not self._running) and has_jobs)
        self.mi_cancel.Enable(self._running)
        self.mi_run_tests.Enable(not self._running)

    def _start_queue(self, selected_only: bool = False, target_job_id: int | None = None) -> None:
        if self._running:
            return
        if self._binary is None or not self._binary.is_file():
            wx.MessageBox(
                "upsampler 実行バイナリが見つかりません。\n[ツール] → [upsampler バイナリパスを設定] から指定してください。",
                "バイナリ未検出",
                wx.OK | wx.ICON_ERROR,
                self,
            )
            return

        cfg = self.settings_panel.get_config()
        errs = cfg.validate()
        if errs:
            wx.MessageBox(
                "設定にエラーがあります:\n\n" + "\n".join(f"• {e}" for e in errs),
                "設定エラー",
                wx.OK | wx.ICON_WARNING,
                self,
            )
            return

        if selected_only:
            jid = target_job_id if target_job_id is not None else self.queue_panel.get_selected_job_id()
            job = self._find_job(jid)
            if job is None:
                return
            targets = [job]
        else:
            targets = [
                j
                for j in self._jobs
                if j.status in (JobStatus.PENDING, JobStatus.INSPECTING, JobStatus.CANCELLED, JobStatus.ERROR)
            ]
            if not targets and self._jobs:
                ans = wx.MessageBox(
                    "待機中のジョブがありません。完了済みの全ジョブを再実行しますか？",
                    "再実行の確認",
                    wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION,
                    self,
                )
                if ans == wx.YES:
                    targets = list(self._jobs)
                else:
                    return
            if not targets:
                return

        # Non-blocking physical RAM pre-warning (execution is never blocked by RAM limits)
        ram_warn_jobs = [
            j for j in targets if j.inspection is not None and j.inspection.ram_warning
        ]
        for j in ram_warn_jobs:
            assert j.inspection is not None
            req_s = format_bytes(j.inspection.max_estimated_bytes)
            avail_b = j.inspection.available_ram_bytes or j.inspection.total_ram_bytes
            avail_s = format_bytes(avail_b) if avail_b > 0 else "不明"
            self._log_warn(
                f"物理RAM事前警告 ({j.display_name}): 推定ピークメモリ {req_s} / 利用可能RAM {avail_s} — "
                "ブロックせず実行を続行します (メモリ逼迫時は4倍出力または dd107 精度への切替を推奨)。"
            )

        has_16x_out = any(
            (j.inspection is not None and any(t.out_rate > 655350 for t in j.inspection.tracks))
            for j in targets
        )
        for adv in cfg.advisory_warnings(has_over_655k_output=has_16x_out):
            self._log_warn(adv)

        for j in targets:
            j.status = JobStatus.PENDING
            j.progress = 0.0
            j.phase_text = ""
            j.error_message = ""
            j.peak_dbfs = None
            j.gain_db = None
            j.elapsed_sec = None
            self.queue_panel.update_job_row(j)

        self._running = True
        self._cancel_requested = False
        self._batch_start_time = time.monotonic()
        self.settings_panel.set_editable(False)
        self.queue_panel.set_busy(True)
        self._update_execution_buttons()
        self.progress_gauge.SetValue(0)
        self.pct_lbl.SetLabel("0%")
        self.peak_badge_lbl.SetLabel("")
        self._clock_timer.Start(1000)

        target_ids = [j.job_id for j in targets]
        binary = self._binary
        self._log_info(
            f"バッチ変換開始: {len(target_ids)} ジョブ "
            f"({cfg.output_format.upper()} {cfg.bit_depth}-bit {cfg.sample_format}, "
            f"44.1k→{cfg.target_rate_44k}Hz, 48k→{cfg.target_rate_48k}Hz, "
            f"precision={cfg.precision}, profile={cfg.filter_profile}, "
            f"tap_in={cfg.tap_length:,}, headroom={cfg.headroom_db:+.2f}dB)"
        )

        threading.Thread(
            target=self._batch_worker,
            args=(binary, target_ids, cfg.clone()),
            daemon=True,
        ).start()

    def _cancel_execution(self) -> None:
        if not self._running:
            return
        self._cancel_requested = True
        self.status_lbl.SetLabel("キャンセル中...")
        self.btn_cancel.Enable(False)
        self._log_warn("ユーザーによりキャンセルが要求されました。")
        runner = self._active_runner
        if runner is not None:
            threading.Thread(target=runner.cancel, daemon=True).start()
        with self._active_runners_lock:
            runners = list(self._active_runners)
        for r in runners:
            threading.Thread(target=r.cancel, daemon=True).start()

    def _on_clock_timer(self, _evt: wx.TimerEvent) -> None:
        if self._running:
            elapsed = time.monotonic() - self._batch_start_time
            self.elapsed_lbl.SetLabel(f"経過: {format_duration(elapsed)}")

    def _batch_worker(self, binary: Path, job_ids: list[int], cfg: UpsamplerConfig) -> None:
        total_jobs = len(job_ids)
        completed = 0
        failed = 0

        for pos, job_id in enumerate(job_ids, start=1):
            if self._cancel_requested:
                break
            job = self._find_job(job_id)
            if job is None:
                continue

            runner = JobRunner(binary)
            self._active_runner = runner
            wx.CallAfter(self._on_job_begin, job_id, pos, total_jobs)

            last_err = ""

            def handle_event(ev: dict[str, Any], jid: int = job_id, p_idx: int = pos) -> None:
                nonlocal last_err
                if ev.get("event") == "error":
                    last_err = str(ev.get("message", "unknown error"))
                wx.CallAfter(self._on_job_event, jid, p_idx, total_jobs, ev)

            def handle_raw(line: str) -> None:
                wx.CallAfter(self._log_info, f"  {line}")

            t0 = time.monotonic()
            rc = runner.run(job.input_path, job.output_dir, cfg, handle_event, handle_raw)
            elapsed = time.monotonic() - t0
            self._active_runner = None

            if self._cancel_requested or runner.cancelled:
                wx.CallAfter(self._on_job_finished, job_id, JobStatus.CANCELLED, elapsed, "キャンセルされました")
                break
            elif rc == 0:
                completed += 1
                wx.CallAfter(self._on_job_finished, job_id, JobStatus.DONE, elapsed, "")
            else:
                failed += 1
                err_msg = last_err or f"終了コード {rc}"
                wx.CallAfter(self._on_job_finished, job_id, JobStatus.ERROR, elapsed, err_msg)

        wx.CallAfter(self._on_batch_complete, completed, failed, total_jobs, self._cancel_requested)

    def _on_job_begin(self, job_id: int, pos: int, total_jobs: int) -> None:
        job = self._find_job(job_id)
        if not job:
            return
        job.status = JobStatus.RUNNING
        job.progress = 0.0
        job.phase_text = "開始中"
        self.queue_panel.update_job_row(job)
        self.progress_gauge.SetValue(0)
        self.pct_lbl.SetLabel("0%")
        self.peak_badge_lbl.SetLabel("")
        self.status_lbl.SetLabel(f"[{pos}/{total_jobs}] {job.display_name} — 準備中...")
        self._log_info(f"▶ [{pos}/{total_jobs}] 開始: {job.display_name} -> {job.output_dir}")

    def _on_job_event(self, job_id: int, pos: int, total_jobs: int, ev: dict[str, Any]) -> None:
        job = self._find_job(job_id)
        if not job:
            return
        kind = str(ev.get("event", ""))
        overall = ev.get("overall_progress")
        if overall is not None:
            frac = max(0.0, min(1.0, float(overall)))
            job.progress = frac
            self.progress_gauge.SetValue(int(round(frac * 1000)))
            self.pct_lbl.SetLabel(f"{int(round(frac * 100))}%")

        if kind == "track_start":
            p = int(ev.get("pass", 1))
            ps = int(ev.get("passes", 2))
            ti = int(ev.get("track_index", 0)) + 1
            tn = int(ev.get("tracks", 1))
            fn = str(ev.get("filename", ""))
            action = "ピーク検出" if (ps == 2 and p == 1) else "変換"
            job.phase_text = f"Pass {p}/{ps} {action} ({ti}/{tn})"
            self.status_lbl.SetLabel(f"[{pos}/{total_jobs}] {job.display_name} | Pass {p}/{ps} {action} ({ti}/{tn}): {fn}")
            self.queue_panel.update_job_row(job)
            self._log_info(f"  [Pass {p}/{ps}] ({ti}/{tn}) {action}: {fn}")

        elif kind == "track_progress":
            p = int(ev.get("pass", 1))
            ps = int(ev.get("passes", 2))
            ti = int(ev.get("track_index", 0)) + 1
            tn = int(ev.get("tracks", 1))
            ch = int(ev.get("channel", 1))
            chs = int(ev.get("channels", 2))
            blk = int(ev.get("block", 1))
            ck = int(ev.get("chunk", ev.get("block", 1)))
            cks = int(ev.get("chunks", ev.get("blocks", 1)))
            action = "ピーク検出" if (ps == 2 and p == 1) else "変換"
            ck_txt = f" Chunk {ck}/{cks}" if cks > 0 else ""
            job.phase_text = f"Pass {p}/{ps} ({ti}/{tn}){ck_txt}"
            self.status_lbl.SetLabel(
                f"[{pos}/{total_jobs}] {job.display_name} | Pass {p}/{ps} {action} ({ti}/{tn}){ck_txt}"
            )
            self.queue_panel.update_job_row(job)

        elif kind == "album_peak":
            pk = float(ev.get("peak_dbfs", -999.0))
            gn = float(ev.get("gain_db", 0.0))
            job.peak_dbfs = pk
            job.gain_db = gn
            pk_s = f"{pk:.2f} dBFS" if pk > -500 else "-∞ dBFS"
            self.peak_badge_lbl.SetLabel(f"Peak: {pk_s}  |  Gain: {gn:+.2f} dB")
            self.queue_panel.update_job_row(job)
            self._log_info(f"  アルバムピーク: {pk_s}, 適用ゲイン: {gn:+.2f} dB")

        elif kind == "write_flac":
            fn = str(ev.get("filename", ""))
            fmt = str(ev.get("format", "flac")).upper()
            ti = int(ev.get("track_index", 0)) + 1
            tn = int(ev.get("tracks", 1))
            self.status_lbl.SetLabel(f"[{pos}/{total_jobs}] {job.display_name} | {fmt}書出 ({ti}/{tn}): {fn}")

        elif kind == "artwork_copied":
            fn = str(ev.get("filename", ""))
            self._log_info(f"  アートワークコピー: {fn}")

        elif kind == "warning":
            msg = str(ev.get("message", ""))
            if msg:
                self._log_warn(f"  {msg}")

        elif kind == "done":
            if "peak_dbfs" in ev:
                job.peak_dbfs = float(ev["peak_dbfs"])
            if "gain_db" in ev:
                job.gain_db = float(ev["gain_db"])

        elif kind == "error":
            msg = str(ev.get("message", ""))
            self._log_err(f"  エラー: {msg}")

    def _on_job_finished(self, job_id: int, status: JobStatus, elapsed: float, err_msg: str) -> None:
        job = self._find_job(job_id)
        if not job:
            return
        job.status = status
        job.elapsed_sec = elapsed
        job.error_message = err_msg
        if status == JobStatus.DONE:
            job.progress = 1.0
            self.progress_gauge.SetValue(1000)
            self.pct_lbl.SetLabel("100%")
            self._log_ok(f"完了: {job.display_name} ({format_duration(elapsed)}) -> {job.output_dir}")
        elif status == JobStatus.CANCELLED:
            self._log_warn(f"キャンセル: {job.display_name}")
        else:
            self._log_err(f"失敗: {job.display_name} — {err_msg}")
        self.queue_panel.update_job_row(job)

    def _on_batch_complete(self, completed: int, failed: int, total: int, cancelled: bool) -> None:
        self._running = False
        self._clock_timer.Stop()
        total_elapsed = time.monotonic() - self._batch_start_time
        self.elapsed_lbl.SetLabel(f"合計: {format_duration(total_elapsed)}")

        self.settings_panel.set_editable(True)
        self.queue_panel.set_busy(False)
        self._update_execution_buttons()

        if cancelled:
            self.status_lbl.SetLabel(f"キャンセル済み (完了 {completed}/{total})")
            self._log_warn(f"バッチ処理を中断しました (完了 {completed}/{total}, 経過 {format_duration(total_elapsed)})。")
        elif failed > 0:
            self.status_lbl.SetLabel(f"完了 (成功 {completed} / エラー {failed})")
            self._log_warn(f"バッチ処理終了: 成功 {completed}, エラー {failed} (合計 {format_duration(total_elapsed)})。")
        else:
            self.status_lbl.SetLabel(f"すべての変換が完了しました ({completed}/{total} ジョブ)")
            self._log_ok(f"すべての変換が完了しました ({completed}/{total} ジョブ, 合計 {format_duration(total_elapsed)})。")

    # ---- Batch AI Profile Summary JSON Export ----

    def _start_analyze_queue(self) -> None:
        if self._running:
            return
        if self._binary is None or not self._binary.is_file():
            wx.MessageBox(
                "upsampler 実行バイナリが見つかりません。\n[ツール] → [upsampler バイナリパスを設定] から指定してください。",
                "バイナリ未検出",
                wx.OK | wx.ICON_ERROR,
                self,
            )
            return
        if not self._jobs:
            wx.MessageBox("解析対象のアルバムがキューにありません。", "キューが空です", wx.OK | wx.ICON_INFORMATION, self)
            return

        cfg = self.settings_panel.get_config()
        errs = cfg.validate()
        if errs:
            wx.MessageBox(
                "設定にエラーがあります:\n\n" + "\n".join(f"• {e}" for e in errs),
                "設定エラー",
                wx.OK | wx.ICON_WARNING,
                self,
            )
            return

        ans = wx.MessageBox(
            f"キュー内の {len(self._jobs)} アルバムを並列解析し、各曲フォルダへ <アルバム名>.upsampler.json と\n"
            "1 アルバム分の library_index.upsampler.json を出力します（音声変換は行いません）。\n\n"
            "すでに解析済み (*.upsampler.json が存在) のアルバムはスキップしますか？\n"
            "  • [はい]: 既存 JSON をスキップ（差分解析・推奨）\n"
            "  • [いいえ]: すべて再解析して上書き",
            "要約JSON一括出力",
            wx.YES_NO | wx.CANCEL | wx.YES_DEFAULT | wx.ICON_QUESTION,
            self,
        )
        if ans == wx.CANCEL:
            return
        skip_existing = ans == wx.YES

        targets = list(self._jobs)
        self._running = True
        self._cancel_requested = False
        self._batch_start_time = time.monotonic()
        self.settings_panel.set_editable(False)
        self.queue_panel.set_busy(True)
        self._update_execution_buttons()
        self.right_nb.SetSelection(1)  # Switch to execution log tab
        self.progress_gauge.SetValue(0)
        self.pct_lbl.SetLabel("0%")
        self.peak_badge_lbl.SetLabel("")
        self._clock_timer.Start(500)

        cpu_cnt = os.cpu_count() or 2
        auto_workers = max(1, cpu_cnt // 2)
        max_workers = max(1, min(cfg.threads if cfg.threads > 0 else auto_workers, len(targets)))

        mode_str = "差分スキップあり" if skip_existing else "全件再解析"
        self._log_info(
            f"要約JSON一括出力開始: {len(targets)} アルバム ({mode_str}, "
            f"{max_workers} 並列, adaptive_mode={cfg.adaptive_mode}, multiband={cfg.adaptive_multiband})"
        )

        binary = self._binary
        cfg_snap = cfg.clone()

        def analyze_one(idx: int, job: JobItem) -> tuple[int, JobItem, int, Path | None, bool, float, str]:
            if self._cancel_requested:
                return (idx, job, -1, None, False, 0.0, "cancelled")
            t0 = time.monotonic()
            runner = JobRunner(binary)
            with self._active_runners_lock:
                self._active_runners.add(runner)
            saved_here: list[tuple[Path, bool]] = []
            err_msgs: list[str] = []

            def on_ev(ev: dict[str, Any]) -> None:
                kind = ev.get("event")
                if kind == "analyze_saved":
                    p_str = str(ev.get("path", ""))
                    if p_str:
                        saved_here.append((Path(p_str), bool(ev.get("skipped", False))))
                elif kind == "error":
                    err_msgs.append(str(ev.get("message", "")))

            def on_raw(line: str) -> None:
                wx.CallAfter(self._log_info, f"  [{job.display_name}] {line}")

            try:
                rc = runner.run_analyze_save(
                    job.input_path,
                    cfg_snap,
                    skip_existing=skip_existing,
                    on_event=on_ev,
                    on_raw_log=on_raw,
                )
            finally:
                with self._active_runners_lock:
                    self._active_runners.discard(runner)

            dt = time.monotonic() - t0
            if self._cancel_requested or runner.cancelled:
                return (idx, job, -1, None, False, dt, "cancelled")
            if rc == 0 and saved_here:
                sp, was_skipped = saved_here[-1]
                try:
                    idx_file = sp.parent / "library_index.upsampler.json"
                    if (not was_skipped) or (not idx_file.is_file()):
                        build_library_index([sp], idx_file)
                except Exception as exc:
                    wx.CallAfter(self._log_warn, f"library_index.upsampler.json 生成失敗 ({job.display_name}): {exc}")
                return (idx, job, 0, sp, was_skipped, dt, "")
            emsg = err_msgs[-1] if err_msgs else f"終了コード {rc}"
            return (idx, job, rc, None, False, dt, emsg)

        def batch_worker() -> None:
            written_cnt = 0
            skipped_cnt = 0
            failed_cnt = 0
            failed_names: list[str] = []
            done_cnt = 0
            total = len(targets)

            wx.CallAfter(
                self.status_lbl.SetLabel,
                f"要約JSON並列解析: 0 / {total} アルバム完了（実行中 {min(max_workers, total)} 件）",
            )

            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="analyze") as pool:
                futures = [pool.submit(analyze_one, idx, job) for idx, job in enumerate(targets, start=1)]
                for fut in as_completed(futures):
                    idx, job, rc, sp, was_skipped, dt, emsg = fut.result()
                    if emsg == "cancelled":
                        if dt > 0.0:
                            wx.CallAfter(self._log_warn, f"キャンセル: {job.display_name}")
                        continue
                    done_cnt += 1
                    with self._active_runners_lock:
                        active_now = len(self._active_runners)
                    pct = int(round(1000.0 * done_cnt / max(1, total)))
                    wx.CallAfter(self.progress_gauge.SetValue, pct)
                    wx.CallAfter(self.pct_lbl.SetLabel, f"{pct // 10}%")
                    wx.CallAfter(
                        self.status_lbl.SetLabel,
                        f"要約JSON並列解析: {done_cnt} / {total} アルバム完了（実行中 {active_now} 件）",
                    )
                    if rc == 0 and sp is not None:
                        if was_skipped:
                            skipped_cnt += 1
                            wx.CallAfter(self._log_info, f"[{done_cnt}/{total}] スキップ (既存): {sp}")
                        else:
                            written_cnt += 1
                            wx.CallAfter(self._log_ok, f"[{done_cnt}/{total}] 保存 ({format_duration(dt)}): {sp}")
                    else:
                        failed_cnt += 1
                        failed_names.append(f"{job.display_name}: {emsg}")
                        wx.CallAfter(self._log_err, f"[{done_cnt}/{total}] 解析失敗 ({job.display_name}): {emsg}")

            if failed_names:
                wx.CallAfter(self._log_warn, "失敗したアルバム一覧:\n  • " + "\n  • ".join(failed_names))

            wx.CallAfter(
                self._on_analyze_batch_complete,
                written_cnt,
                skipped_cnt,
                failed_cnt,
                total,
                self._cancel_requested,
            )

        threading.Thread(target=batch_worker, daemon=True).start()

    def _on_analyze_batch_complete(
        self,
        written: int,
        skipped: int,
        failed: int,
        total: int,
        cancelled: bool,
    ) -> None:
        self._running = False
        self._clock_timer.Stop()
        total_elapsed = time.monotonic() - self._batch_start_time
        self.elapsed_lbl.SetLabel(f"合計: {format_duration(total_elapsed)}")
        self.settings_panel.set_editable(True)
        self.queue_panel.set_busy(False)
        self._update_execution_buttons()

        summary = f"新規 {written} / スキップ {skipped}" + (f" / エラー {failed}" if failed else "")
        if cancelled:
            self.status_lbl.SetLabel(f"要約JSON出力をキャンセルしました ({summary})")
            self._log_warn(f"要約JSON一括出力を中断しました ({summary}, 経過 {format_duration(total_elapsed)})。")
        elif failed > 0:
            self.status_lbl.SetLabel(f"要約JSON出力終了 ({summary})")
            self._log_warn(f"要約JSON一括出力終了: {summary} (合計 {format_duration(total_elapsed)})。")
        else:
            self.status_lbl.SetLabel(f"要約JSON一括出力が完了しました ({summary})")
            self._log_ok(f"要約JSON一括出力が完了しました ({summary}, 合計 {format_duration(total_elapsed)})。")

    # ---- Verification Tests Runner ----

    def _run_verification_tests(self) -> None:
        if self._running:
            return
        tbin = find_tests_binary(self._binary)
        if tbin is None:
            wx.MessageBox(
                "upsampler_tests バイナリが見つかりません。\n`cmake --build build` でビルドしてください。",
                "テストバイナリ未検出",
                wx.OK | wx.ICON_WARNING,
                self,
            )
            return

        self.right_nb.SetSelection(1)  # Switch to Log tab
        self._log_info(f"=== 自動検証テスト実行: {tbin} ===")
        self.mi_run_tests.Enable(False)

        def worker() -> None:
            try:
                proc = subprocess.Popen(
                    [str(tbin)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    ln = line.rstrip("\r\n")
                    if ln:
                        wx.CallAfter(self._log_info, ln)
                rc = proc.wait()
                if rc == 0:
                    wx.CallAfter(self._log_ok, "自動検証テスト 全13スイートすべてパスしました。")
                else:
                    wx.CallAfter(self._log_err, f"自動検証テスト失敗 (exit code {rc})")
            except Exception as exc:
                wx.CallAfter(self._log_err, f"テスト実行エラー: {exc}")
            finally:
                wx.CallAfter(self._update_execution_buttons)

        threading.Thread(target=worker, daemon=True).start()

    # ---- Dialogs & Close ----

    def _show_about(self) -> None:
        wx.MessageBox(
            f"upsampler Studio v{__version__}\n\n"
            "オフライン・バッチ処理型ハイレゾオーディオアップサンプラー GUI\n"
            "• 最大16倍 (705.6 / 768 kHz) シングルステージ変換\n"
            "• 64 / 107 / 128 / 256-bit リニアフェーズ Sinc & DPSS Slepian 最適FIR\n"
            "• WavPack (.wv: PCM/DSD入力, 24/32i・32f出力, APEv2+16MB画像) 対応\n"
            "• FLAC (24/32i) / WAV・RF64 (24/32i, 32/64f) / Wave64 (.w64) 対応\n"
            "• ギャップレスアルバム処理 & 2パスISP統一 + 固定ヘッドルーム & RNE丸め\n\n"
            "Cross-platform GUI powered by wxPython 4.2",
            "upsampler Studio について",
            wx.OK | wx.ICON_INFORMATION,
            self,
        )

    def _on_close(self, evt: wx.CloseEvent) -> None:
        if self._running:
            ans = wx.MessageBox(
                "現在アップサンプリング処理を実行中です。\n処理をキャンセルして終了しますか？",
                "終了確認",
                wx.YES_NO | wx.NO_DEFAULT | wx.ICON_WARNING,
                self,
            )
            if ans != wx.YES:
                evt.Veto()
                return
            self._cancel_requested = True
            if self._active_runner is not None:
                self._active_runner.cancel()
            with self._active_runners_lock:
                for r in list(self._active_runners):
                    r.cancel()
        self._inspect_pool.shutdown(wait=False, cancel_futures=True)
        self._save_state()
        evt.Skip()
