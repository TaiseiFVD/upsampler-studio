"""Batch queue panel with drag-and-drop, reordering, output overrides, and status display."""

from __future__ import annotations

from typing import Callable

import wx

from .models import JobItem, JobStatus, format_duration
from .theme import Palette, make_bold_font
from .widgets import PathDropTarget


class QueuePanel(wx.Panel):
    """Displays and manages the batch queue of albums and audio files."""

    def __init__(
        self,
        parent: wx.Window,
        palette: Palette,
        on_add_folder: Callable[[], None],
        on_add_files: Callable[[], None],
        on_drop_paths: Callable[[list[str]], None],
        on_selection_changed: Callable[[int | None], None],
        on_change_output_dir: Callable[[int], None],
        on_move_job: Callable[[int, int], None],
        on_remove_jobs: Callable[[list[int]], None],
        on_clear_finished: Callable[[], None],
        on_reinspect_selected: Callable[[int], None],
        on_run_selected: Callable[[int], None],
        on_reset_job: Callable[[int], None],
        on_open_path: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self._palette = palette
        self._on_add_folder = on_add_folder
        self._on_add_files = on_add_files
        self._on_drop_paths = on_drop_paths
        self._on_selection_changed = on_selection_changed
        self._on_change_output_dir = on_change_output_dir
        self._on_move_job = on_move_job
        self._on_remove_jobs = on_remove_jobs
        self._on_clear_finished = on_clear_finished
        self._on_reinspect_selected = on_reinspect_selected
        self._on_run_selected = on_run_selected
        self._on_reset_job = on_reset_job
        self._on_open_path = on_open_path

        self._jobs: list[JobItem] = []
        self._busy = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)
        pad = self.FromDIP(6)

        # Header & toolbar
        top = wx.BoxSizer(wx.HORIZONTAL)
        title = wx.StaticText(self, label="バッチ変換キュー (ファイル / アルバムフォルダをドラッグ＆ドロップ可)")
        title.SetFont(make_bold_font(self))
        top.Add(title, 1, wx.ALIGN_CENTER_VERTICAL)

        self.count_lbl = wx.StaticText(self, label="0 ジョブ")
        self.count_lbl.SetForegroundColour(self._palette.muted_fg)
        top.Add(self.count_lbl, 0, wx.ALIGN_CENTER_VERTICAL)
        root.Add(top, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, pad)

        bar = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_add_dir = wx.Button(self, label="+ アルバム追加")
        self.btn_add_dir.SetToolTip("アルバムフォルダを追加（トラック番号順に自動ソート・ギャップレス対応）")
        self.btn_add_dir.Bind(wx.EVT_BUTTON, lambda _e: self._on_add_folder())

        self.btn_add_files = wx.Button(self, label="+ ファイル追加")
        self.btn_add_files.SetToolTip("WAV / RF64 / W64 / FLAC / WavPack (.wv) / DSF / DFF ファイルを追加")
        self.btn_add_files.Bind(wx.EVT_BUTTON, lambda _e: self._on_add_files())

        self.btn_out_dir = wx.Button(self, label="出力先変更...")
        self.btn_out_dir.Bind(wx.EVT_BUTTON, self._on_btn_out_dir)

        self.btn_up = wx.Button(self, label="↑", size=(self.FromDIP(32), -1))
        self.btn_up.SetToolTip("選択ジョブを上へ移動")
        self.btn_up.Bind(wx.EVT_BUTTON, lambda _e: self._move_selected(-1))

        self.btn_down = wx.Button(self, label="↓", size=(self.FromDIP(32), -1))
        self.btn_down.SetToolTip("選択ジョブを下へ移動")
        self.btn_down.Bind(wx.EVT_BUTTON, lambda _e: self._move_selected(1))

        self.btn_reinspect = wx.Button(self, label="再解析")
        self.btn_reinspect.SetToolTip("選択中のジョブを現在の設定で再解析")
        self.btn_reinspect.Bind(wx.EVT_BUTTON, self._on_btn_reinspect)

        self.btn_remove = wx.Button(self, label="削除")
        self.btn_remove.Bind(wx.EVT_BUTTON, self._on_btn_remove)

        self.btn_clear_done = wx.Button(self, label="完了クリア")
        self.btn_clear_done.Bind(wx.EVT_BUTTON, lambda _e: self._on_clear_finished())

        bar.Add(self.btn_add_dir, 0, wx.RIGHT, 4)
        bar.Add(self.btn_add_files, 0, wx.RIGHT, 8)
        bar.Add(self.btn_out_dir, 0, wx.RIGHT, 4)
        bar.Add(self.btn_up, 0, wx.RIGHT, 2)
        bar.Add(self.btn_down, 0, wx.RIGHT, 8)
        bar.Add(self.btn_reinspect, 0, wx.RIGHT, 4)
        bar.Add(self.btn_remove, 0, wx.RIGHT, 4)
        bar.Add(self.btn_clear_done, 0)
        root.Add(bar, 0, wx.EXPAND | wx.ALL, pad)

        # Queue list
        self.list_ctrl = wx.ListCtrl(
            self,
            style=wx.LC_REPORT | wx.BORDER_SUNKEN,
        )
        cols = [
            ("#", 38, wx.LIST_FORMAT_RIGHT),
            ("入力 (アルバム / ファイル)", 230, wx.LIST_FORMAT_LEFT),
            ("曲数", 54, wx.LIST_FORMAT_RIGHT),
            ("出力フォルダ", 230, wx.LIST_FORMAT_LEFT),
            ("状態", 140, wx.LIST_FORMAT_LEFT),
            ("ピーク / ゲイン", 145, wx.LIST_FORMAT_RIGHT),
        ]
        for i, (label, width, fmt) in enumerate(cols):
            self.list_ctrl.InsertColumn(i, label, format=fmt, width=self.FromDIP(width))

        self.list_ctrl.Bind(wx.EVT_LIST_ITEM_SELECTED, self._on_item_selected)
        self.list_ctrl.Bind(wx.EVT_LIST_ITEM_DESELECTED, self._on_item_deselected)
        self.list_ctrl.Bind(wx.EVT_LIST_ITEM_RIGHT_CLICK, self._on_context_menu)
        self.list_ctrl.Bind(wx.EVT_KEY_DOWN, self._on_key_down)
        self.list_ctrl.SetDropTarget(PathDropTarget(self._on_drop_paths))

        root.Add(self.list_ctrl, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, pad)
        self.SetSizer(root)
        self._update_buttons()

    # ---- Public API ----

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_buttons()

    def get_selected_job_id(self) -> int | None:
        idx = self.list_ctrl.GetFirstSelected()
        if idx == -1 or idx >= len(self._jobs):
            return None
        return self._jobs[idx].job_id

    def get_selected_job_ids(self) -> list[int]:
        ids: list[int] = []
        idx = self.list_ctrl.GetFirstSelected()
        while idx != -1:
            if idx < len(self._jobs):
                ids.append(self._jobs[idx].job_id)
            idx = self.list_ctrl.GetNextSelected(idx)
        return ids

    def select_job_id(self, job_id: int) -> None:
        for i, j in enumerate(self._jobs):
            if j.job_id == job_id:
                self.list_ctrl.Select(i)
                self.list_ctrl.Focus(i)
                self.list_ctrl.EnsureVisible(i)
                break

    def refresh_jobs(self, jobs: list[JobItem], preserve_selection_id: int | None = None) -> None:
        if preserve_selection_id is None:
            preserve_selection_id = self.get_selected_job_id()
        self._jobs = list(jobs)

        self.list_ctrl.Freeze()
        try:
            self.list_ctrl.DeleteAllItems()
            for idx, job in enumerate(self._jobs):
                row = self.list_ctrl.InsertItem(idx, str(idx + 1))
                self._populate_row(row, job)
            if preserve_selection_id is not None:
                for idx, job in enumerate(self._jobs):
                    if job.job_id == preserve_selection_id:
                        self.list_ctrl.Select(idx)
                        self.list_ctrl.Focus(idx)
                        break
        finally:
            self.list_ctrl.Thaw()

        total = len(self._jobs)
        done = sum(1 for j in self._jobs if j.status == JobStatus.DONE)
        pending = sum(1 for j in self._jobs if j.status in (JobStatus.PENDING, JobStatus.INSPECTING))
        self.count_lbl.SetLabel(f"{total} ジョブ (待機 {pending} / 完了 {done})")
        self._update_buttons()

    def update_job_row(self, job: JobItem) -> None:
        for idx, j in enumerate(self._jobs):
            if j.job_id == job.job_id:
                self._jobs[idx] = job
                self._populate_row(idx, job)
                break
        total = len(self._jobs)
        done = sum(1 for j in self._jobs if j.status == JobStatus.DONE)
        pending = sum(1 for j in self._jobs if j.status in (JobStatus.PENDING, JobStatus.INSPECTING))
        self.count_lbl.SetLabel(f"{total} ジョブ (待機 {pending} / 完了 {done})")

    def _populate_row(self, row: int, job: JobItem) -> None:
        prefix = "[ALBUM] " if job.is_directory else "[FILE] "
        self.list_ctrl.SetItem(row, 1, f"{prefix}{job.display_name}")

        if job.inspection is not None:
            tr_str = f"{job.inspection.track_count}"
        else:
            tr_str = "..." if job.status == JobStatus.INSPECTING else "-"
        self.list_ctrl.SetItem(row, 2, tr_str)
        self.list_ctrl.SetItem(row, 3, str(job.output_dir))

        if job.status == JobStatus.RUNNING:
            pct = int(round(job.progress * 100))
            st_str = f"{job.phase_text or '処理中'} ({pct}%)"
        elif job.status == JobStatus.DONE and job.elapsed_sec is not None:
            st_str = f"完了 ({format_duration(job.elapsed_sec)})"
        elif job.status == JobStatus.ERROR and job.error_message:
            st_str = f"エラー: {job.error_message[:28]}"
        elif job.inspection and job.inspection.has_plan_errors:
            st_str = "⚠ 設定エラーあり"
        elif job.inspection and job.inspection.ram_warning:
            st_str = "⚠ 物理RAM注意"
        else:
            st_str = job.status.value
        self.list_ctrl.SetItem(row, 4, st_str)

        if job.peak_dbfs is not None and job.gain_db is not None:
            pk = f"{job.peak_dbfs:.2f} dBFS" if job.peak_dbfs > -500 else "-∞ dBFS"
            gn = f"{job.gain_db:+.2f} dB"
            self.list_ctrl.SetItem(row, 5, f"{pk} / {gn}")
        else:
            self.list_ctrl.SetItem(row, 5, "-")

        if job.status == JobStatus.DONE:
            self.list_ctrl.SetItemTextColour(row, self._palette.ok)
        elif job.status == JobStatus.RUNNING:
            self.list_ctrl.SetItemTextColour(row, self._palette.accent)
        elif job.status == JobStatus.ERROR or (job.inspection and job.inspection.has_plan_errors):
            self.list_ctrl.SetItemTextColour(row, self._palette.err)
        elif job.status == JobStatus.CANCELLED or (job.inspection and job.inspection.ram_warning):
            self.list_ctrl.SetItemTextColour(row, self._palette.warn)
        else:
            self.list_ctrl.SetItemTextColour(row, wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))

    # ---- Events ----

    def _update_buttons(self) -> None:
        sel = self.get_selected_job_id()
        has_sel = sel is not None
        self.btn_add_dir.Enable(not self._busy)
        self.btn_add_files.Enable(not self._busy)
        self.btn_out_dir.Enable((not self._busy) and has_sel)
        self.btn_up.Enable((not self._busy) and has_sel)
        self.btn_down.Enable((not self._busy) and has_sel)
        self.btn_reinspect.Enable((not self._busy) and has_sel)
        self.btn_remove.Enable((not self._busy) and has_sel)
        self.btn_clear_done.Enable((not self._busy) and any(
            j.status in (JobStatus.DONE, JobStatus.CANCELLED, JobStatus.ERROR) for j in self._jobs
        ))

    def _on_item_selected(self, _evt: wx.ListEvent) -> None:
        self._update_buttons()
        self._on_selection_changed(self.get_selected_job_id())

    def _on_item_deselected(self, _evt: wx.ListEvent) -> None:
        wx.CallAfter(self._after_deselect)

    def _after_deselect(self) -> None:
        self._update_buttons()
        self._on_selection_changed(self.get_selected_job_id())

    def _on_btn_out_dir(self, _evt: wx.CommandEvent) -> None:
        jid = self.get_selected_job_id()
        if jid is not None:
            self._on_change_output_dir(jid)

    def _move_selected(self, delta: int) -> None:
        jid = self.get_selected_job_id()
        if jid is not None:
            self._on_move_job(jid, delta)

    def _on_btn_reinspect(self, _evt: wx.CommandEvent) -> None:
        jid = self.get_selected_job_id()
        if jid is not None:
            self._on_reinspect_selected(jid)

    def _on_btn_remove(self, _evt: wx.CommandEvent) -> None:
        ids = self.get_selected_job_ids()
        if ids:
            self._on_remove_jobs(ids)

    def _on_key_down(self, evt: wx.KeyEvent) -> None:
        if evt.GetKeyCode() in (wx.WXK_DELETE, wx.WXK_BACK) and not self._busy:
            ids = self.get_selected_job_ids()
            if ids:
                self._on_remove_jobs(ids)
                return
        evt.Skip()

    def _on_context_menu(self, evt: wx.ListEvent) -> None:
        idx = evt.GetIndex()
        if idx < 0 or idx >= len(self._jobs):
            return
        job = self._jobs[idx]
        menu = wx.Menu()

        id_run = wx.NewIdRef()
        id_out = wx.NewIdRef()
        id_reset = wx.NewIdRef()
        id_insp = wx.NewIdRef()
        id_open_in = wx.NewIdRef()
        id_open_out = wx.NewIdRef()
        id_del = wx.NewIdRef()

        menu.Append(id_run, "このジョブのみ実行")
        menu.Append(id_out, "出力フォルダを変更...")
        menu.Append(id_reset, "状態を待機中に戻す")
        menu.Append(id_insp, "再解析")
        menu.AppendSeparator()
        menu.Append(id_open_in, "入力場所を開く")
        menu.Append(id_open_out, "出力フォルダを開く")
        menu.AppendSeparator()
        menu.Append(id_del, "キューから削除")

        if self._busy:
            for item_id in (id_run, id_out, id_reset, id_insp, id_del):
                menu.Enable(item_id, False)
        if not job.output_dir.exists():
            menu.Enable(id_open_out, False)

        menu.Bind(wx.EVT_MENU, lambda _e: self._on_run_selected(job.job_id), id=id_run)
        menu.Bind(wx.EVT_MENU, lambda _e: self._on_change_output_dir(job.job_id), id=id_out)
        menu.Bind(wx.EVT_MENU, lambda _e: self._on_reset_job(job.job_id), id=id_reset)
        menu.Bind(wx.EVT_MENU, lambda _e: self._on_reinspect_selected(job.job_id), id=id_insp)
        menu.Bind(
            wx.EVT_MENU,
            lambda _e: self._on_open_path(str(job.input_path if job.input_path.is_dir() else job.input_path.parent)),
            id=id_open_in,
        )
        menu.Bind(wx.EVT_MENU, lambda _e: self._on_open_path(str(job.output_dir)), id=id_open_out)
        menu.Bind(wx.EVT_MENU, lambda _e: self._on_remove_jobs([job.job_id]), id=id_del)

        self.PopupMenu(menu)
        menu.Destroy()
