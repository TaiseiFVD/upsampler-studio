"""Album and track detail preview panel (cover art, tags, taps, mode, memory & V2 warnings)."""

from __future__ import annotations

import wx

from .models import (
    AlbumInspection,
    JobItem,
    JobStatus,
    format_bytes,
    format_duration,
    format_mode,
    format_rate,
    format_taps,
)
from .theme import Palette, make_bold_font
from .widgets import CoverArtPanel


class InspectorPanel(wx.Panel):
    """Displays cover art, album metadata, and per-track upsampling plan preview."""

    def __init__(self, parent: wx.Window, palette: Palette) -> None:
        super().__init__(parent)
        self._palette = palette
        self._build_ui()
        self.clear()

    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)
        pad = self.FromDIP(6)

        header = wx.StaticText(self, label="トラック詳細プレビュー & アップサンプリング計画")
        header.SetFont(make_bold_font(self))
        root.Add(header, 0, wx.LEFT | wx.RIGHT | wx.TOP, pad)

        body = wx.BoxSizer(wx.HORIZONTAL)

        # Left column: Cover art + Album summary
        left = wx.BoxSizer(wx.VERTICAL)
        self.cover_panel = CoverArtPanel(self, self._palette, size_px=152)
        left.Add(self.cover_panel, 0, wx.BOTTOM, 6)

        self.album_title_lbl = wx.StaticText(self, label="", style=wx.ST_ELLIPSIZE_END)
        self.album_title_lbl.SetFont(make_bold_font(self))
        self.album_title_lbl.SetMaxSize((self.FromDIP(165), -1))

        self.album_artist_lbl = wx.StaticText(self, label="", style=wx.ST_ELLIPSIZE_END)
        self.album_artist_lbl.SetForegroundColour(self._palette.muted_fg)
        self.album_artist_lbl.SetMaxSize((self.FromDIP(165), -1))

        self.album_stats_lbl = wx.StaticText(self, label="")
        self.album_stats_lbl.SetMaxSize((self.FromDIP(165), -1))

        self.album_mem_lbl = wx.StaticText(self, label="")
        self.album_mem_lbl.SetFont(make_bold_font(self))
        self.album_mem_lbl.SetMaxSize((self.FromDIP(165), -1))

        self.artwork_note_lbl = wx.StaticText(self, label="")
        self.artwork_note_lbl.SetForegroundColour(self._palette.muted_fg)
        self.artwork_note_lbl.SetMaxSize((self.FromDIP(165), -1))

        left.Add(self.album_title_lbl, 0, wx.EXPAND | wx.BOTTOM, 2)
        left.Add(self.album_artist_lbl, 0, wx.EXPAND | wx.BOTTOM, 6)
        left.Add(self.album_stats_lbl, 0, wx.EXPAND | wx.BOTTOM, 4)
        left.Add(self.album_mem_lbl, 0, wx.EXPAND | wx.BOTTOM, 4)
        left.Add(self.artwork_note_lbl, 0, wx.EXPAND)

        # Right column: Track table + error / compatibility notice
        right = wx.BoxSizer(wx.VERTICAL)
        self.track_list = wx.ListCtrl(
            self,
            style=wx.LC_REPORT | wx.LC_SINGLE_SEL | wx.BORDER_SUNKEN,
        )
        cols = [
            ("#", 46, wx.LIST_FORMAT_RIGHT),
            ("タイトル / ファイル名", 210, wx.LIST_FORMAT_LEFT),
            ("入力", 104, wx.LIST_FORMAT_LEFT),
            ("出力", 82, wx.LIST_FORMAT_LEFT),
            ("長さ", 62, wx.LIST_FORMAT_RIGHT),
            ("出力タップ数", 122, wx.LIST_FORMAT_RIGHT),
            ("処理方式", 128, wx.LIST_FORMAT_LEFT),
            ("推定メモリ", 84, wx.LIST_FORMAT_RIGHT),
        ]
        for i, (title, width, fmt) in enumerate(cols):
            self.track_list.InsertColumn(i, title, format=fmt, width=self.FromDIP(width))

        self.plan_error_lbl = wx.StaticText(self, label="")
        self.plan_error_lbl.SetForegroundColour(self._palette.err)
        self.plan_error_lbl.Hide()

        right.Add(self.track_list, 1, wx.EXPAND)
        right.Add(self.plan_error_lbl, 0, wx.EXPAND | wx.TOP, 4)

        body.Add(left, 0, wx.EXPAND | wx.RIGHT, 10)
        body.Add(right, 1, wx.EXPAND)
        root.Add(body, 1, wx.EXPAND | wx.ALL, pad)

        self.SetSizer(root)

    def clear(self, message: str = "キューのジョブを選択すると詳細を表示します") -> None:
        self.cover_panel.clear("NO SELECTION")
        self.album_title_lbl.SetLabel("未選択")
        self.album_artist_lbl.SetLabel(message)
        self.album_stats_lbl.SetLabel("")
        self.album_mem_lbl.SetLabel("")
        self.artwork_note_lbl.SetLabel("")
        self.track_list.DeleteAllItems()
        self.plan_error_lbl.SetLabel("")
        self.plan_error_lbl.Hide()
        self.Layout()

    def show_job(self, job: JobItem | None) -> None:
        if job is None:
            self.clear()
            return
        if job.status == JobStatus.INSPECTING and job.inspection is None:
            self.cover_panel.clear("LOADING...")
            self.album_title_lbl.SetLabel(job.input_path.name)
            self.album_artist_lbl.SetLabel("トラック情報を解析中...")
            self.album_stats_lbl.SetLabel("")
            self.album_mem_lbl.SetLabel("")
            self.artwork_note_lbl.SetLabel("")
            self.track_list.DeleteAllItems()
            self.plan_error_lbl.Hide()
            self.Layout()
            return

        if job.inspection is None:
            self.cover_panel.clear("NO DATA")
            self.album_title_lbl.SetLabel(job.input_path.name)
            self.album_artist_lbl.SetLabel(job.error_message or "解析データがありません")
            self.album_stats_lbl.SetLabel("")
            self.album_mem_lbl.SetLabel("")
            self.artwork_note_lbl.SetLabel("")
            self.track_list.DeleteAllItems()
            if job.error_message:
                self.plan_error_lbl.SetForegroundColour(self._palette.err)
                self.plan_error_lbl.SetLabel(f"エラー: {job.error_message}")
                self.plan_error_lbl.Show()
            else:
                self.plan_error_lbl.Hide()
            self.Layout()
            return

        self._show_inspection(job.inspection)

    def _show_inspection(self, ins: AlbumInspection) -> None:
        self.cover_panel.set_artwork(ins.artwork)
        self.album_title_lbl.SetLabel(ins.album or Path_name(ins.input_path))
        self.album_title_lbl.SetToolTip(ins.album or ins.input_path)

        sub_parts = [p for p in (ins.artist, ins.date, ins.genre) if p]
        sub_text = " / ".join(sub_parts) if sub_parts else ("アルバムフォルダ" if ins.is_directory else "単一ファイル")
        self.album_artist_lbl.SetLabel(sub_text)
        self.album_artist_lbl.SetToolTip(sub_text)

        hr_note = f"  •  HR {ins.headroom_db:+.1f} dB" if ins.headroom_db < 0.0 else ""
        self.album_stats_lbl.SetLabel(
            f"{ins.track_count} 曲  •  合計 {format_duration(ins.total_duration_sec)}{hr_note}"
        )

        max_mem_str = format_bytes(ins.max_estimated_bytes)
        dsp_str = f" (DSP {ins.estimated_dsp_ram_mb:.0f} MiB)" if ins.estimated_dsp_ram_mb > 0 else ""
        ref_ram = ins.available_ram_bytes if ins.available_ram_bytes > 0 else ins.total_ram_bytes
        if ins.ram_warning:
            self.album_mem_lbl.SetLabel(f"⚠ 推定RAM: {max_mem_str}")
            self.album_mem_lbl.SetForegroundColour(self._palette.warn)
        else:
            self.album_mem_lbl.SetLabel(f"最大推定RAM: {max_mem_str}")
            self.album_mem_lbl.SetForegroundColour(self._palette.accent)
        self.album_mem_lbl.SetToolTip(
            f"推定ピークRAM: {max_mem_str}{dsp_str} / Pass1: {ins.pass1_mode}"
        )

        if ins.external_artworks:
            art_txt = f"外部画像: {', '.join(ins.external_artworks[:2])}"
            if len(ins.external_artworks) > 2:
                art_txt += f" 他{len(ins.external_artworks) - 2}件"
            self.artwork_note_lbl.SetLabel(art_txt)
        elif ins.artwork.source == "embedded":
            self.artwork_note_lbl.SetLabel("埋込カバーアートあり")
        elif any(t.is_w64 for t in ins.tracks):
            self.artwork_note_lbl.SetLabel("W64入力: タグ継承対象外")
        else:
            self.artwork_note_lbl.SetLabel("")

        self.track_list.Freeze()
        try:
            self.track_list.DeleteAllItems()
            first_error = ""
            ram_warn_track = None
            for t in ins.tracks:
                if t.disc > 0 and t.track > 0:
                    num_str = f"{t.disc}-{t.track:02d}"
                elif t.track > 0:
                    num_str = f"{t.track:02d}"
                else:
                    num_str = f"{t.index + 1:02d}"

                title_disp = t.title if t.title else t.filename
                if t.title and t.title != t.filename:
                    title_disp = f"{t.title}  ({t.filename})"
                if t.is_w64:
                    title_disp += " [W64:タグ非継承]"

                in_str = f"{format_rate(t.in_rate, t.is_dsd)} / {t.channels}ch"
                out_str = format_rate(t.out_rate, False) if t.mode != "error" else "-"
                dur_str = format_duration(t.duration_sec)
                taps_str = format_taps(t.estimated_tap_length_out or t.taps, t.mode)
                if t.adaptive_stat_poly_taps > 0 and t.adaptive_trans_poly_taps > 0:
                    taps_str = f"{taps_str} [in:{t.adaptive_stat_poly_taps}/{t.adaptive_trans_poly_taps}]"
                mode_str = format_mode(t.mode)
                if t.is_downsample and t.downsample_ratio > 1:
                    mode_str = f"{mode_str} (1/{t.downsample_ratio}x)"
                if t.adaptive_bypassed:
                    mode_str = f"{mode_str} (Adaptiveバイパス)"
                elif t.adaptive_stat_poly_taps > 0:
                    mode_str = f"Adaptive ({t.adaptive_trans_rolloff})"
                if t.mode in ("chunked", "downsample", "dsd") and t.chunk_count > 0:
                    mode_str = f"{mode_str} ({t.chunk_count} chunks)"
                mem_str = format_bytes(t.estimated_bytes)

                row = self.track_list.InsertItem(self.track_list.GetItemCount(), num_str)
                self.track_list.SetItem(row, 1, title_disp)
                self.track_list.SetItem(row, 2, in_str)
                self.track_list.SetItem(row, 3, out_str)
                self.track_list.SetItem(row, 4, dur_str)
                self.track_list.SetItem(row, 5, taps_str)
                self.track_list.SetItem(row, 6, mode_str)
                self.track_list.SetItem(row, 7, mem_str)

                if t.mode == "error":
                    self.track_list.SetItemTextColour(row, self._palette.err)
                    if not first_error:
                        first_error = f"{t.filename}: {t.error}"
                elif t.ram_warning:
                    self.track_list.SetItemTextColour(row, self._palette.warn)
                    if ram_warn_track is None:
                        ram_warn_track = t
                elif t.mode == "chunked":
                    self.track_list.SetItemTextColour(row, self._palette.accent)
                elif t.mode == "skip":
                    self.track_list.SetItemTextColour(row, self._palette.muted_fg)

            if first_error:
                self.plan_error_lbl.SetForegroundColour(self._palette.err)
                self.plan_error_lbl.SetLabel(f"⚠ 計画エラー: {first_error}")
                self.plan_error_lbl.Show()
            elif ram_warn_track is not None or ins.ram_warning:
                req_s = format_bytes(ins.max_estimated_bytes)
                avail_s = format_bytes(ref_ram) if ref_ram > 0 else "不明"
                self.plan_error_lbl.SetForegroundColour(self._palette.warn)
                self.plan_error_lbl.SetLabel(
                    f"⚠ 物理RAM事前警告 (推定 {req_s} / 利用可能 {avail_s}) — "
                    f"実行はブロックされませんが、4倍出力または dd107 精度への切替を推奨します"
                )
                self.plan_error_lbl.Show()
            elif ins.warnings:
                self.plan_error_lbl.SetForegroundColour(self._palette.warn)
                self.plan_error_lbl.SetLabel(f"ℹ {ins.warnings[0]}")
                self.plan_error_lbl.Show()
            else:
                self.plan_error_lbl.SetLabel("")
                self.plan_error_lbl.Hide()
        finally:
            self.track_list.Thaw()

        self.Layout()


def Path_name(path_str: str) -> str:
    from pathlib import Path

    return Path(path_str).name if path_str else ""
