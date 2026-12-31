"""Real-time CPU and memory usage graph widgets for the upsampler GUI."""

from __future__ import annotations

import os
from collections import deque
from typing import Callable

import wx

from .sysmon import SystemMonitor
from .theme import Palette


class UsageGraph(wx.Panel):
    """Anti-aliased rolling line+area chart for a 0..100% system metric."""

    def __init__(
        self,
        parent: wx.Window,
        palette: Palette,
        title: str,
        line_color: wx.Colour,
        history_len: int = 90,
    ) -> None:
        super().__init__(parent)
        self._palette = palette
        self._title = title
        self._line_color = line_color
        self._history_len = history_len
        self._values: deque[float] = deque([0.0] * history_len, maxlen=history_len)
        self._current_pct: float = 0.0
        self._subtitle: str = ""
        self._limit_pct: float | None = None
        self._limit_label: str = ""

        self.SetMinSize((self.FromDIP(180), self.FromDIP(122)))
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def push(self, pct: float, subtitle: str = "") -> None:
        val = max(0.0, min(100.0, float(pct)))
        self._current_pct = val
        self._subtitle = subtitle
        self._values.append(val)
        self.Refresh(False)

    def set_threshold(self, pct: float | None, label: str = "") -> None:
        self._limit_pct = pct
        self._limit_label = label
        self.Refresh(False)

    def _on_paint(self, _evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        w, h = self.GetClientSize()
        if w <= 4 or h <= 4:
            return

        dc.SetBackground(wx.Brush(self.GetParent().GetBackgroundColour()))
        dc.Clear()

        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return

        # Outer card
        gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(self._palette.card_border).Width(1.0)))
        gc.SetBrush(gc.CreateBrush(wx.Brush(self._palette.card_bg)))
        gc.DrawRoundedRectangle(0.5, 0.5, w - 1.0, h - 1.0, 6.0)

        pad_x = float(self.FromDIP(8))
        pad_top = float(self.FromDIP(24))
        pad_bot = float(self.FromDIP(20))
        gx = pad_x
        gy = pad_top
        gw = max(10.0, w - 2.0 * pad_x)
        gh = max(16.0, h - pad_top - pad_bot)

        # Header text (Title left, percentage right)
        title_font = self.GetFont()
        title_font.MakeBold()
        gc.SetFont(title_font, wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
        gc.DrawText(self._title, pad_x, self.FromDIP(4))

        val_text = f"{self._current_pct:5.1f}%"
        gc.SetFont(title_font, self._line_color)
        vw, _ = gc.GetTextExtent(val_text)
        gc.DrawText(val_text, w - pad_x - vw, self.FromDIP(4))

        # Plot background
        plot_bg = wx.Colour(24, 27, 33) if self._palette.dark else wx.Colour(255, 255, 255)
        grid_col = wx.Colour(52, 58, 68) if self._palette.dark else wx.Colour(230, 234, 240)
        gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(grid_col).Width(1.0)))
        gc.SetBrush(gc.CreateBrush(wx.Brush(plot_bg)))
        gc.DrawRectangle(gx, gy, gw, gh)

        # Horizontal gridlines at 25%, 50%, 75%
        for frac in (0.25, 0.5, 0.75):
            yy = gy + gh * (1.0 - frac)
            gc.StrokeLine(gx, yy, gx + gw, yy)

        # Optional threshold line (e.g. max_memory_gb limit)
        if self._limit_pct is not None and 0.0 < self._limit_pct <= 100.0:
            ly = gy + gh * (1.0 - self._limit_pct / 100.0)
            dash_pen = wx.GraphicsPenInfo(self._palette.warn).Width(1.2).Style(wx.PENSTYLE_SHORT_DASH)
            gc.SetPen(gc.CreatePen(dash_pen))
            gc.StrokeLine(gx, ly, gx + gw, ly)
            if self._limit_label:
                small_f = self.GetFont()
                small_f.SetPointSize(max(7, small_f.GetPointSize() - 2))
                gc.SetFont(small_f, self._palette.warn)
                lw, lh = gc.GetTextExtent(self._limit_label)
                tx = gx + gw - lw - 3.0
                ty = max(gy + 1.0, ly - lh - 1.0)
                gc.DrawText(self._limit_label, tx, ty)

        # Area fill + anti-aliased line
        n = len(self._values)
        if n >= 2:
            step = gw / float(n - 1)
            pts: list[tuple[float, float]] = []
            for i, v in enumerate(self._values):
                px = gx + i * step
                py = gy + gh * (1.0 - v / 100.0)
                pts.append((px, py))

            fill_col = wx.Colour(
                self._line_color.Red(),
                self._line_color.Green(),
                self._line_color.Blue(),
                52 if self._palette.dark else 42,
            )
            area = gc.CreatePath()
            area.MoveToPoint(gx, gy + gh)
            for px, py in pts:
                area.AddLineToPoint(px, py)
            area.AddLineToPoint(gx + gw, gy + gh)
            area.CloseSubpath()
            gc.SetBrush(gc.CreateBrush(wx.Brush(fill_col)))
            gc.SetPen(wx.NullGraphicsPen)
            gc.FillPath(area)

            line = gc.CreatePath()
            line.MoveToPoint(pts[0][0], pts[0][1])
            for px, py in pts[1:]:
                line.AddLineToPoint(px, py)
            gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(self._line_color).Width(1.8)))
            gc.StrokePath(line)

        # Footer subtitle
        if self._subtitle:
            sub_font = self.GetFont()
            sub_font.SetPointSize(max(7, sub_font.GetPointSize() - 1))
            gc.SetFont(sub_font, self._palette.muted_fg)
            gc.DrawText(self._subtitle, pad_x, gy + gh + self.FromDIP(3))


class SystemMonitorPanel(wx.Panel):
    """Compact live task monitor displaying CPU and Memory usage graphs side-by-side."""

    def __init__(
        self,
        parent: wx.Window,
        palette: Palette,
        get_child_pid: Callable[[], int | None] | None = None,
        interval_ms: int = 1000,
    ) -> None:
        super().__init__(parent)
        self._palette = palette
        self._get_child_pid = get_child_pid
        self._monitor = SystemMonitor()
        self._cpu_threads = os.cpu_count() or 1
        self._mem_total_gb: float = 0.0

        cpu_col = palette.accent
        mem_col = palette.ok

        sizer = wx.BoxSizer(wx.HORIZONTAL)
        self.cpu_graph = UsageGraph(self, palette, "CPU 使用率", cpu_col, history_len=90)
        self.mem_graph = UsageGraph(self, palette, "メモリ使用率", mem_col, history_len=90)
        sizer.Add(self.cpu_graph, 1, wx.EXPAND | wx.RIGHT, self.FromDIP(6))
        sizer.Add(self.mem_graph, 1, wx.EXPAND)
        self.SetSizer(sizer)

        self._timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_tick, self._timer)
        self.Bind(wx.EVT_WINDOW_DESTROY, self._on_destroy)

        # Take an initial sample immediately so RAM displays right away
        self._sample_once()
        self._timer.Start(interval_ms)

    def _sample_once(self) -> None:
        pid = self._get_child_pid() if self._get_child_pid else None
        s = self._monitor.sample(child_pid=pid)
        self._mem_total_gb = s.mem_total_gb

        cpu_sub = f"{self._cpu_threads} スレッド"
        mem_sub = f"{s.mem_used_gb:.1f} / {s.mem_total_gb:.1f} GiB" if s.mem_total_gb > 0 else "-"
        if s.proc_rss_gb is not None and s.proc_rss_gb > 0.001:
            mem_sub += f"  (処理: {s.proc_rss_gb:.2f} GiB)"

        self.cpu_graph.push(s.cpu_percent, cpu_sub)
        self.mem_graph.push(s.mem_percent, mem_sub)

    def _on_tick(self, _evt: wx.TimerEvent) -> None:
        if self.IsShownOnScreen():
            self._sample_once()

    def _on_destroy(self, evt: wx.WindowDestroyEvent) -> None:
        if evt.GetEventObject() is self and self._timer.IsRunning():
            self._timer.Stop()
        evt.Skip()
