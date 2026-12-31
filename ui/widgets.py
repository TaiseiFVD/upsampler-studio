"""Reusable wxPython widgets: drag-and-drop target, cover art canvas, and helpers."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Callable

import wx

from .models import ArtworkInfo
from .theme import Palette


class PathDropTarget(wx.FileDropTarget):
    """Accepts files and directories dropped onto the window."""

    def __init__(self, on_paths: Callable[[list[str]], None]) -> None:
        super().__init__()
        self._on_paths = on_paths

    def OnDropFiles(self, x: int, y: int, filenames: list[str]) -> bool:  # noqa: N802
        if filenames:
            wx.CallAfter(self._on_paths, list(filenames))
        return True


def _load_pil_bitmap(data: bytes | Path, max_size: int) -> wx.Bitmap | None:
    """Decode and cleanly downsample cover art using Pillow (with wx.Image fallback)."""
    try:
        from PIL import Image

        if isinstance(data, Path):
            img = Image.open(data)
        else:
            img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        w, h = img.size
        wx_img = wx.Image(w, h, img.tobytes())
        return wx.Bitmap(wx_img)
    except Exception:
        pass

    try:
        if isinstance(data, Path):
            wx_img = wx.Image(str(data), wx.BITMAP_TYPE_ANY)
        else:
            wx_img = wx.Image(io.BytesIO(data), wx.BITMAP_TYPE_ANY)
        if not wx_img.IsOk():
            return None
        w, h = wx_img.GetWidth(), wx_img.GetHeight()
        if w <= 0 or h <= 0:
            return None
        scale = min(max_size / w, max_size / h, 1.0)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        if nw != w or nh != h:
            wx_img = wx_img.Scale(nw, nh, wx.IMAGE_QUALITY_HIGH)
        return wx.Bitmap(wx_img)
    except Exception:
        return None


class CoverArtPanel(wx.Panel):
    """Square framed artwork preview with crisp scaling and clean placeholder."""

    def __init__(self, parent: wx.Window, palette: Palette, size_px: int = 156) -> None:
        super().__init__(parent)
        self._palette = palette
        self._size = self.FromDIP(size_px)
        self._bitmap: wx.Bitmap | None = None
        self._label: str = "NO ARTWORK"
        self.SetMinSize((self._size, self._size))
        self.SetMaxSize((self._size, self._size))
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def clear(self, label: str = "NO ARTWORK") -> None:
        self._bitmap = None
        self._label = label
        self.Refresh()

    def set_artwork(self, info: ArtworkInfo | None) -> None:
        if info is None or info.source == "none":
            self.clear("NO ARTWORK")
            return
        inner = max(32, self._size - 8)
        bmp: wx.Bitmap | None = None
        if info.source == "file" and info.path:
            p = Path(info.path)
            if p.is_file():
                bmp = _load_pil_bitmap(p, inner)
        elif info.source == "embedded" and info.data_base64:
            try:
                raw = base64.b64decode(info.data_base64)
                bmp = _load_pil_bitmap(raw, inner)
            except Exception:
                bmp = None
        self._bitmap = bmp
        self._label = "" if bmp else "ARTWORK ERROR"
        self.Refresh()

    def _on_paint(self, _evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        w, h = self.GetClientSize()
        dc.SetBackground(wx.Brush(self.GetParent().GetBackgroundColour()))
        dc.Clear()

        dc.SetPen(wx.Pen(self._palette.card_border, 1))
        dc.SetBrush(wx.Brush(self._palette.card_bg))
        dc.DrawRoundedRectangle(0, 0, w, h, 6)

        if self._bitmap and self._bitmap.IsOk():
            bw, bh = self._bitmap.GetWidth(), self._bitmap.GetHeight()
            x = (w - bw) // 2
            y = (h - bh) // 2
            dc.DrawBitmap(self._bitmap, x, y, True)
        else:
            dc.SetTextForeground(self._palette.muted_fg)
            font = self.GetFont()
            font.SetPointSize(max(8, font.GetPointSize() - 1))
            dc.SetFont(font)
            tw, th = dc.GetTextExtent(self._label)
            dc.DrawText(self._label, (w - tw) // 2, (h - th) // 2)
