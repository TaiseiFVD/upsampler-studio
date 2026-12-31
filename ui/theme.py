"""Adaptive cross-platform color and typography helpers for wxPython."""

from __future__ import annotations

import wx


def is_dark_theme() -> bool:
    """Detect whether the current desktop theme is dark."""
    try:
        app = wx.SystemSettings.GetAppearance()
        if app is not None and app.IsDark():
            return True
    except Exception:
        pass
    bg = wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOW)
    lum = 0.299 * bg.Red() + 0.587 * bg.Green() + 0.114 * bg.Blue()
    return lum < 128


class Palette:
    """Theme-aware semantic colors for status badges, cards, and logs."""

    def __init__(self) -> None:
        self.dark = is_dark_theme()
        if self.dark:
            self.card_bg = wx.Colour(40, 44, 52)
            self.card_border = wx.Colour(70, 76, 88)
            self.muted_fg = wx.Colour(165, 173, 186)
            self.accent = wx.Colour(92, 168, 255)
            self.ok = wx.Colour(88, 206, 138)
            self.warn = wx.Colour(245, 192, 92)
            self.err = wx.Colour(245, 108, 108)
            self.log_bg = wx.Colour(24, 27, 32)
            self.log_fg = wx.Colour(220, 226, 234)
        else:
            self.card_bg = wx.Colour(244, 246, 250)
            self.card_border = wx.Colour(208, 214, 224)
            self.muted_fg = wx.Colour(96, 106, 120)
            self.accent = wx.Colour(25, 103, 210)
            self.ok = wx.Colour(22, 132, 74)
            self.warn = wx.Colour(180, 106, 0)
            self.err = wx.Colour(198, 40, 40)
            self.log_bg = wx.Colour(248, 249, 251)
            self.log_fg = wx.Colour(32, 37, 44)


def make_bold_font(win: wx.Window, delta_pt: int = 0) -> wx.Font:
    f = win.GetFont()
    if delta_pt != 0:
        f.SetPointSize(max(7, f.GetPointSize() + delta_pt))
    f.MakeBold()
    return f


def make_mono_font(win: wx.Window, delta_pt: int = 0) -> wx.Font:
    base = win.GetFont()
    pt = max(8, base.GetPointSize() + delta_pt)
    return wx.Font(
        pt,
        wx.FONTFAMILY_TELETYPE,
        wx.FONTSTYLE_NORMAL,
        wx.FONTWEIGHT_NORMAL,
    )
