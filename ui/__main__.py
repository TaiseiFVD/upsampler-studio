"""Entry point for `python3 -m ui`."""

from __future__ import annotations

import sys

import wx

from .main_frame import MainFrame


def main() -> int:
    app = wx.App(False)
    wx.InitAllImageHandlers()
    frame = MainFrame()
    frame.Show()
    app.MainLoop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
