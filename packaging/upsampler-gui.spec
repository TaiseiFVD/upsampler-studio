# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for upsampler Studio (Linux AppImage / portable bundle)."""

import os
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent

# Exclude core system / GTK / GL / X11 / Wayland libraries so the AppImage
# uses the host desktop's native GTK3 theme, fonts, and glibc/libstdc++ cleanly.
EXCLUDE_LIB_PREFIXES = (
    "libc.so",
    "libm.so",
    "libdl.so",
    "librt.so",
    "libpthread.so",
    "libresolv.so",
    "libnss_",
    "ld-linux",
    "libgcc_s.so",
    "libstdc++.so",
    "libglib-2.0.so",
    "libgobject-2.0.so",
    "libgio-2.0.so",
    "libgmodule-2.0.so",
    "libgthread-2.0.so",
    "libgtk-3.so",
    "libgdk-3.so",
    "libgdk_pixbuf-2.0.so",
    "libatk-1.0.so",
    "libatk-bridge-2.0.so",
    "libatspi.so",
    "libpango",
    "libcairo",
    "libharfbuzz",
    "libfontconfig.so",
    "libfreetype.so",
    "libfribidi.so",
    "libepoxy.so",
    "libX11",
    "libXext",
    "libXrender",
    "libXi",
    "libXrandr",
    "libXcursor",
    "libXcomposite",
    "libXdamage",
    "libXfixes",
    "libXinerama",
    "libXxf86vm",
    "libXdmcp",
    "libXau",
    "libxcb",
    "libwayland",
    "libxkbcommon",
    "libGL",
    "libEGL",
    "libdrm",
    "libgbm",
    "libdbus-1.so",
    "libsystemd.so",
    "libudev.so",
    "libasound.so",
    "libpulse",
    "libpipewire",
    "libmount.so",
    "libblkid.so",
    "libselinux.so",
    "libuuid.so",
    "libexpat.so",
    "libffi.so",
    "libpcre",
    "libz.so",
    "libbz2.so",
    "liblzma.so",
    "libzstd.so",
    "libpng16.so",
    "libjpeg.so",
    "libtiff.so",
    "libwebp",
)


def _should_keep_binary(name: str) -> bool:
    base = os.path.basename(name)
    for pref in EXCLUDE_LIB_PREFIXES:
        if base.startswith(pref):
            return False
    return True


a = Analysis(
    [str(ROOT / "upsampler-gui")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[],
    hiddenimports=[
        "wx",
        "wx.lib.scrolledpanel",
        "PIL",
        "PIL.Image",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "numpy", "scipy", "PyQt5", "PyQt6", "PySide6"],
    noarchive=False,
    optimize=0,
)

a.binaries = [b for b in a.binaries if _should_keep_binary(b[0])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="upsampler-gui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="upsampler-gui",
)
