#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT/dist"
APPDIR="$ROOT/build/AppDir"
VENV="$ROOT/.build-venv"
RUNTIME="$ROOT/packaging/cache/runtime-x86_64"
OUT_APPIMAGE="$DIST_DIR/upsampler-Studio-x86_64.AppImage"

ARCH_FLAGS="${UPSAMPLER_ARCH_FLAGS:--march=x86-64-v3}"
echo "==> [1/5] Building C++ upsampler ($ARCH_FLAGS)..."
cmake -B "$ROOT/build" -DUPSAMPLER_ARCH_FLAGS="$ARCH_FLAGS" -DBUILD_TESTING=OFF
cmake --build "$ROOT/build" -j

echo "==> [2/5] Checking PyInstaller & AppImage Type-2 runtime..."
if [ ! -x "$VENV/bin/pyinstaller" ]; then
    echo "ERROR: PyInstaller not found in $VENV/bin/pyinstaller" >&2
    exit 1
fi
if [ ! -f "$RUNTIME" ]; then
    echo "ERROR: AppImage runtime not found at $RUNTIME" >&2
    exit 1
fi

echo "==> [3/5] Freezing wxPython GUI with PyInstaller..."
rm -rf "$ROOT/build/pyinstaller-work" "$ROOT/build/pyinstaller-dist"
"$VENV/bin/pyinstaller" \
    --noconfirm \
    --clean \
    --workpath "$ROOT/build/pyinstaller-work" \
    --distpath "$ROOT/build/pyinstaller-dist" \
    "$ROOT/packaging/upsampler-gui.spec"

echo "==> [4/5] Assembling AppDir..."
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/upsampler" \
         "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"

cp "$ROOT/build/upsampler" "$APPDIR/usr/bin/upsampler"
cp "$ROOT/build/upsampler_tests" "$APPDIR/usr/bin/upsampler_tests"
cp -a "$ROOT/build/pyinstaller-dist/upsampler-gui" "$APPDIR/usr/bin/upsampler-gui"
cp "$ROOT/config.toml" "$APPDIR/usr/share/upsampler/config.toml"

# Bundle non-core audio shared libraries required by upsampler
AUDIO_LIBS=(
    libsndfile.so.1
    libFLAC.so.12
    libtag.so.1
    libvorbis.so.0
    libvorbisenc.so.2
    libopus.so.0
    libogg.so.0
    libmpg123.so.0
    libmp3lame.so.0
)
for lib in "${AUDIO_LIBS[@]}"; do
    src="$(ldd "$ROOT/build/upsampler" | awk -v l="$lib" '$1 == l {print $3}')"
    if [ -n "$src" ] && [ -f "$src" ]; then
        cp -L "$src" "$APPDIR/usr/lib/$lib"
    fi
done

cp "$ROOT/packaging/AppRun" "$APPDIR/AppRun"
chmod +x "$APPDIR/AppRun" "$APPDIR/usr/bin/upsampler" "$APPDIR/usr/bin/upsampler_tests"

cp "$ROOT/packaging/upsampler.desktop" "$APPDIR/upsampler.desktop"
cp "$ROOT/packaging/upsampler.desktop" "$APPDIR/usr/share/applications/upsampler.desktop"
cp "$ROOT/packaging/upsampler.png" "$APPDIR/upsampler.png"
cp "$ROOT/packaging/upsampler.png" "$APPDIR/.DirIcon"
cp "$ROOT/packaging/upsampler.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/upsampler.png"

echo "==> [5/5] Creating Type-2 AppImage (squashfs + zstd)..."
mkdir -p "$DIST_DIR"
SQUASH="$ROOT/build/upsampler.squashfs"
rm -f "$SQUASH" "$OUT_APPIMAGE"
mksquashfs "$APPDIR" "$SQUASH" -root-owned -noappend -comp zstd -Xcompression-level 15 -no-progress
cat "$RUNTIME" "$SQUASH" > "$OUT_APPIMAGE"
chmod +x "$OUT_APPIMAGE"
rm -f "$SQUASH"

ls -lh "$OUT_APPIMAGE"
echo "Done: $OUT_APPIMAGE"
