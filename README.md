# upsampler / upsampler Studio — 仕様概要

オフライン・バッチ処理型の高精度ハイレゾオーディオアップサンプラーです。
多倍長浮動小数点（最大 256-bit 超）のリニアフェーズ FIR と、過渡適応型デュアル FIR により、アルバム単位でギャップレスかつピーク統一されたアップサンプリングを行います。
なお、通常の用途では既定の `dd107` / `16384` タップで十分すぎる余裕があり、`fp128` 以上や超長タップはロマン枠です。

## 構成

| コンポーネント | 内容 |
| --- | --- |
| `upsampler` | C++20 製 CLI 変換エンジン |
| `upsampler Studio` | wxPython 4.2 製デスクトップ GUI（Linux / Windows） |
| `upsampler_tests` | 自動検証テストスイート |

## 主な特長

- **多倍長演算**: `double` / `dd107`（既定）/ `fp128` / `fp256` を選択可能。フィルタ設計から最終量子化まで選択精度で一貫演算
- **独自 FFT**: マルチスレッド混合基数 Stockham FFT を全精度で使用（FFTW 等の外部 FFT ライブラリ不要）
- **入力レート換算タップ長**: 倍率によらずフィルタの物理時間長と遷移帯幅が不変。`tap_length = 0` で曲全体長フィルタにも対応
- **過渡適応フィルタ (`adaptive`)**: 打撃音などのアタック部だけ短タップフィルタへ連続ブレンドし、プリリンギングを抑制
- **常時ストリーミング処理**: 曲の長さによらず作業メモリが一定。超長タップ時は分割畳み込みへ自動切替
- **アルバムモード**: ギャップレス連結、2 パスのアルバムピーク統一、タグ・カバーアート引継ぎ
- **SSD 保護書出し**: `.part` へ逐次書出し後に原子的リネーム（中間一時ファイルなし）
- **ビット完全一致の並列化**: Pass 2 の量子化を並列化し、エンコード・書出しを非同期スレッドで処理

## 入出力フォーマット

### 入力

| 形式 | 拡張子 | 備考 |
| --- | --- | --- |
| FLAC | `.flac` | 8 / 16 / 24 / 32-bit int |
| WavPack | `.wv` | PCM int / float、WavPack DSD |
| WAV / RF64 / Wave64 | `.wav` `.rf64` `.w64` | int / float |
| MP3 | `.mp3` | CBR / VBR、ID3v2 タグ・カバーアート継承 |
| DSD | `.dsf` `.dff` | DSD64〜DSD512（非圧縮のみ） |

### 出力（既定: FLAC 24-bit int、4 倍）

| `output.format` | サンプル形式 | ビット深度 | 備考 |
| --- | --- | --- | --- |
| `flac` *(既定)* | int | 24 / 32 | 圧縮レベル `0`〜`8`（既定 `5`） |
| `wv` | int / float | int 24・32 / float 32 | 0 dBFS 超を保持でき、クリップに強い |
| `wav` | int / float | int 24・32 / float 32・64 | 3.8 GiB 超は自動で RF64 |

## サンプリングレート変換

整数倍変換のみ対応しています。

| 系列 | 2 倍 | 4 倍（既定） | 8 倍 | 16 倍 |
| --- | --- | --- | --- | --- |
| 44.1 kHz 系 | 88.2 kHz | **176.4 kHz** | 352.8 kHz | 705.6 kHz |
| 48 kHz 系 | 96 kHz | **192 kHz** | 384 kHz | 768 kHz |

- 入力がターゲット以上のレートの場合、既定ではフィルタをバイパスします
- `allow_downsample = true` で整数比ダウンサンプリング（例: 384 → 192 kHz）を許可します
- DSD は多段デシメーションで PCM へ変換します（既定 `+6.0 dB` 補正）

## DSP 概要

| 項目 | 内容 |
| --- | --- |
| フィルタプロファイル | `linear_sharp`（既定）/ `apodizing` / `adaptive` |
| 窓関数 | 短タップは DPSS（Slepian）、長タップは Kaiser を自動選択 |
| 既定タップ長 | 入力レート換算 `16384` |
| 阻止域減衰 | 既定 `150 dB`（`60`〜`300 dB`） |
| 量子化 | 内部精度から出力型へ直接 RNE 丸め（ノイズシェーピングなし）、整数出力では TPDF ディザも選択可 |
| ヘッドルーム | `headroom_db`（≦ 0 dB）で一律減衰 |

## 使い方（CLI）

```bash
upsampler <input> [output] [OPTIONS]
```

```bash
# アルバムフォルダを既定設定（FLAC 24-bit / 4 倍）で変換
upsampler "/music/Album" "/out/Album"

# 設定ファイルを指定し、WavPack 32-bit float で出力
upsampler "/music/Album" "/out/Album" -c config.toml --format wv --sample-format float --bit-depth 32

# 過渡適応フィルタを使用
upsampler "/music/Album" "/out/Album" --profile adaptive --adaptive-mode balanced

# 変換せず、処理計画を JSON で確認
upsampler "/music/Album" --inspect-json
```

### 主なオプション

| オプション | 説明 |
| --- | --- |
| `-c, --config <file>` | TOML 設定ファイルを読み込む |
| `--format <flac\|wv\|wav>` | 出力コンテナ |
| `--bit-depth <24\|32\|64>` / `--sample-format <int\|float>` | ビット深度 / サンプル形式 |
| `--flac-compression-level <0-8>` | FLAC 圧縮レベル |
| `--precision <double\|dd107\|fp128\|fp256>` | 内部演算精度 |
| `--profile <linear_sharp\|apodizing\|adaptive>` | フィルタプロファイル |
| `--tap-length <N>` | 入力レート換算タップ長（`0` = 曲全体長） |
| `--allow-downsample` | 整数比ダウンサンプリングを許可 |
| `--no-gapless` / `--no-normalize` | ギャップレス無効 / ピーク統一無効 |
| `--inspect-json` | トラック・処理計画・警告を JSON 出力 |
| `--analyze-json` / `--analyze-save` | AI 向けプロファイル要約 JSON を出力 / 保存 |
| `--progress-json` | 進捗を NDJSON で `stderr` に出力 |

CLI オプションは設定ファイルの値を上書きします。

## 設定ファイル（抜粋）

```toml
[system]
threads = 0                     # 0 = 全論理コア

[output]
format = "flac"
bit_depth = 24
sample_format = "int"
flac_compression_level = 5
target_rate_44k = 176400
target_rate_48k = 192000
allow_downsample = false
dither = "none"                 # "none" | "tpdf"

[dsp]
precision = "dd107"
filter_profile = "linear_sharp"
tap_length = 16384
stopband_db = 150.0

[album]
gapless = true
normalize_peaks = true
target_peak_dbfs = -0.1
headroom_db = 0.0
```

全項目は同梱の [config.toml](./config.toml) を参照してください。

## AI 向けプロファイル要約 JSON と自動選定ワークフロー

`--analyze-json` / `--analyze-save`（および GUI の「要約JSON一括出力」）は音声変換を行わず、過渡検出・音響動態・帯域特性を解析した軽量な要約 JSON（`<アルバム名>.upsampler.json` / `library_index.upsampler.json`）を出力します。

同梱のプリセット群（`presets/*.toml`）と選定ルール [presets/profiles.md](./presets/profiles.md) を組み合わせることで、Antigravity やローカル AI エージェントに「ライブラリ全体からアルバムごとに最適なプロファイルを自動選定して一括変換する」運用を低トークンで行えます。

1. **事前解析**: GUI の「要約JSON一括出力」（または CLI の `--analyze-save --skip-existing`）で各アルバムフォルダに要約 JSON を生成する。
2. **AI へ一括指示**: Antigravity やローカル AI に [presets/profiles.md](./presets/profiles.md) を参照させ、各アルバムの `library_index.upsampler.json` に基づいて 5 種類の `presets/*.toml` から自動選定・一括変換させる（プロンプト例は [presets/profiles.md](./presets/profiles.md) 内に記載）。

```bash
# CLI で曲フォルダに <アルバム名>.upsampler.json を保存（既存はスキップ）
upsampler "/music/Album" --analyze-save --skip-existing
```

## デスクトップ GUI（upsampler Studio）

- 複数アルバムのバッチ変換キュー（フォルダの再帰探索、出力先への階層ミラーリング）
- トラック詳細プレビュー（カバーアート、タグ、推定メモリ、互換性の注意）
- 組み込み / ユーザープリセット、TOML 読込・書出
- ライブ進捗、CPU / メモリモニター、キャンセル
- 要約 JSON の一括出力（複数アルバムを並列解析。変換とは同時実行しません）

## 動作環境

| 項目 | 要件 |
| --- | --- |
| OS | Linux x86_64 / Windows 10・11 64-bit |
| CPU | `x86-64-v3` 対応（Intel 第 8 世代以降 / AMD Ryzen 以降、AVX2・FMA 必須） |
| メモリ | 標準設定で数百 MiB 程度。超長タップや `fp256` では数 GiB 以上 |

## 配布物

| ファイル | 内容 |
| --- | --- |
| `upsampler-Studio-x86_64.AppImage` | Linux 版（GUI / CLI / テスト同梱） |
| `upsampler-Studio-win64.zip` | Windows 版ポータブル（`upsampler-gui.exe` / `upsampler.exe` / `upsampler_tests.exe`、必要 DLL 同梱） |

AppImage は `--cli ...` で CLI、`--tests` でテストスイートとして起動できます。

## ソースからのビルド（Linux）

依存ライブラリ: `libFLAC >= 1.4.0`、`libsndfile`、`TagLib`、`pkg-config`、C++20 コンパイラ、CMake 3.20 以上
（CLI11 / toml++ / WavPack はビルド時に自動取得）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# GUI（Python 3.12+ / wxPython 4.2 / Pillow）
python3 -m ui

# AppImage 作成
./packaging/build_appimage.sh
```

ローカルビルドの既定は `-march=native` です。配布用ビルドは `-DUPSAMPLER_ARCH_FLAGS="-march=x86-64-v3"` を指定します。

## 既知の制約

- 32-bit 整数 FLAC、および 655.35 kHz 超（16 倍）の FLAC は `libFLAC 1.4` 以降が必要です。古い再生環境では WavPack か 24-bit / 384 kHz 以下の FLAC を推奨します
- DST 圧縮 DFF には未対応です
- DSD トラック同士のギャップレス連結には未対応です
- `.w64` 入力、および 3.8 GiB 超の RF64 出力ではタグ・カバーアートを引き継ぎません

## サードパーティライブラリ

| ライブラリ | ライセンス | 用途 |
| --- | --- | --- |
| libFLAC | BSD-3-Clause | FLAC 入出力 |
| WavPack | BSD-3-Clause | WavPack 入出力（静的リンク） |
| libsndfile | LGPL-2.1+ | WAV / RF64 / W64 / MP3 入力（動的リンク） |
| TagLib | LGPL-2.1 / MPL-1.1 | タグ・カバーアート（動的リンク） |
| mpg123 / LAME | LGPL-2.1 | MP3 デコード（libsndfile 経由、動的リンク） |
| CLI11 | BSD-3-Clause | CLI 引数解析 |
| toml++ | MIT | TOML 解析 |
| wxPython | wxWindows Library Licence | GUI |
| Pillow | MIT-CMU | GUI 画像処理 |

各ライブラリのライセンス条件は、それぞれの配布元を確認してください。

## ライセンス

本ソフトウェア本体は [MIT License](./LICENSE) の下で公開されています。
同梱・動的リンクしているサードパーティライブラリについては、上記の「サードパーティライブラリ」記載の各ライセンスが適用されます。
