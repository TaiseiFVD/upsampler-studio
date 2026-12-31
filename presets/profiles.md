# upsampler 一括プロファイル選定カタログ（AI 運用用）

`upsampler --analyze-save`（または GUI の「要約JSON一括出力」）で生成した `library_index.upsampler.json` の数値から、アルバムごとに最適なプリセット TOML を自動選定するためのルール集です。

## 1. プリセット一覧（`presets/`）

| 優先順 | TOML ファイル | 主要設定 | 選定基準（`library_index.upsampler.json` の `album_summary`） |
| :---: | :--- | :--- | :--- |
| 1 | `05_noisy_hf_strict.toml` | `adaptive balanced`, `strict`, `mb=true`, `stat=2049` | `edge_20k_nyquist_rel_mid_db.mean > -35.0`（20 kHz 帯域端ノイズ・高域成分が多い） |
| 2 | `04_dense_modern_conservative.toml` | `adaptive conservative`, `nyquist_20k`, `mb=false` | `crest_factor_db.mean < 10.0` または `alpha_zero_ratio.mean < 0.65` または `alpha_micro_ratio.mean > 0.10` |
| 3 | `03_percussive_mb_sensitive.toml` | `adaptive sensitive`, `nyquist_20k`, `mb=true`, `rel=10` | `strong_events_per_min.mean >= 5.0`（打撃・撥弦が豊富でアタック分離重視） |
| 4 | `02_acoustic_mb_balanced.toml` | `adaptive balanced`, `nyquist_20k`, `mb=true`, `stat=4097` | `dynamic_range_p95_p10_db.mean >= 14.0` かつ `low_high_async_ratio.mean >= 0.60`（生録・クラシック・ジャズ主力） |
| 5 | `01_stationary_linear.toml` | `linear_sharp` (`tap=16384`) | 上記いずれにも該当しない定常主体音源（または `low_high_async_ratio.mean < 0.55` かつ `alpha_zero_ratio.mean >= 0.99`） |

* **DSD アルバム**（`analyzed_pcm_tracks == 0 && skipped_dsd_tracks > 0`）: どの TOML でも DSD デシメーションへ自動バイパスされるため `01_stationary_linear.toml` を割り当ててよい。
* **基本単位:** ギャップレス連続性とアルバム音量統一を保つため、**アルバム単位**で 1 つの TOML を割り当てる。

---

## 2. AI エージェント（Antigravity / ローカル AI 等）向け一括実行プロンプト例

以下をベースに、`<入力ベースフォルダ>`・`<出力先ベースフォルダ>`・`upsampler` 実行パスを環境に合わせて書き換えて指示します。

```text
presets/profiles.md を参照し、`<入力ベースフォルダ>` 配下にあるすべての
`library_index.upsampler.json` を対象に、全アルバムを一括アップサンプリングしてください。
（AI が個別に JSON を読むのではなく、スクリプトで一括処理してください。）

要件:
1. Python スクリプトで全 `library_index.upsampler.json` を走査し、`presets/profiles.md` の優先順ルールに従って各アルバムに 1 つの TOML を割り当てる。
2. 割り当て結果の一覧は TSV（例: `<出力先ベースフォルダ>/batch_plan.tsv`）に保存し、チャットには「TOML別の件数サマリー」のみ簡潔に出力する。
3. 出力先ルートは `<出力先ベースフォルダ>` とし、`<入力ベースフォルダ>` からの相対パスをミラーリングする。
4. 10 アルバムごとに進捗を表示しながら、全アルバムを順次変換する：
   upsampler "<album_dir>" "<out_dir>" -c "./presets/<selected.toml>"
   （※ Linux AppImage の場合は `upsampler-Studio-x86_64.AppImage --cli ...`、Windows の場合は `upsampler.exe ...` を使用）
5. 途中再開できるよう、成功したアルバムは `<出力先ベースフォルダ>/done.txt` に追記し、既に記録があるものはスキップする。失敗したものは `failed.txt` に記録して次へ進む。
6. 全アルバム完了後、成功件数・失敗件数（失敗があればそのパス一覧）のみ簡潔に報告する。
```
