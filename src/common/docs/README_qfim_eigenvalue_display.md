# QFIM固有値スペクトルの表示閾値

固有値番号を横軸とするQFIMスペクトル図には、有限値かつ `lambda >= 1e-15` の固有値だけを描画する。境界値 `1e-15` は含む。小さな固有値・ゼロ・負値を表示下限へ持ち上げる処理は行わない。除外後も元の固有値番号を維持する。

この表示規則は、Reset DPQCの通常の可視化処理に組み込まれている。個別層の図と層を重ねた固有値スペクトルの両方に適用する。rank・trace・entropy・ヒストグラムなどの解析閾値は変更しない。現在のrank解析閾値は `1e-12`。

## 指定された縮約QFIMの図だけを再生成

```powershell
python src/common/tools/replot_qfim_index_spectra.py
```

既定では `h=0.1, 0.5, 0.9`、Reset DPQCの保存済み全層を対象にする。元データは各条件の `numerical_results/qfim/qfim_random_points_keep0123.npz` に保存された未マスクの `L{L}_eigs_desc`。再最適化やQFIMの再計算は行わない。

- Reset DPQC: `figs/dpqc_reset/u3_cartan/h_<h>/figures/qfim/qfim_eigs/reduced_keep_0123/L<L>_reduced_0123.pdf`

同じ親フォルダに層重ね描きの固有値スペクトル図が既存の場合は、その図も更新する。対象数は `--dry-run` で確認できる。ヒストグラム、固有値個数の閾値比較図、最適化パス、pure-fullの既存PDF、原稿はこのコマンドでは更新しない。

入力と出力予定数だけ確認する場合:

```powershell
python src/common/tools/replot_qfim_index_spectra.py --dry-run
```

特定条件だけを再生成する場合:

```powershell
python src/common/tools/replot_qfim_index_spectra.py --family dpqc_reset --h-param 0.1
```

再生成用スクリプトは、既存の可視化モジュールから対象の関数定義だけを読み出し、同じ描画処理と共通スタイルを使用する。モジュール全体の初期化・量子計算・無関係な作図を実行しないための処理である。PDF保存直前に、実際の散布図座標が元データの `lambda >= 1e-15` の点と完全一致することを検証する。照合記録は `tmp/qfim_display_cutoff/coordinate_validation.json` に保存する。
