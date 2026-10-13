# 最適化パスに沿った QFIM / Hessian の rank

Cartan U3 Reset DPQC の**保存済み最適化パラメータ**から、横軸を層数、縦軸を rank とする PDF を作成する。ランダム点の解析結果は使用しない。最適化自体を再実行する処理もない。

## 対象と定義

- 回路: `dpqc_reset/u3_cartan`
- 磁場: `h = 0.1, 0.5, 0.9`
- 層数: `1,2,3,4,5,6,7,8,10,12,14,16`
- 各条件100試行、各試行6個の保存済みパラメータ点
- Reset の保存時点: `t = 1,1000,2000,3000,4000,5000`

時点はアーカイブの `sample_iters` をそのまま使用する。Resetの最初を0と読み替えない。**全5000ステップを評価する図ではなく、保存された6時点の図である。** Reset の保存ファイルには `theta_0` が含まれない。

QFIM は物理量子ビット `keep0123` の縮約密度行列の SLD QFIM。密度行列の固有値和が `1e-12` を超える項を使用し、QFIM の `lambda >= 1e-12` を数える。Hessian はエネルギーを全 `60L` 個の実パラメータで二階微分した行列で、正負の曲率を含め `abs(lambda) >= 1e-12` を数える。計算精度は float64 / complex128。

追加計算の QFIM では、重み付き Hermitian 微分を256次元の実直交座標で表し、同じ非零固有値を持つ小さい Gram 行列を対角化する。パラメータ数が256を超える場合は厳密な零固有値を補い、元の `60L` 次元のスペクトルを保存する。Reset の QFIM の密度行列は既存の5量子ビット実装から求める。

Reset の Hessian は、各層の最後に補助量子ビットがゼロ状態へリセットされることを利用し、等価な4量子ビットの Kraus 表現でエネルギーを評価する。状態、エネルギー、勾配、Hessian-vector product、および16層での Hessian 固有値・rank の一致を元の5量子ビット実装と確認している。

## 保存先

それぞれの `h_<h>` に以下を保存する。

```text
figs/dpqc_reset/u3_cartan/h_<h>/figures/qfim/rank/optimization_path/
  qfim_rank_optimization_path_by_layer_keep0123.pdf
  qfim_rank_mean_sem_min_max_optimization_path_by_layer_keep0123.pdf

figs/dpqc_reset/u3_cartan/h_<h>/figures/hessian/optimization_path/
  hessian_rank_optimization_path_by_layer.pdf
  hessian_rank_mean_sem_min_max_optimization_path_by_layer.pdf
```

各 PDF と同名の `.npz` に元の rank、平均、SEM、最小・最大、実際の時点、試行数、元データのパスと SHA256 を保存する。

`rank_optimization_path_by_layer` は6時点ごとの平均 rank と、100個の独立試行に基づく SEM を示す。`rank_mean_sem_min_max_optimization_path_by_layer` は試行内で6時点を等重みで平均し、その試行平均の平均と SEM、全試行・保存時点における最小・最大を示す。相関のある同一試行の時点を独立600標本として SEM を計算しない。これは全最適化ステップにわたる時間平均や極値ではない。

## visualizeからの作図

Reset DPQCの通常の可視化に、保存済み最適化パスのQFIM・Hessian rank図を含めている。この4枚だけを再生成する場合は、プロジェクト直下で次を実行する。JAXや量子シミュレータは不要で、最適化・行列計算は行わない。

```powershell
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --optimization-path-rank-only
```

`--h-param`を`0.5`または`0.9`に変更すると、その磁場のフォルダへ保存する。3条件をまとめて再生成する例：

```powershell
foreach ($fieldValue in 0.1, 0.5, 0.9) {
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param $fieldValue --optimization-path-rank-only
}
```

専用モードは、両指標の保存データを検証してから4枚のPDFと同名の4個のNPZを書き出す。VQE履歴と最適化パスの固有値データが必要。必要なファイルがない場合は計算用コマンドを示して停止する。通常描画に追加したrank処理では、存在しない指標を警告付きでスキップする。Reset DPQCの通常描画では、追加計算キャッシュのVQE履歴SHA256が一致しない指標も警告付きでスキップし、その経路図を更新しない。専用モードではSHA256不一致をエラーとする。計算未完了、回路・磁場・層数の不一致は、どちらのモードでもエラーとする。

QFIMは`keep0123`、両指標のrank閾値は`1e-12`で固定している。ランダム点用の`--qfim-rank-threshold`、`--hessian-rank-threshold`や、QFIMスペクトル図の表示閾値はこの処理には適用しない。他の閾値や一部試行だけを調べる場合は、共通の`plot_optimization_path_rank.py`の`--threshold`、`--layers`、`--run-indices`を使用する。

Resetの既存の`--skip-optimization-path-qfim`は従来のQFIM履歴図を制御するもので、このrank図の出力は停止しない。通常描画でも、専用に保存された最適化パスのスペクトルを読み込む。

## 最適化パスの追加計算

プロジェクト直下から、全条件の追加計算と作図を逐次実行する。

```powershell
python src/common/optimization_path/run_optimization_path_rank.py --device gpu --chunk-size 960
```

Windows の GPU 実行には既存の `.dpqc-gpu-wsl.json` で設定された WSL Python を使用する。各条件は別プロセスで実行され、GPUジョブは逐次実行される。進捗・ログは `tmp/trajectory_rank` に保存される。再実行時は完了済みスペクトルを再利用する。

保存済みの Reset QFIM スペクトルだけから作図する場合:

```powershell
python src/common/optimization_path/plot_optimization_path_rank.py --family dpqc_reset --metric qfim
```

単一条件を追加計算・作図する場合:

```powershell
python src/common/optimization_path/optimization_path_compute.py --family dpqc_reset --h-param 0.1 --metric hessian --device gpu --chunk-size 960 --checkpoint-every 5
python src/common/optimization_path/plot_optimization_path_rank.py --family dpqc_reset --h-param 0.1 --metric hessian
```

追加計算の保存先は `numerical_results/<metric>/optimization_path/<metric>_optimization_path_L<L>.npz`。全行列の代わりに固有値・rankを保存し、未計算点は `completed=False`、固有値 `NaN`、rank `-1` で明示する。作図は要求した試行・層数がすべて完了した場合のみ行う。元の VQE データの SHA256 が変わった場合は再開を拒否する。

保存は同じフォルダ内の一時ファイルから原子的に置き換える。同期ソフトなどによる一時的な `PermissionError` は、既存ファイルを保持したまま最大15回（待機合計21.1秒）再試行する。その他のエラーや解消しない競合では処理を停止し、同じコマンドの再実行で保存済み結果から再開できる。

`--layers` と `--run-indices` で明示的に範囲を絞ることもできる。作図の範囲を絞った場合は専用サブフォルダに保存し、全100試行の図を上書きしない。

