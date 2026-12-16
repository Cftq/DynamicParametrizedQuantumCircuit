# 共通処理の配置

Unitary-PQC と Reset-DPQC の共通処理を用途別にまとめています。
通常の計算では `config_overparam.py` の設定と、各回路の
`*_compute.py`・`*_visualize.py` を使ってください。

## ファイルを探す

| 配置 | 用途 |
| --- | --- |
| [config_overparam.py](config_overparam.py) | 層数、試行数、最適化・解析の設定 |
| [plot.py](plot.py) | 共通の図のスタイルと描画補助 |
| `runtime/` | CPU・GPU・WSL、計算精度、共通パラメータ、早期停止 |
| `numerics/` | Hamiltonian、QFIM、密度行列の計算 |
| `analysis/energy/` | 保存済みエネルギー、収束、成功確率、heatmap |
| `analysis/qfim/` | 保存済みQFIMのランク、log-determinant、スペクトル |
| `optimization_path/` | 保存済み最適化経路の追加計算・読み込み・描画 |
| `tools/` | GPU依存パッケージ一覧、QFIMスペクトルの再描画 |
| `docs/` | 個別機能の説明 |

QFIM固有値の表示補助は `plot.py`、子プロセスの異常終了表示は
`runtime/dpqc_backend.py` にまとめています。

## 通常の実行

以下はプロジェクト直下からの例です。従来の入口は同じです。
`--stage all` はVQE最適化の後にQFIMを計算します。`--stage analysis` はQFIMのみを計算します。
通常の学習・解析・描画ではHS・Hessianを計算しません。

```powershell
python src/unitary_pqc/unitary_pqc_overparam_compute.py --h-param 0.1 --stage all
python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1

python src/dpqc/DPQC_overparam_reset_compute.py --h-param 0.1 --stage all
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1
```

保存先は従来どおり `figs/` 以下です。

## エネルギー図の保存先

両回路とも `figs/<回路>/u3_cartan/h_<h>/figures/energy/` の下を
図の種類ごとに分けます。通常描画・専用描画モード・補助プログラムで共通です。

| サブフォルダ | 保存内容 |
| --- | --- |
| `history/` | 損失・勾配ノルム・エネルギー誤差の履歴 |
| `final_energy/` | 最終エネルギー誤差の分布・beeswarm |
| `best_energy/` | 試行ごとの最小記録エネルギーと成功確率 |
| `success_probability/` | 最終エネルギーの成功率・閾値別成功確率 |
| `gap_normalized/` | ギャップ規格化した誤差と成功確率 |
| `convergence/` | 初回到達step・未到達割合・累積到達割合 |
| `heatmap/` | step・層数ごとの平均損失・絶対誤差 |
| `stopping/` | 実際の停止stepと早期停止の統計 |
| `parameters/` | 最終パラメータ間の距離 |

図に併設するNPZも同じサブフォルダに保存します。
学習履歴や解析入力の `numerical_results/energy/` の配置は共通です。
分類規則は `analysis/energy/output_paths.py` にまとめています。

## 補助機能の実行

移動した補助プログラムを個別に実行する場合は、次のパスを使ってください。

```powershell
python src/common/analysis/energy/best_energy.py --help
python src/common/optimization_path/run_optimization_path_rank.py --help
python src/common/optimization_path/optimization_path_compute.py --help
python src/common/optimization_path/plot_optimization_path_rank.py --help
python src/common/tools/replot_qfim_index_spectra.py --help
```

GPU環境の構築は [GPU実行手順](../dpqc/README_gpu.md) を参照してください。
Pythonから共通処理を読み込む場合も、新しい配置を指定します。
例えば、プロジェクト直下からの共通パラメータの読み込みは
`from src.common.runtime.shared_parameters import ParameterBank` です。

## 個別機能の説明

- [QNG の Woodbury 求解・計量キャッシュ・低ランク近似](docs/README_qng_solvers.md)
- [共通パラメータ点](docs/README_shared_parameters.md)
- [最小記録エネルギーと成功確率](docs/README_best_energy.md)
- [QFIM固有値の表示閾値](docs/README_qfim_eigenvalue_display.md)
- [最適化経路のQFIM・Hessianランク](docs/README_optimization_path_rank.md)
