# 保存済み最適化経路のQFIMランク

VQEで保存したパラメータと時点から、出力4量子ビットのSLD-QFIM固有値・ランクを計算します。
ランダム点の解析とは異なり、保存済みVQE履歴が必要です。
全試行・全保存時点を既定の対象とし、計算済み点は完了マスクを検証して再利用します。

```powershell
python src/common/optimization_path/optimization_path_compute.py --family dpqc_reset --h-param 0.1 --metric qfim --device cpu
python src/common/optimization_path/plot_optimization_path_rank.py --family dpqc_reset --h-param 0.1 --metric qfim
```

ランクは `lambda >= 1e-12` の個数です。時点別平均・SEMと、保存時点をまとめた平均・SEM・最小・最大を層数に対して描画します。
同一試行内の保存時点は独立試行として扱わず、時点をまとめるSEMは試行ごとの平均から求めます。
図と統計値は `figures/qfim/rank/optimization_path/` に保存します。
入力履歴のハッシュ、モデル情報、試行・時点・パラメータの配列サイズを検証し、不一致データを流用しません。
QNGの軽量履歴はこのVQE履歴形式と異なります。ノートブックのランダム点QFIM解析には経路解析結果は不要です。
