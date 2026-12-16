# Best recorded energy の図

Cartan U3 Reset DPQC (`dpqc_reset`) の保存済み VQE エネルギー履歴から、各試行の最小エネルギーを集計する。既定の対象は `h=0.1, 0.5, 0.9`。

各層数・各試行について、初期評価を含む保存済みエネルギーの全時刻から

```text
best_energy = min_t E(t)
best_error = abs(best_energy - E0)
success_probability(delta) = count(best_error <= delta) / num_trials
```

を求める。最終時刻のエネルギーや `min_t abs(E(t)-E0)` ではなく、エネルギーを最小化した後の絶対誤差を用いる。丸め誤差による基底エネルギーの下回りも絶対誤差として保持する。許容誤差は既存図と同じ `1e-3, 1e-4, ..., 1e-10` の8種類で、境界値を成功に含む。成功判定に表示用の下限値は適用しない。

## 成功確率の図だけを追加・再生成する

プロジェクト直下で実行する。

```powershell
python src/common/analysis/energy/best_energy.py --success-only
```

単一条件を指定する場合:

```powershell
python src/common/analysis/energy/best_energy.py --success-only --family dpqc_reset --h-param 0.5
```

各条件の `figs/dpqc_reset/u3_cartan/h_<h>/figures/energy/best_energy/` に次の2ファイルを保存する。

- `success_probability_multiple_tolerances_best_recorded_energy.pdf`
- `success_probability_multiple_tolerances_best_recorded_energy.npz`

既存の `success_probability_multiple_tolerances.pdf` と best-energy beeswarm は、このコマンドでは更新しない。NPZ には層数、許容誤差、成功数・確率、試行別の最小エネルギー・絶対誤差・最初の最小値の保存インデックス、元データの SHA256、回路・h の情報を保存する。`success_counts` と `success_probabilities` の配列軸は `(layer, threshold)`。

`--success-only` を省略すると best-energy beeswarm・その統計と成功確率の図・統計をまとめて再生成する。通常の可視化処理が呼ぶ `write_best_energy_outputs` からも成功確率図が生成される。

## 入力データと検証

- Reset DPQC: `numerical_results/energy/vqe_optimization_histories.npz`、各層100試行・5001記録点。
- 保存済みの層数・試行数・記録点を使用する。再最適化は実行しない。
