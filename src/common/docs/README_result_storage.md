# 計算結果の軽量保存

`implement.ipynb` の両回路は、学習・解析・描画に必要な情報を圧縮NPZで保存します。
float64 / complex128 の計算精度、層数、試行数、更新回数、最適化の更新式は変更しません。

## QNG

`config_overparam.py` の既定値は次のとおりです。

```python
QNG_HISTORY_MODE = "compact"
QNG_HISTORY_SAMPLE_EVERY = 1000
QNG_STORE_QFIM_HISTORY = None
```

軽量形式では、各試行に以下を保存します。

- 全stepのエネルギー、勾配ノルム、密度行列の固有値、計算時間・求解残差などの小さな診断値。
- 初期、指定間隔、最終stepのパラメータ `theta_history` と、そのstep番号 `theta_history_steps`。
- 回路、Hamiltonian、solver、シード、試行ID、共有パラメータバンクなどの再現用メタデータ。

QFIM・Gram行列、全stepのパラメータ・勾配・更新方向を履歴として蓄積しません。
`qfim_history`・`gram_history`・`gradient_history`・`direction_history` は空配列です。
計算に必要な現在の行列と分解は保持しますが、更新後の過去の行列は解放します。
各層の全試行が終了した時点で、その層のJAXコンパイルキャッシュも解放します。

複数試行の集計ファイルは、層ごとのエネルギー平均・標準偏差、集計済み試行数
`energy_curve_count`、初期・最終エネルギー、完了フラグと個別ファイルへの相対パス
`trial_archive_paths` を保持します。全試行のエネルギー曲線は重複保存せず、個別ファイルの
`energy_history` から取得します。標準偏差は母標準偏差（`ddof=0`）です。
未完了の層の平均・標準偏差はNaN、途中の層は保存が完了した試行だけの集計です。
エネルギー誤差は `abs(energy_history - ground_energy)` で求められます。

保存間隔だけを変える例です。初期・最終stepは間隔に関係なく残します。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --history-sample-every 100 --h-param 0.1
python src/unitary_pqc/unitary_pqc_overparam_compute.py --history-sample-every 100 --h-param 0.1
```

以前の詳細履歴が必要な場合は `--history-mode full` を指定します。
その場合はexact solverで密なQFIM履歴、高速solverで計量更新ごとのGram履歴を保存し、
`--store-qfim-history` を併用すると高速solverでも全更新の密なQFIMを保存します。
このオプションは大量のメモリ・容量を使用するため、compactとは併用できません。
低レベルの `run_qng()` APIは互換性のため `history_mode="full"` が既定です。
compute CLIと `run_qng_stage()` は設定ファイルに従い、compactが既定です。

軽量形式から省略した全stepのQFIMを復元することはできません。
保存したパラメータで後から再評価できます。`reconstruct_qfim_history()` は
compactを受け取ると、再評価が必要であることを示す例外を返します。
ノートブックのランダム点QFIM解析は共有パラメータバンクを使うため、QNGの詳細履歴は不要です。

## ランダム点QFIM

QFIMの正確な固有値を部分系ごとの正規アーカイブに保存します。
固有値はfloat64のまま保持し、小さい固有値を保存時に丸めたり切り捨てたりしません。
Unitary-PQCの旧統合ファイル `qfim_random_points.npz` への重複書き込みは行いません。
可視化は `qfim_random_points_keep0123.npz`・`qfim_random_points_keep01234.npz` を使用します。
共有パラメータバンクにある評価点は各解析アーカイブへ重複保存しません。

## 既存結果

既存の結果ファイルは削除・一括変換しません。通常の実行経路はQNG・VQE・QFIMに絞り、HS・Hessianの計算と出力は行いません。
可視化コマンドは従来どおりで、新たに計算した結果は軽量形式になります。
この変更で学習中の現在のQFIMや、JAXの計算用メモリそのものが不要になるわけではありません。
