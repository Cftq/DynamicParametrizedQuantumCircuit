# Reset-DPQCの学習・解析・描画

QNG は既定で `--history-mode compact` を使用し、計算・可視化に必要な履歴だけを保存します。保存項目と設定は [結果の省容量保存](../common/docs/README_result_storage.md) を参照してください。

## 縮約状態の SLD-QFIM による複数層・複数試行 QNG

compute の既定の stage は `qng` です。`--stage` を省略すると、設定されたすべての層数と試行IDの組合せを Quantum Natural Gradient で最適化します。
`--solver` も省略すると、計量を20 stepごとに更新する近似 QNG（`cached_woodbury`）を使います。コマンドで QNG や近似方式を明示する必要はありません。
現在の既定値は **層数 `1, 2, ..., 10, 12, 14, 16`、各層100試行、各試行3000 step** です。
各深さの `P = 60L` 個の角度を既存の回路順に更新します。初期値は共通パラメータバンクから読み込みます。
同じ層数・試行ID・シード・バンクなら Unitary-PQC と初期値が一致し、同じ試行IDでは浅い回路の初期値が深い回路の先頭部分と一致します。
各最適化はその初期値から独立に開始します。浅い回路の最適化後の角度を次の深さへ引き継ぐことはありません。

```powershell
# 既定の層スケジュール・各層100試行・各試行3000 stepで QNG を実行
python src/dpqc/DPQC_overparam_reset_compute.py --h-param 0.1

# 1・2・4層を各3試行（試行ID 1, 2, 3）で実行
python src/dpqc/DPQC_overparam_reset_compute.py --layers 1 2 4 --num-runs 3 --steps 100 --h-param 0.1 --device cpu

# 2層の試行ID 2だけを実行
python src/dpqc/DPQC_overparam_reset_compute.py --layers 2 --trial-id 2 --steps 100 --h-param 0.1 --learning-rate 0.01 --regularization 0.001

# 非連続の試行IDを選択
python src/dpqc/DPQC_overparam_reset_compute.py --layers 1 2 --trial-ids 2 4 --steps 100 --h-param 0.1
```

専用の `DPQC_overparam_reset_qng.py` に同じ引数を渡す場合は `--stage qng` を省略してください。
既定の stage は [config_overparam.py](../common/config_overparam.py) の `DPQC_RESET_DEFAULT_STAGE = "qng"`、
`QNG_LAYERS = None` では `MAX_LAYER`・`DENSE_UNTIL_LAYER`・`SPARSE_STEP` の層スケジュール、`QNG_NUM_RUNS = None` では `NUM_RUNS` を使います。
`QNG_LAYERS = [1, 2, 4]`、`QNG_NUM_RUNS = 3` のように QNG だけを変更できます。
特定の試行は `QNG_TRIAL_ID` または `QNG_TRIAL_IDS` で選択でき、既定値はいずれも `None` です。
設定で複数の試行指定が有効なら、`QNG_TRIAL_IDS`、`QNG_TRIAL_ID`、`QNG_NUM_RUNS`、`NUM_RUNS` の順に優先します。
更新回数は `QNG_STEPS = 3000` で、VQE の `STEPS` とは独立です。
Python API の `run_reset_qng_stage()` も、層数・試行ID・更新回数・学習率などを省略すると、同じ `config_overparam.py` の設定を使います。
明示したコマンドライン引数が設定ファイルより優先されます。`--num-runs`、`--trial-id`、`--trial-ids` は同時に指定できません。
`--stage analysis` はQFIMのみ、`--stage all` はVQE学習とQFIMを実行します。

出力系は Hamiltonian が作用する q0, q1, q2, q3 の順で、計算基底では q0 が最上位です。
Reset-DPQC の測定結果を平均した非選択的な出力から q4 と環境をトレースし、`rho` は `(16, 16)` になります。
Unitary-PQC でも同じ出力系・基底順を使用します。`h` は1回の最適化中で固定です。

`--solver exact` では各試行・各stepの現在の角度で `rho` と全状態微分 `D_i = ∂rho/∂theta_i` を計算し、
`b_i = Re Tr(H D_i)` と全パラメータ間の完全な SLD-QFIM `F` を構築します。
`(F + lambda I) v = b` を直接解いて `theta <- theta - eta v` で更新します。
`F` は SLD の規約（純粋状態では `F = 4 g_FS`）そのもので、行列履歴の保存を指定した場合は正則化前の値を記録します。
試行間で `F` や勾配を平均・共有せず、各試行の完全な QFIM を使います。
試行は順番に実行し、同じ深さではコンパイル済みの状態微分評価器を再利用します。
既定では QFIM・Gram の履歴を蓄積せず、更新に必要な現在の計量だけを保持します。各試行の結果は順次保存します。

既定の `cached_woodbury` は、SLD-QFIM を `F = A.T @ A` と表す実 Gram 行列と
正則化した系の Cholesky 分解を20 stepごと（0, 20, 40, ...）に更新します。
勾配と角度は毎step更新し、計量のキャッシュは各試行で初期化します。
`woodbury` は毎step再計算、`cached_lowrank` は更新時のみ指定ランクの SVD を適用します。
詳細な数式・保存形式・比較実験は [QNG solver の説明](../common/docs/README_qng_solvers.md) を参照してください。

| オプション | 既定値 | 用途 |
| --- | --- | --- |
| `--layers` | 設定の層スケジュール | 1つ以上の層数。例：`--layers 1 2 4` |
| `--num-runs` | `NUM_RUNS = 100` | 各層で試行ID `1..R` を実行 |
| `--steps` | `100` | 更新回数 |
| `--learning-rate` | `0.01` | 固定学習率 `eta > 0` |
| `--regularization` | `0.001` | 固定対角シフト `lambda > 0` |
| `--solver` | `cached_woodbury` | `exact` / `woodbury` / `cached_woodbury` / `cached_lowrank` |
| `--metric-refresh` | `20` | キャッシュの更新間隔。`exact`・`woodbury` は常に1 |
| `--metric-rank` | `none` | `cached_lowrank` の SVD ランク。例：32, 64, 128 |
| `--history-mode` | `compact` | 必要な履歴だけ保存。`full` は全角度・勾配などを保存 |
| `--store-qfim-history` | compact では無効 | `--history-mode full` と併用して全 QFIM 履歴を保存 |
| `--tau-rho` | `1e-12` | 固有値和 `p_a + p_b > tau_rho` の項を採用 |
| `--negative-eigenvalue-tolerance` | `1e-12` | 丸め誤差としてゼロ補正する負の密度行列固有値の許容幅 |
| `--jvp-chunk` | `8` | 状態微分の同時計算数。完全なQFIMのサイズは変わりません |
| `--trial-id` | 未指定 | 各層で1つの試行IDを実行（1始まり） |
| `--trial-ids` | 未指定 | 各層で指定した試行IDを実行。例：`--trial-ids 2 4` |
| `--output` | 自動設定 | 1層・1試行ならその結果、複数実行なら集計 NPZ のパス |

`tau_rho` は QFIM のランク閾値や `lambda` と独立です。一方の密度行列固有値がゼロでも、和が閾値を超える項は含めます。
許容幅を超える負固有値はエラーにします。実数は `float64`、複素数は `complex128` です。
`--device auto` は QNG では CPU を選びます。`--device gpu` も明示できます。
デバイス指定は JAX の状態・状態微分の計算に適用されます。固有分解、QFIM の組み立て、正則化付き線形求解は
CPU 上の NumPy/SciPy で行い、固有ベクトルや QFIM 自体は微分しません。

`--history-mode full` の各試行の保存配列は `theta_history` が `(steps+1, P)`、`energy_history` が `(steps+1,)`、
`gradient_history` と `direction_history` が `(steps, P)`、full モードの exact または明示指定時の `qfim_history` が `(steps, P, P)`、
`rho_eigenvalue_history` が `(steps+1, 16)` です。`steps+1` 点の配列は初期状態と最終更新後を含みます。
1試行の QFIM 履歴の配列サイズは `8 * steps * (60L)^2` bytes です。
全層・全試行の QFIM 履歴の非圧縮サイズは `8 * R * steps * sum_L((60L)^2)` bytes となります。試行を順次保存しても保存容量は試行数に比例します。
全stepの密行列を明示保存する場合、13深さ・各100試行・各100 stepでは、QFIM 履歴だけでモデルごとに約263 GiB（圧縮前）になります。
高速 solver でも既定の compact モードでは `gram_history` を保存しません。全角度履歴や計量更新時の Gram 行列が必要な場合は `--history-mode full` を指定します。
既存の VQE 描画用アーカイブとは別形式です。
層数と試行IDをそれぞれ1つ選ぶ場合、exact の保存先は `figs/dpqc_reset/u3_cartan/h_<h>/numerical_results/qng/qng_L<L>_trial_<trial_id>.npz` です。
高速モードでは `qng/` の下に `<solver>_refresh_<K>_rank_<fullまたはr>/` を挟みます。
既定では `cached_woodbury_refresh_20_rank_full/` です。以下の集計パスも同じ solver 別ディレクトリ内です。
計量の規約、出力量子ビット・基底順、パラメータ順、固定の `h`、初期値の由来、QNG 設定も保存します。

複数の層数または試行を実行すると、`numerical_results/qng/qng_sweep_results.npz` に集計結果を保存し、
各試行の履歴は `numerical_results/qng/qng_sweep_results_trials/qng_L<L>_trial_<trial_id>.npz` に保存します。
その後に層数と試行IDをそれぞれ1つ選んで再実行しても、集計結果が参照する個別ファイルを上書きしません。
層数の個数を `K`、試行数を `R` とすると、`layers` は `(K,)`、`trial_ids` は `(R,)`、
fullモードの `energy_history` は `(K, R, steps+1)`、`initial_energies` と `final_energies` は `(K, R)` です。
`trial_archive_paths` は各試行の NPZ への相対パス `(K, R)`、`completed` は完了済みの組合せを示す真偽値 `(K, R)` です。
集計ファイルを試行完了ごとに更新し、`status` に `running`・`failed`・`complete` を記録します。
全試行の完了時には、試行間の平均と標準偏差 `energy_mean_history`・`energy_std_history` `(K, steps+1)` も保存します。
full モードで保存する QFIM または Gram の履歴は個別ファイルに置き、集計ファイルには重複して格納しません。
`--output <file.npz>` は1層・1試行ならその試行ファイル、複数実行なら集計ファイルの保存先です。
複数実行で `--output /dir/experiment.npz` を指定すると、個別ファイルは `/dir/experiment_trials/qng_L<L>_trial_<trial_id>.npz` に保存します。
集計ファイルの `trial_archive_paths` は、既定の保存先でもカスタム出力でも、集計ファイルから各試行ファイルへのサブディレクトリを含む相対パスになります。

## step 数と層数に対する平均損失のヒートマップ

保存済みVQE履歴から、横軸を最適化step数、縦軸を層数としたヒートマップを作成します。
各層・各stepで全試行のエネルギー `E` の算術平均を色で示します。併せて、
試行ごとに `abs(E - E0)` を計算してから算術平均した絶対エネルギー誤差の図も保存します。
誤差の色は対数スケールです。横軸はstep 0から最後の保存stepまでの線形スケールで、
保存済みの全stepを使用します。
早期停止した試行は既存履歴の停止時点の値を保持して集計します。

```powershell
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --loss-heatmap-only
```

入力は保存済みVQE履歴とresetモデル情報です。QFIM・Hessianの保存結果や量子計算ランタイムは不要で、
学習・解析を再実行しません。他の専用描画モードとは同時指定できません。
通常の可視化コマンドでも同じヒートマップを追加出力します。
保存先は `figs/dpqc_reset/u3_cartan/h_<h>/figures/energy/heatmap/` です。

- `mean_energy_history_heatmap.png`：エネルギー損失の試行平均。
- `mean_energy_error_history_heatmap.png`：絶対エネルギー誤差の試行平均。
- `vqe_loss_heatmap_statistics.npz`：描画に用いた平均値とstep・層の情報。

## VQE の早期停止

`config_overparam.py` の `STEPS` は最大更新回数です。Reset-DPQC と Unitary-PQC は同じ停止条件を使います。既定の区間幅は K = 200 で、t = K, 2K, ... の時点で次の2条件を判定します。

- 相対的な損失変化：`abs(E_t - E_(t-K)) / max(1, abs(E_t)) < 1e-7`。
- 直近K stepの平均勾配ノルム：`mean(||grad E_s||_2, s=t-K+1..t) < 1e-4`。

両条件を同時に3回連続で満たし、最低 2,000 step 実行済みの場合に試行を停止します。勾配は各更新後の状態で評価したL2ノルムを平均し、時点 t-K の勾配を除き、時点 t の勾配を含めます。閾値と等しい場合は条件を満たしません。どちらかが条件を外れると連続回数をリセットし、計算中にNaN/Infが出た試行は収束と判定しません。この判定は損失の停滞を調べるもので、基底エネルギーへの到達を保証するものではありません。

設定項目は `VQE_EARLY_STOPPING_ENABLED`、`MIN_STEPS`、`WINDOW`、`PATIENCE`、`RTOL`、`GRADIENT_TOLERANCE`（すべて `VQE_EARLY_STOPPING_` 接頭辞付き）です。`WINDOW` が K、`RTOL = 1e-7` が相対変化の閾値、`GRADIENT_TOLERANCE = 1e-4` が平均勾配ノルムの閾値です。`ENABLED = False` で常に `STEPS` 回実行します。成功率の `TOLERANCE` は停止判定とは独立です。

`VQE_BATCH_SIZE`（`--vqe-batch-size`）は同時に計算する試行数の上限です。早期停止が有効な場合も、バッチ内の試行を `vmap` で並列に計算します。既定では200 stepごとに各試行の停止条件を個別に判定し、停止した試行をバッチから除きます。次の区間では継続中の試行だけを計算するため、停止した試行のエネルギー・勾配の反復計算は終了します。各試行の最適化状態と停止判定は独立して保持します。途中で別の試行を補充せず、そのバッチの全試行が終了してから次のバッチを開始します。

起動時に `VQE execution: parallel_active_trials`、進捗に `Run batches` と表示します。早期停止を無効にした場合は `vectorized_fixed_steps` と表示し、バッチ内の全試行を最大回数まで並列に計算します。早期停止が有効な場合は判定時のデバイスとの同期や、継続試行数が変わる際のJAXコンパイルが必要になるため、時間短縮の程度は停止率・層数・デバイスに依存します。

既存の履歴・QFIM 用サンプル配列の形状を維持し、残りの区間には停止時点の値とパラメータを保持します。NPZ の `L{L}_stop_steps`、`L{L}_stopped_early` に各試行の停止情報を保存し、`early_stopping_*` に判定設定、`vqe_execution_mode` に実行方式を保存します。可視化は停止後の保持を注記し、停止 step の集計も出力します。停止情報のない既存データも引き続き読み込めます。変更は次回起動する計算から適用され、実行中のプロセスは起動時の処理を続けます。

新しい結果には `early_stopping_method = "endpoint_relative_change_mean_gradient_v2"` を記録します。旧判定方式の結果や停止情報のない既存データも引き続き可視化できます。

`VQE_BATCH_SIZE` の既定値は100です。`--vqe-batch-size` を省略すると最大100試行を並列に実行します。総試行数が100未満の場合は実際の試行数が上限になり、明示的な `--vqe-batch-size` で変更できます。

## 実行方法

computeの既定値はQNGです。解析を選ぶ場合はQFIMのみを実行します。

```powershell
# QNG学習
python src/dpqc/DPQC_overparam_reset_compute.py --h-param 0.1 --parameter-seed 42

# ランダム点のQFIM解析（VQE履歴は不要）
python src/dpqc/DPQC_overparam_reset_compute.py --stage qfim --h-param 0.1 --parameter-seed 42

# QFIM固有値の可視化
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --qfim-spectrum-only
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --qfim-logdet-only
```

`--stage analysis` は `--stage qfim` と同じです。`--stage all` はVQE学習→QFIM解析を実行します。
HS・Hessianの計算と保存は通常の実行経路に含めません。
QFIM解析の層数・サンプル数は `config_overparam.py` の設定を使用します。
両回路で同じ共有バンク・シード・試行IDを指定すると、同じパラメータ点で解析します。

保存先は `figs/dpqc_reset/u3_cartan/h_<h>/` です。

| 保存内容 | 相対パス |
| --- | --- |
| QNG学習曲線・チェックポイント | `numerical_results/qng/` 以下のsolver別ディレクトリ |
| VQE学習結果 | `numerical_results/energy/` |
| QFIM解析結果 | `numerical_results/qfim/` |
| エネルギーの図 | `figures/energy/` |
| QFIMの図 | `figures/qfim/` |

エネルギーの図は種類別のサブフォルダに保存します。
一覧は [共通処理の説明](../common/README.md#エネルギー図の保存先) を参照してください。

通常の `visualize.py --h-param 0.1` は保存済みVQE・QFIM結果を描画します。
QFIM専用モードはVQE結果を必要とせず、ノートブックではこのモードを使用します。
通常の可視化でHessianの読込・描画は行いません。
最適化経路のランク図もQFIMのみが対象です。対応する経路データの再描画には
`--optimization-path-rank-only` を使用し、通常描画から省く場合は `--skip-optimization-path-rank` を指定します。

各層の量子ビット対 `(1,3)`, `(2,3)`, `(0,2)`, `(0,4)` に、次の順でゲートを適用します。

1. 両量子ビットそれぞれに `RY → RZ → RY`（各3パラメータ）。
2. その対に `RXX → RYY → RZZ`（3パラメータ）。
3. 両量子ビットそれぞれに `RY → RZ → RY`（各3パラメータ）。

量子ビット間・ブロック間・層間・前後でパラメータは共有しません。1ブロック15個、1層60個、L層で `60 * L` 個です。パラメータ配列は層、ブロックの順で並べ、各ブロック内は前段の第1量子ビット3個、第2量子ビット3個、`RXX,RYY,RZZ` の3個、後段の第1量子ビット3個、第2量子ビット3個の順です。`U3` はここでは上記 `RY → RZ → RY` を意味します。各層の末尾にあるreset処理 `CX(center→fresh) → CRX(fresh→center,π)` と、数値計算における等価な `trace_center(ρ) ⊗ |0⟩⟨0|` は従来どおりです。

QFIMスペクトルの `qfim_log10_histogram_random_points_<keep>.pdf` は、全試行・表示層に共通の等幅 `log10(lambda)` ビンで、試行ごとに `P_l,r(x_j) = n_l,r,j / (n_l,r * Δx)` を計算し、`P̄_l(x_j) = (1/R) Σ_r P_l,r(x_j)` の曲線だけを表示します。SD帯は表示せず、SDの集計値はNPZに保存します。横軸は `x = log10(lambda)`、縦軸は平均確率密度 `P̄_l(x)` で、ピーク値では割りません。各試行の密度と平均密度の面積は1です。`R` は保存データの試行数（既定100）を用い、固有値数が異なる試行も等しい重みで平均します。共通の閾値は `lambda > QFIM_EFFECTIVE_RANK_THRESHOLD`（既定 `1e-12`）です。閾値を超える固有値がない試行では分母が0となるため、その層の平均密度とSDは未定義（NaN）とし、図の凡例にも明示します。ビンは半開区間で、最後の境界を最大値より大きく取ります。

追加の `qfim_log10_histogram_pooled_random_points_<keep>.pdf` は層ごとに全保存試行の固有値を集計した分布です。各固有値を等しく数え、密度を層ごとの最大値で割り、SD帯は付けません。集計値も `qfim_spectrum_random_points_<keep>.npz` に保存します。NPZの `histogram_density` が平均確率密度、`L<l>_histogram_density` が試行ごとの確率密度です。互換用の `histogram_normalized` はピーク規格化値を保持しますが、平均密度図には使いません。`--qfim-spectrum-only` で再学習・QFIM再計算なしに両図を作成でき、`--qfim-spectrum-layers 1,4,8` で両図の表示層を、`--qfim-spectrum-bins 50` で共通ビン数を指定できます。

モデルIDは `dpqc_reset_u3_cartan_fixed_rx_pi`、モデル情報のschemaは3です。
旧12パラメータ回路の `figs/dpqc_reset/h_<h>/` は別モデルの結果です。
新しい60パラメータ回路の解析・描画には `u3_cartan` 以下のデータを使用してください。

## エネルギー誤差の閾値に達するまでの step 数

保存済み VQE 履歴から、各 step までに一度でも `abs(E - E0) <= delta` を満たした試行の割合を描画します。`E0` は保存された基底エネルギーです。横軸は最適化 step、縦軸は全試行に対する累積到達割合（0〜1）、色は層数です。既定の閾値は `1e-2`, `1e-4`, `1e-6` で、閾値ごとに別の PDF を保存します。通常の可視化にも含まれます。

```python
!python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --convergence-only
```

閾値を変更する場合は、オプションを繰り返し指定します。

```python
!python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --convergence-only --convergence-tolerance 1e-3 --convergence-tolerance 1e-5
```

出力先は `figs/dpqc_reset/u3_cartan/h_<h>/figures/energy/convergence/` で、今回の累積割合の図は `convergence_attainment_cdf_delta_*.pdf` です。同時に到達 step の中央値と未到達割合の図も保存します。各試行の初回到達 step と累積割合は `numerical_results/energy/vqe_convergence_time_statistics.npz` に保存されます。

初期状態は step 0 です。一度到達した後に誤差が増えても到達済みとして数え、未到達や未到達のまま早期停止した試行も分母に含めます。停止後の補完値は初回到達の判定から除外します。この閾値は図の集計用で、最適化の早期停止条件は変更しません。描画だけなので、VQE の再実行や QFIM・Hessian の保存結果は不要です。

## ギャップで規格化した最適化性能

保存済みの各試行の最終エネルギーを使って、横軸を層数、縦軸を
`(E_final - E0) / Delta` としたbeeswarm plotと、規格化誤差の成功確率の図を作成します。
beeswarmでは各試行の縦軸の値を保持して横方向へ配置し、層ごとの中央値を横線で示します。
`Delta = E1 - E0` は同じHamiltonianのスペクトルギャップです。
基底状態が縮退している場合、`E1` は基底エネルギーより高い最初の異なる固有値を指します。
成功判定は `(E_final - E0) / Delta < epsilon` で、
`epsilon = 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10` のそれぞれに対して初期値試行中の成功割合を求めます。

これらの図だけを追加する場合は、プロジェクトのルートで次を実行します。
学習・QFIM・Hessianは再計算せず、QFIM・Hessianの保存済み解析結果も必要ありません。
入力には保存済み学習結果とresetモデルのメタデータを使います。

```powershell
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --gap-normalized-only
```

出力先は `figs/dpqc_reset/u3_cartan/h_<h>/` の下です。

- `figures/energy/gap_normalized/final_gap_normalized_energy_error.pdf`
- `figures/energy/gap_normalized/success_probability_multiple_tolerances_gap_normalized.pdf`
- `figures/energy/gap_normalized/gap_normalized_success_probability.pdf`
- `numerical_results/energy/gap_normalized_energy_statistics.npz`

成功率の2つのPDFは同じ内容で、従来のファイル名も維持しています。平均・SEM・最小最大・中央値は数値ファイルに保存します。
通常の可視化コマンドにもこれらの出力を追加しています。
規格化前の誤差に基づく `success_probability_multiple_tolerances.pdf` は `delta = 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10` の8閾値を使い、従来どおり `<= delta` で成功を判定します。
`--gap-normalized-only` は `--hessian-only` や `--with-hessian` と同時には指定できません。

## 最適化中の最小保存エネルギー

通常の可視化では、既存の最終値の図に加えて
`figures/energy/best_energy/best_energy_error_beeswarm_logscale.pdf` を出力します。
各試行の全保存エネルギー（初期値を含む）の最小値を取り、`abs(min_t E(t) - E0)` を表示します。
100試行をまとめた最小値ではなく、試行ごとに1点です。
対数表示だけに下限 `1e-12` を適用します。既存の成功率は最終値の定義を保ちます。
同じフォルダの `best_energy_error_statistics.npz` に下限適用前の最小エネルギー・誤差・最小値のステップ（0始まり、同値なら最初）を保存します。

保存済みのVQE履歴だけから、この図を再生成できます。JAXや再最適化は不要です。

```powershell
python src/common/analysis/energy/best_energy.py --family dpqc_reset --h-param 0.1 0.5 0.9
```

引数なしならReset DPQCの3つのhを処理します。
Resetの既存履歴は初期点と全更新後の値を含むため、5000更新では `t=0,...,5000` が対象です。

## ランダム点QFIMの平均log-determinant

保存済みのQFIM固有値から、層数に対する `mean_theta[log det(I + kappa F)]` を描画します。既定値は `kappa = 1` で、`--qfim-logdet-kappa 10` のように有限の正の値で変更できます。通常の可視化にも出力を追加しています。この指標だけを出力するコマンドは次です。

```powershell
python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --qfim-logdet-only
```

専用モードはQFIM・学習・Hessianを再計算しません。VQE履歴も必要ありません。`figs/dpqc_reset/u3_cartan/h_<h>/numerical_results/qfim/` の `qfim_random_points_keep0123.npz` と `qfim_random_points_keep01234.npz`、現在のresetモデルを識別する `reset_model_metadata.json` を使用します。

各ランダム点で、保存された全固有値による `sum_i log1p(kappa * lambda_i)` を計算してから平均します。自然対数を使い、ランクの閾値やパラメータ数による規格化を加えません。既存のサンプル生成分布 `p(theta)` は各角度が独立な `[-pi, pi)` の一様分布です。

出力先は `figs/dpqc_reset/u3_cartan/h_<h>/figures/qfim/logdet/` で、`keep0123`・`keep01234` ごとの `qfim_logdet_random_points_<keep_key>_kappa_1.pdf` と `.npz` を保存します。図は平均±SEMを示し、数値ファイルには各点の値、最小・最大を含む統計量、κ、サンプル数、入力情報を保存します。κを変えると別名で保存されます。`--qfim-logdet-only` は `--gap-normalized-only`、`--hessian-only`、`--with-hessian` と同時指定できません。
