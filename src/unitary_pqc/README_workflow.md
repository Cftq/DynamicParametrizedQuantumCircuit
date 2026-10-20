# Unitary-PQC：末尾の Rz → Rx → Rz を除いた Cartan 回路

## 縮約状態の SLD-QFIM による複数層・複数試行 QNG

compute の既定の stage は `qng` です。`--stage` を省略すると、設定されたすべての層数と試行IDの組合せを Quantum Natural Gradient で最適化します。
`--solver` も省略すると、計量を20 stepごとに更新する近似 QNG（`cached_woodbury`）を使います。コマンドで QNG や近似方式を明示する必要はありません。
現在の既定値は **層数 `1, 2, ..., 10, 12, 14, 16`、各層100試行、各試行100 step** です。
各深さの角度は既存の回路順の `P = 60L` 要素です。試行ID（1始まり）、`--parameter-seed`、`--parameter-bank-dir` で共通バンクの初期値を選びます。
同じ層数・試行ID・シード・バンクなら Reset-DPQC と初期値が一致し、同じ試行IDでは浅い回路の初期値が深い回路の先頭部分と一致します。
各最適化はその初期値から独立に開始し、浅い回路の最適化結果を次の深さへ引き継ぎません。

```powershell
# 既定の層スケジュール・各層100試行・各試行100 stepで QNG を実行
python src/unitary_pqc/unitary_pqc_overparam_compute.py --h-param 0.1

# 1・2・4層を各3試行（試行ID 1, 2, 3）で実行
python src/unitary_pqc/unitary_pqc_overparam_compute.py --layers 1 2 4 --num-runs 3 --steps 100 --h-param 0.1 --device cpu

# 2層の試行ID 2だけを実行
python src/unitary_pqc/unitary_pqc_overparam_compute.py --layers 2 --trial-id 2 --steps 100 --h-param 0.1 --learning-rate 0.01 --regularization 0.001

# 非連続の試行IDを選択
python src/unitary_pqc/unitary_pqc_overparam_compute.py --layers 1 2 --trial-ids 2 4 --steps 100 --h-param 0.1
```

専用の `unitary_pqc_overparam_qng.py` に同じ引数を渡す場合は `--stage qng` を省略してください。
既定の stage は [config_overparam.py](../common/config_overparam.py) の `UNITARY_PQC_DEFAULT_STAGE = "qng"`、
`QNG_LAYERS = None` では `MAX_LAYER`・`DENSE_UNTIL_LAYER`・`SPARSE_STEP` の層スケジュール、`QNG_NUM_RUNS = None` では `NUM_RUNS` を使います。
`QNG_LAYERS = [1, 2, 4]`、`QNG_NUM_RUNS = 3` のように QNG だけを変更できます。
特定の試行は `QNG_TRIAL_ID` または `QNG_TRIAL_IDS` で選択でき、既定値はいずれも `None` です。
設定で複数の試行指定が有効なら、`QNG_TRIAL_IDS`、`QNG_TRIAL_ID`、`QNG_NUM_RUNS`、`NUM_RUNS` の順に優先します。
更新回数は `QNG_STEPS = 100` で、VQE の `STEPS` とは独立です。
Python API の `run_unitary_pqc_qng_stage()` も、層数・試行ID・更新回数・学習率などを省略すると、同じ `config_overparam.py` の設定を使います。
明示したコマンドライン引数が設定ファイルより優先されます。`--num-runs`、`--trial-id`、`--trial-ids` は同時に指定できません。
`all` は従来の VQE・QFIM/HS・Hessian の実行順を維持し、QNG は含みません。

QNG は q4 をトレースした q0, q1, q2, q3 の縮約密度行列 `(16, 16)` を使用します。
計算基底では q0 が最上位で、Reset-DPQC と同じ出力系・基底順です。
`--solver exact` では各試行・各stepで現在の角度から `rho`、全状態微分 `D_i = ∂rho/∂theta_i`、
`b_i = Re Tr(H D_i)`、全パラメータの相関を含む `(P, P)` の SLD-QFIM `F` を再計算します。
`h` を固定し、`(F + lambda I) v = b` を直接解いて `theta <- theta - eta v` で更新します。
計量は SLD-QFIM そのもの（純粋状態では `F = 4 g_FS`）で、正則化前の `F` を記録します。
試行間で `F` や勾配を平均・共有せず、各試行の完全な QFIM を使います。
試行は順番に実行し、同じ深さではコンパイル済みの状態微分評価器を再利用します。
各試行の履歴を保存してから大きな QFIM 履歴を解放するため、全試行の QFIM 履歴を同時には保持しません。

既定は `--solver cached_woodbury --metric-refresh 20 --metric-rank none` です。
実 Gram 行列 `F = A.T @ A` と Cholesky 分解を0, 20, 40, ... stepで更新し、
勾配と角度は毎step更新します。`woodbury` は毎step更新、
`cached_lowrank --metric-rank 64` などでは更新時のみ SVD 近似を使います。
キャッシュは深さ・試行ごとに独立です。詳細は [QNG solver の説明](../common/docs/README_qng_solvers.md) を参照してください。

既定値は `--steps 100`、`--learning-rate 0.01`、`--regularization 0.001`、
`--tau-rho 1e-12`、`--negative-eigenvalue-tolerance 1e-12`、`--jvp-chunk 8` です。
`tau_rho` は密度行列の固有値和 `p_a + p_b` に対する閾値で、QFIM のランク閾値や `lambda` とは独立です。
一方がゼロ固有値でも、和が閾値を超える項は含めます。許容幅を超える負固有値はエラーにします。
`--jvp-chunk` は状態微分の同時計算数を指定し、完全なQFIMのサイズは変わりません。
数値精度は `float64` / `complex128`、`--device auto` は QNG では CPU を選びます。
デバイス指定は JAX の状態・状態微分の計算に適用されます。固有分解、QFIM の組み立て、正則化付き線形求解は
CPU 上の NumPy/SciPy で行い、固有ベクトルや QFIM 自体は微分しません。

各試行の `theta_history` は `(steps+1, P)`、
`energy_history` は `(steps+1,)`、`gradient_history` と `direction_history` は `(steps, P)`、
exact または `--store-qfim-history` 指定時の `qfim_history` は `(steps, P, P)`、`rho_eigenvalue_history` は `(steps+1, 16)` です。
`steps+1` 点の配列は初期状態と最終更新後を含みます。1試行の QFIM 履歴の配列サイズは `8 * steps * (60L)^2` bytes です。
全層・全試行の QFIM 履歴の非圧縮サイズは `8 * R * steps * sum_L((60L)^2)` bytes となります。試行を順次保存しても保存容量は試行数に比例します。
全stepの密行列を明示保存する場合、13深さ・各100試行・各100 stepでは、QFIM 履歴だけでモデルごとに約263 GiB（圧縮前）になります。
高速モードの既定保存は計量更新時の `gram_history` と `metric_source_steps` で、この密行列履歴を作りません。
層数と試行IDをそれぞれ1つ選ぶ場合、exact の保存先は `figs/unitary_pqc/u3_cartan/h_<h>/numerical_results/qng/qng_L<L>_trial_<trial_id>.npz` です。
高速モードでは `qng/` の下に `<solver>_refresh_<K>_rank_<fullまたはr>/` を挟みます。
既定では `cached_woodbury_refresh_20_rank_full/` です。以下の集計パスも同じ solver 別ディレクトリ内です。
計量の規約、出力量子ビット・基底順、パラメータ順、固定の `h`、初期値の由来、QNG 設定も保存します。

複数の層数または試行を実行すると、`numerical_results/qng/qng_sweep_results.npz` に集計結果を保存し、
各試行の履歴は `numerical_results/qng/qng_sweep_results_trials/qng_L<L>_trial_<trial_id>.npz` に保存します。
その後に層数と試行IDをそれぞれ1つ選んで再実行しても、集計結果が参照する個別ファイルを上書きしません。
層数の個数を `K`、試行数を `R` とすると、`layers` は `(K,)`、`trial_ids` は `(R,)`、
`energy_history` は `(K, R, steps+1)`、`initial_energies` と `final_energies` は `(K, R)` です。
`trial_archive_paths` は各試行の NPZ への相対パス `(K, R)`、`completed` は完了済みの組合せを示す真偽値 `(K, R)` です。
集計ファイルを試行完了ごとに更新し、`status` に `running`・`failed`・`complete` を記録します。
全試行の完了時には、試行間の平均と標準偏差 `energy_mean_history`・`energy_std_history` `(K, steps+1)` も保存します。
QFIM または Gram の履歴は個別ファイルに保存され、集計ファイルには重複して格納しません。
`--output <file.npz>` は1層・1試行ならその試行ファイル、複数実行なら集計ファイルの保存先です。
複数実行で `--output /dir/experiment.npz` を指定すると、個別ファイルは `/dir/experiment_trials/qng_L<L>_trial_<trial_id>.npz` に保存します。
集計ファイルの `trial_archive_paths` は、既定の保存先でもカスタム出力でも、集計ファイルから各試行ファイルへのサブディレクトリを含む相対パスになります。

既存の VQE 描画用アーカイブとは別形式です。詳細なオプション一覧は
[Reset-DPQC の QNG 手順](../dpqc/README_reset_workflow.md#縮約状態の-sld-qfim-による複数層複数試行-qng)を参照してください。

## VQE の早期停止

`STEPS` は最大更新回数です。既定の K = 200 ごとに、`abs(E_t - E_(t-K)) / max(1, abs(E_t)) < 1e-7` と `mean(||grad E_s||_2, s=t-K+1..t) < 1e-4` の両方を判定します。両条件が3回連続で成立し、最低 2,000 step 実行済みの場合に停止します。勾配の平均は各更新後のL2ノルムで、時点 t-K を除き、t を含めます。両閾値とも厳密な未満の判定です。設定と判定式の詳細は [共通の停止条件](../dpqc/README_reset_workflow.md#vqe-の早期停止) を参照してください。`config_overparam.py` の `VQE_EARLY_STOPPING_ENABLED = False` で無効にできます。新しい結果には `early_stopping_method = "endpoint_relative_change_mean_gradient_v2"` を記録します。

`VQE_BATCH_SIZE`（`--vqe-batch-size`）を上限に、早期停止が有効な場合もバッチ内の試行を `vmap` で並列に計算します。既定では200 stepごとに各試行の停止条件を個別に判定し、停止した試行を除いて次の区間を実行します。各試行の最適化状態と停止判定は独立して保持し、停止後のエネルギー・勾配の反復計算を終了します。途中で別の試行を補充せず、そのバッチの全試行が終了してから次のバッチを開始します。実行方式は `parallel_active_trials` と記録します。早期停止を無効にした場合は `vectorized_fixed_steps` と記録し、バッチ内の全試行を最大回数まで並列に計算します。

`VQE_BATCH_SIZE` の既定値は100です。`--vqe-batch-size` を省略すると最大100試行を並列に実行します。総試行数が100未満の場合は実際の試行数が上限になり、明示的な `--vqe-batch-size` で変更できます。

判定時のデバイスとの同期や、継続試行数が変わる際のJAXコンパイルが必要になるため、時間短縮の程度は停止率・層数・デバイスに依存します。変更は次回起動する計算から適用され、実行中のプロセスは起動時の処理を続けます。

各試行の停止 step・停止理由の区別（早期停止／最大回数）・判定設定を NPZ に保存します。履歴は従来の `steps` 点（更新前の値）、サンプルの座標も従来どおりです。停止後の区間には停止時点の値を保持し、可視化で注記します。新しいデータでは最終パラメータのエネルギーを別途保存し、最終エネルギーの集計に使います。古いデータの読み込みにも対応しています。

プロジェクトのルートから実行してください。以下の `!python` は Jupyter Notebook 用です。ターミナルでは先頭の `!` を外してください。

系の量子ビットは q0–q3、補助量子ビットは q4 です。各層で `(1,3)`、`(2,3)`、`(0,2)`、`(0,4)` の順に4個の U3-Cartan ブロックを適用します。各ブロックは、両量子ビット上の独立な `Ry → Rz → Ry`、`Rxx → Ryy → Rzz`、両量子ビット上の独立な `Ry → Rz → Ry` で構成されます。ここで U3 はこの Euler 回転を指します。

**1層のパラメータ数は `4 × 15 = 60`、L層では `60L` です。** q4 の各層末尾にあった `Rz(varphi) → Rx(2*phi) → Rz(varphi)` を削除しています。5量子ビット全体をユニタリに発展させ、測定・reset・測定結果に応じた操作は行いません。エネルギーは系の4量子ビットを対象とし、QFIM・HS は系の縮約状態と5量子ビット全体の純粋状態を解析します。

## 最適化から解析・描画まで

各試行・各層の初期パラメータは、reset-DPQC と同じ永続パラメータバンクから読み込みます。層数を増やすと既存層の初期値をそのまま引き継ぎ、新しい層の60角度を追加します。例えば同じ試行では、1層の初期値が2層の初期値の先頭60要素と完全に一致します。最適化は毎回この初期値から開始し、全層の角度を更新します。

同じ層数・試行IDの VQE 初期値、ランダム点 QFIM・HS・Hessian の評価点は一致します。既定のシードは `config_overparam.PARAMETER_SEED`、保存先は `figs/shared_parameters/u3_cartan/seed_<seed>/` です。`--parameter-seed 42`（別名 `--seed-base`）と `--parameter-bank-dir <directory>` は compute と個別工程で共通に指定できます。試行数・層数・バッチサイズ・実行順序を変えても、既存の値は変わりません。詳細は [共通パラメータの仕様](../common/docs/README_shared_parameters.md) を参照してください。

VQE の `NUM_RUNS` と解析の `NUM_QFIM_SAMPLES` を同じ数にすると全試行が対応し、異なる場合も共通する試行IDの点は一致します。VQE 結果に `L{L}_theta_initial`、解析結果に `L{L}_theta`、両方にシード・バンクID・`trial_ids` を保存します。旧方式の結果を新しい対応関係で比較する場合は、同じシードで再計算してください。最適化経路の解析は保存済み履歴の各時点で評価します。

従来の VQE と解析・描画を一通り実行する場合は、次のセルを順に実行します。例は `h=0.1` です。

```python
!python src/unitary_pqc/unitary_pqc_overparam_compute.py --h-param 0.1 --stage all --device auto
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1
!python src/unitary_pqc/unitary_pqc_overparam_draw_circuits.py --h-param 0.1
```

`--stage all` は VQE、QFIM・HS、Hessian をそれぞれ別の Python プロセスで順に実行します。描画は保存済み結果を使用します。最適化・可視化・回路描画で同じ `--h-param` を指定してください。回路描画は指定した `h` の保存先を使用します。個別のファイルや出力先を指定する場合は `--input` と `--output-dir` で上書きできます。

## 工程を個別に実行する

| コマンドの指定 | 処理 |
| --- | --- |
| `compute.py --stage all` | 最適化、その後 QFIM・HS と Hessian |
| `compute.py --stage vqe` または `_vqe.py` | 最適化と学習結果の保存 |
| `compute.py`、`compute.py --stage qng` または `_qng.py` | 複数層・複数試行の縮約状態 SLD-QFIM による QNG。`--layers 1 2 4 --num-runs 3` などで変更可能 |
| `compute.py --stage analysis` | QFIM・HS と Hessian |
| `compute.py --stage qfim` または `_qfim.py` | ランダム点と最適化経路の QFIM・HS |
| `compute.py --stage hessian` または `_hessian.py` | ランダム点の Hessian |

**既定の stage は `qng` です。従来の VQE は `--stage all` または `--stage vqe`、解析だけを実行する場合は `--stage analysis` を指定してください。** 通常の QFIM は保存済み VQE パラメータ履歴を読み込みます。同じ60パラメータ回路の VQE 結果があれば、学習を繰り返さず解析できます。

```python
# 最適化だけ
!python src/unitary_pqc/unitary_pqc_overparam_vqe.py --h-param 0.1

# 保存済み学習結果を使って QFIM・HS と Hessian を計算
!python src/unitary_pqc/unitary_pqc_overparam_compute.py --stage analysis --h-param 0.1

# 解析工程をそれぞれ実行する場合
!python src/unitary_pqc/unitary_pqc_overparam_qfim.py --h-param 0.1
!python src/unitary_pqc/unitary_pqc_overparam_hessian.py --h-param 0.1
```

ランダム点だけの QFIM・HS には `--random-only` を指定します。この場合、VQE の保存結果は不要です。Hessian は常に VQE・QFIM の保存結果から独立して計算します。同じ設定なら、ランダム点 QFIM と Hessian は同じ乱数シード・パラメータ点を使用します。

```python
# ランダム点 QFIM・HS だけ
!python src/unitary_pqc/unitary_pqc_overparam_qfim.py --h-param 0.1 --random-only

# ランダム点 QFIM・HS と Hessian
!python src/unitary_pqc/unitary_pqc_overparam_compute.py --stage analysis --h-param 0.1 --random-only
```

全体の可視化は、VQE、ランダム点と最適化経路の QFIM・HS、Hessian の保存結果を使用します。`--random-only` で計算した結果だけを描画するときは、以下の専用モードを使用してください。

## 保存済み結果の可視化

```python
# 全体の図：エネルギー、収束、QFIM、HS、Hessian など
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1

# エネルギー誤差をスペクトルギャップで規格化した図と成功確率
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --gap-normalized-only

# Hessian のランク・条件数・固有値など
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --hessian-only

# QFIM ランクの平均・SEM・最小・最大
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --qfim-rank-only --qfim-rank-threshold 1e-12

# QFIM の平均 log det(I + kappa F)
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --qfim-logdet-only --qfim-logdet-kappa 1

# QFIM 固有値の対数分布など（保存済みの全層を表示）
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --qfim-spectrum-only
```

これらの `--*-only` モードは同時指定せず、必要な保存結果だけを読み込みます。最適化や行列解析を再実行せず、JAX・Optax・TensorCircuit の読み込みも不要です。QFIM のランク・log-determinant・対数分布は `qfim_random_points_keep0123.npz` と `qfim_random_points_keep01234.npz` を使用します。前者が4量子ビットの縮約状態、後者が5量子ビット全体の純粋状態です。

QFIM ランクは `lambda_i >= threshold` の個数です。log-determinant は保存された全固有値から各サンプルの値を計算して平均します。ギャップ規格化の最終エネルギーには、保存されていれば `L{L}_final_energies` の最終パラメータの値を使います。この配列のない旧データでは、従来どおりエネルギー履歴の最後の値を使います。旧データの履歴は各更新前の値なので、最終更新後のパラメータのエネルギーとは異なる場合があります。

## QFIM 固有値の対数分布

通常描画と `--qfim-spectrum-only` は、reset-DPQC と同じ定義で対数分布・対数分散・最小正固有値を作成します。対象は固定の厳密な閾値 `lambda > config_overparam.QFIM_EFFECTIVE_RANK_THRESHOLD`（既定値 `1e-12`）を満たす固有値です。ランク図の `--qfim-rank-threshold` はこの閾値を変更しません。各サンプルで自然対数の分散（`ddof=0`）と最小正固有値を計算し、層ごとの平均±SEM・最小・最大を表示します。閾値を超える固有値がないサンプルでは両指標を未定義（NaN）とし、集計から除きます。

`qfim_log10_histogram_random_points_<keep>.pdf` は、全試行・表示層に共通の等幅 `log10(lambda)` ビンで、試行ごとに `P_l,r(x_j) = n_l,r,j / (n_l,r * Δx)` を計算し、`P̄_l(x_j) = (1/R) Σ_r P_l,r(x_j)` の曲線だけを表示します。横軸は `x = log10(lambda)`、縦軸は平均確率密度 `P̄_l(x)` で、ピーク値では割りません。各試行の密度と平均密度の面積は1です。`R` は保存データの試行数（既定100）を用い、固有値数が異なる試行も等しい重みで平均します。SD帯は表示せず、SDの集計値はNPZに保存します。閾値を超える固有値がない試行では分母が0となるため、その層の平均密度とSDは未定義（NaN）とし、図の凡例にも明示します。ビンは半開区間で、最後の境界を最大値より大きく取ります。

`qfim_log10_histogram_pooled_random_points_<keep>.pdf` は、各層の全保存サンプルから対象固有値を集計した分布です。各固有値を等しく数え、密度を層ごとの最大値で割り、SD帯は付けません。両分布の凡例は図内左上に表示し、`All samples pooled` の文字は表示しません。NPZの `histogram_density` が平均確率密度、`L<l>_histogram_density` が試行ごとの確率密度です。互換用の `histogram_normalized` はピーク規格化値を保持しますが、平均密度図には使いません。

既定では全保存層を表示し、ビン数は50です。`--qfim-spectrum-layers 1,4,8` で両分布の表示層を、`--qfim-spectrum-bins 50` で共通ビン数を指定できます。対数分散と最小正固有値の図には、これらの指定によらず全保存層を使用します。これらの層・ビン指定は通常描画にも適用できます。

出力先は `figs/unitary_pqc/u3_cartan/h_<h>/figures/qfim/spectrum/` です。各 `<keep>`（`keep0123`・`keep01234`）について、上記の分布2図、`qfim_log_variance_random_points_<keep>.pdf`、`qfim_min_positive_random_points_<keep>.pdf`、サンプルごとの値と集計値・ビン・密度を保存した `qfim_spectrum_random_points_<keep>.npz` を作成します。`--qfim-spectrum-only` では、`--qfim-spectrum-results-dir <directory>` で2つのQFIM入力アーカイブを含むディレクトリを、`--qfim-spectrum-figures-dir <directory>` で出力先を変更できます。

## step・層数ごとの平均損失 heatmap

横軸を最適化 step、縦軸を数値としての層数とし、各点で全試行の損失を算術平均した heatmap を作成します。通常描画にも含まれ、保存済み VQE 結果だけで作成するコマンドは次です。

```python
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --loss-heatmap-only
```

横軸は step 0 から最後の保存 step までの線形スケールです。損失 `E` の平均は線形の色目盛、絶対エネルギー誤差 `abs(E - E0)` の平均は対数の色目盛で表示します。色変換より先に平均するため、対数値の平均や幾何平均ではありません。早期停止した試行は停止時点の値を保持して全試行に含め、保存された最終エネルギーも使用します。

出力は `figs/unitary_pqc/u3_cartan/h_<h>/figures/energy/` の `mean_energy_history_heatmap.png`、`mean_energy_error_history_heatmap.png`、`vqe_loss_heatmap_statistics.npz` です。NPZ に集計した平均値を保存します。`--loss-heatmap-only` は他の `--*-only` と同時指定できず、最適化や QFIM・Hessian の再計算は不要です。

## エネルギー誤差の閾値に達するまでの step 数

各 step までに一度でも `abs(E - E0) <= delta` を満たした試行の累積割合（0〜1）を、全層を重ねて描画します。横軸は最適化 step、色は層数です。`E0` は保存された基底エネルギーです。既定の閾値は `1e-2`, `1e-4`, `1e-6` で、それぞれ別の PDF を保存します。通常描画にも含まれ、保存済み VQE 結果だけで作成するコマンドは次です。

```python
!python src/unitary_pqc/unitary_pqc_overparam_visualize.py --h-param 0.1 --convergence-only
```

`--convergence-tolerance 1e-3 --convergence-tolerance 1e-5` のように繰り返し指定すると、指定した閾値に置き換わります。

図は `figs/unitary_pqc/u3_cartan/h_<h>/figures/energy/convergence_attainment_cdf_delta_*.pdf`、初回到達 step と累積割合の配列は `numerical_results/energy/vqe_convergence_time_statistics.npz` に保存します。同時に到達 step の中央値と未到達割合の図も保存します。

初期状態を step 0 とし、初回到達後に再び誤差が増えても到達済みとして数えます。未到達の試行も分母に含め、実停止後の補完値は判定に使いません。新形式では保存された最終エネルギーを最終 step に追加し、旧形式は保存済みの最後の step までを集計します。この閾値は可視化用で、最適化の早期停止条件は変更しません。

## 最適化済み回路の描画

1層分だけ描く場合は `--layers 1` を追加します。描画にはその層の保存済み VQE 結果が必要です。

```python
!python src/unitary_pqc/unitary_pqc_overparam_draw_circuits.py --h-param 0.1 --layers 1
```

出力は `optimized_circuit_L1.png` などです。角度の数値を表示するには `--show-params`、行の折り返しには `--fold 20` などを指定します。回路内部の局所回転は保持され、削除対象だった q4 の層末尾の追加回転は含まれません。

## GPU・WSL と計算設定

デバイス選択は measured_1・DPQC と同じです。`--device auto` では VQE は利用可能な GPU を使用し、QFIM・HS と Hessian は CPU を使用します。`--device cpu` は選択した全工程を CPU に固定し、`--device gpu` は GPU を必須にします。Windows では既存の `.dpqc-gpu-wsl.json` に従って WSL 環境へ引き継ぎます。環境構築は [DPQC の GPU 実行手順](../dpqc/README_gpu.md) を参照してください。

`--device` の省略時は環境変数 `DPQC_DEVICE` が優先されるため、工程別の自動選択には `--device auto` を明示できます。実際のデバイスは起動時の `[DPQC] JAX backend: gpu/cpu` に表示されます。計算精度は float64 / complex128 です。

層数、試行数、最適化ステップ数、乱数シードなどは [config_overparam.py](../common/config_overparam.py) の設定を使用します。`--vqe-batch-size` は学習用、`--analysis-batch-size` は QFIM・HS・Hessian 用です。

```python
!python src/unitary_pqc/unitary_pqc_overparam_compute.py --h-param 0.1 --stage all --device auto --analysis-batch-size 1
```

Python からの `run_unitary_pqc_overparam()` は、CPU の同一プロセス内で学習から解析まで行う互換 API です。GPU 学習と CPU 解析を組み合わせる場合は上記 CLI を使用してください。工程ごとの API は `run_unitary_pqc_vqe_stage()`、`run_unitary_pqc_qfim_stage()`、`run_unitary_pqc_hessian_stage()` です。

## 保存先とモデルの区別

新しい結果の保存先は `figs/unitary_pqc/u3_cartan/h_<h>/` です。

| ディレクトリ | 保存内容 |
| --- | --- |
| `numerical_results/energy/` | VQE のパラメータ・エネルギー履歴など |
| `numerical_results/qng/` | QNG の各層・各試行の QFIM または Gram と最適化履歴、solver別の集計結果 |
| `numerical_results/qfim/` | QFIM のランダム点・最適化経路解析 |
| `numerical_results/hs/` | Hilbert–Schmidt metric の解析 |
| `numerical_results/hessian/` | Hessian の行列と集計結果 |
| `figures/` | 各解析の図 |
| `optimized_circuits/` | 最適化済み回路図 |

この回路のアーカイブは `ansatz="unitary_pqc"`、`num_params_per_layer=60` を持ち、`measurement_outcome` は保存しません。旧12パラメータ版の `figs/unitary_pqc/h_<h>/` と、62パラメータ版の `figs/unitary_pqc_measured_1/u3_cartan/h_<h>/` は別のモデルです。それらのパラメータ・解析結果を新しいモデルの結果として直接読み込むことはできません。新しい60パラメータ回路で学習・解析してください。
