# Reduced-state SLD-QNG: solver と計量キャッシュ

Reset-DPQC と Unitary-PQC は、従来と同じ出力4量子ビット
`(q0,q1,q2,q3)` の密度行列を使います。目的関数は
`E(theta) = Tr[rho(theta) H]`、更新は
`theta_next = theta - learning_rate * direction` です。
SLD-QFIM を `1/4` 倍するなどの規格化変更はありません。

## 設定と実行

`common/config_overparam.py` の新しい初期設定は次のとおりです。
既存の学習率、正則化、共有パラメータバンク、深さ・試行選択は維持します。

```python
QNG_SOLVER = "cached_woodbury"
QNG_METRIC_REFRESH = 20
QNG_METRIC_RANK = None
QNG_HISTORY_MODE = "compact"
QNG_HISTORY_SAMPLE_EVERY = 1000
QNG_STORE_QFIM_HISTORY = None
```

| solver | 計量更新 | 分解・求解 |
| --- | --- | --- |
| `exact` | 毎回 | 従来の密な SLD-QFIM と密行列求解 |
| `woodbury` | 毎回 | Gram 行列、Cholesky、primal/dual の小さい方 |
| `cached_woodbury` | `t = 0, K, 2K, ...` | Gram 行列と Cholesky 分解を再利用 |
| `cached_lowrank` | `t = 0, K, 2K, ...` | 計量更新時に SVD、上位 rank を残して同じ求解 |

`exact` と `woodbury` の更新間隔は常に1です。
`--metric-rank` は `cached_lowrank` 専用で、正の整数を指定します。
`None` は打ち切りなしです（CLI では `--metric-rank none`）。指定 rank が行列サイズを超える場合は上限に丸めます。
低レベル API `run_qng()` の既定値は互換性のため `solver="exact"` のままです。

両方の compute は、`--stage qng`・`--solver`・`--metric-refresh` を省略しても、
既定で近似 QNG（`cached_woodbury`、計量更新間隔20）を選びます。
プロジェクトルートから、次のコマンドだけで設定ファイルの層数・試行数・更新回数を使って実行できます。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py
python src/unitary_pqc/unitary_pqc_overparam_compute.py
```

層数などを変更する場合も QNG や solver の明示は不要です。solver を切り替える場合だけ指定します。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --device cpu --layers 1 2 5 --num-runs 3 --steps 100 --parameter-seed 0
python src/unitary_pqc/unitary_pqc_overparam_compute.py --device cpu --layers 1 2 5 --num-runs 3 --steps 100 --parameter-seed 0

python src/dpqc/DPQC_overparam_reset_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver exact
python src/unitary_pqc/unitary_pqc_overparam_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver woodbury
python src/dpqc/DPQC_overparam_reset_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver cached_lowrank --metric-rank 64
```

各 `*_qng.py` でも同じ QNG オプションが使えます。
GPU と Windows/WSL の振り分けは既存の `--device` 処理を使います。
JAX の状態・微分計算は選択したデバイス上、スペクトル計算・SVD・Cholesky・求解は
ホスト CPU の float64/complex128 です。GPU 動作の検証は別途必要です。

## Gram 行列と求解

`rho = U diag(p) U†`、`D_i = U† (partial_i rho) U` に対して、実数行列 `A` の
列をパラメータ方向、行を以下の成分として構成します。

- 対角: `Re(D_i[a,a]) / sqrt(p[a])`
- `a < b` の実部: `2 Re(D_i[a,b]) / sqrt(p[a] + p[b])`
- `a < b` の虚部: `2 Im(D_i[a,b]) / sqrt(p[a] + p[b])`

`A.T @ A = F` です。除外条件は従来と同じ
`p[a] + p[b] <= tau_rho` で、対角では `2*p[a] <= tau_rho` です。
除外成分はゼロ行として残すため、形状は `d**2 × P` で一定です。
`d` は密度行列から決めます。4量子ビットなら256行で、正規化状態の接空間の
次元から QFIM の厳密なランクは最大255です。

JAX の JVP をチャンク化して密度行列微分を作り、ホストでベクトル化した
スペクトル変換を行います。計量構築に `P × P` の単位行列は必要ありません。
密度行列の小さな負の固有値は既存許容誤差内のみゼロにし、それを超える場合は
エラーにします。密度行列の閾値と SVD の打ち切り rank は別の設定です。

`P > A.shape[0]` なら Woodbury 恒等式により

```text
B = A @ A.T + regularization * I
direction = (gradient - A.T @ solve(B, A @ gradient)) / regularization
```

を計算します。逆行列は作らず、`B` の Cholesky と三角求解を使います。
`P <= A.shape[0]` なら小さい primal 系 `A.T @ A + regularization*I` を
Cholesky 分解します。したがって浅い回路では密な `P × P` 行列を使うことがあります。
深さ5では `P=300 > 256` となり、打ち切りなしでも dual 系を使います。

解の残差は `A.T @ (A @ direction) + regularization*direction - gradient`
で検査し、必要に応じて反復補正します。キャッシュ中の残差はキャッシュ計量に対する
求解精度です。現在の新しい QFIM に対する近似誤差とは異なります。

## キャッシュと低ランク近似

各試行の開始時にキャッシュを空にし、初回と `K=metric_refresh` ステップごとに
その時点の `theta` から `A` と分解結果を作ります。他のステップではそれらを再利用し、
現在の `theta` のエネルギーと勾配だけを JAX の逆モード自動微分で計算します。
ただし既存の固有値履歴と状態の健全性検査を保つため、現在の `rho` の小さな
`d × d` 固有値分解は再利用ステップでも行います。省略するのは計量構築とその分解です。
深さ・試行をまたいだ計量キャッシュの共有はありません。コンパイル済み evaluator は
同じ深さの複数試行で再利用できます。

低ランクの場合、更新時だけ `A = U Sigma V.T` を計算し、
`A_r = Sigma_r V_r.T` に置き換えます。現在は完全 SVD の結果を打ち切るため、
SVD 自体が高速化されるわけではありません。rank と更新間隔を小さく/大きくするほど
必ず収束が良くなるとは限りません。打ち切りなしの Woodbury は同じ線形方程式の
等価な求解ですが、古い計量の再利用と SVD 打ち切りは近似です。
`metric_retained_ranks` は保持した特異値のスロット数（SVD なしでは `min(A.shape)`）で、
数値的に非ゼロな QFIM 固有値の個数ではありません。ゼロの特異値も残り得ます。
この更新処理には新しい「数値ランク判定の閾値」を導入していません。

既存の QNG と同様に正の正則化・学習率を使い、角度 wrapping、更新量 clipping、
新しい早期停止条件は追加していません。指定された `steps` 回の更新を実行します。
VQE/Adam 側の早期停止設定には変更しません。

## 保存形式と計測値

既定の exact 保存先は従来どおりです。高速 solver はその QNG ディレクトリの
`<solver>_refresh_<K>_rank_<full|r>/` 以下に保存し、設定の異なる結果を分離します。
明示的な `--output` は尊重し、同じファイルに異なる solver 設定を書き込もうとすると
エラーにします。

既定の `QNG_HISTORY_MODE="compact"` は、全stepのエネルギーと小さな診断値、
初期・最終・1000 stepごとのパラメータを保存します。保存stepは `theta_history_steps` で
明示します。行列・勾配・更新方向の履歴は蓄積しません。summaryは層ごとの平均・標準偏差と
個別試行へのパスを保存し、全試行の曲線を重複保持しません。詳しくは
[軽量保存の説明](README_result_storage.md) を参照してください。

`--history-mode full` と `QNG_STORE_QFIM_HISTORY=None` では exact は従来の `qfim_history`、高速 solver は
更新時の `gram_history` と `metric_update_steps`、各ステップの `metric_source_steps`
を保存します。高速 solver の `gram_history` は、低ランク時には打ち切り後の実効計量です。
`qfim_history` を要求する既存の解析には `--history-mode full --store-qfim-history` を指定できますが、
この設定では `steps × P × P` のメモリと保存領域が必要になります。

新しい履歴には勾配、計量構築、分解、求解、ステップ別の秒数、経過時間、残差が含まれます。
exact と高速 solver の計量更新ステップでは密度微分から勾配も計算するため、その共通微分計算は
`metric_seconds_history` 側に計上し、`gradient_seconds_history` には勾配の縮約だけを
計上します。キャッシュを再利用するステップでは現在の `theta` で逆モード微分を実行し、
その時間を勾配時間に計上します。計量更新時に同じ回路の勾配を重複計算することはありません。
単純に各ステップの「勾配時間」を同種のカーネルとして
比較しないでください。exact の密行列分解時間は `solve_seconds_history` に含まれ、
高速 solver の分解時間（任意の SVD を含む）は `factorization_seconds_history` です。

`compile_seconds` は JAX lowering/compile の時間、`warmup_seconds` はコンパイル後の
同期実行時間です。定常最適化時間とは分けて記録します。
`metric_cache_bytes_peak` はキャッシュを構成する NumPy 配列の `nbytes`、
`history_bytes` は保持する履歴配列の `nbytes` です。プロセス全体のピークメモリではありません。

## 再現可能なベンチマーク

`common/tools/benchmark_qng.py` は実際の両回路、共通パラメータバンク、同じ Hamiltonian
を使い、solver ごとに独立した CPU プロセスで測定します。

```powershell
# 初回確認: 全7種類、両回路、深さ1。21更新なので refresh=20 の再構築も含む。
python src/common/tools/benchmark_qng.py --layers 1 --steps 21 --repeats 1 --include-adam --output output/qng_benchmark/depth1

# 深さ5: P=300 の dual 求解と rank=64/128 を比較。
python src/common/tools/benchmark_qng.py --layers 5 --steps 60 --repeats 3 --output output/qng_benchmark/depth5

# 収束を確認する長い実験。学習率・正則化・目標誤差は別途調整できる。
python src/common/tools/benchmark_qng.py --layers 2 5 --steps 200 --repeats 3 --target-error 0.01 --include-adam --output output/qng_benchmark/convergence
```

最初に最大2更新の cold run を行い、コンパイル時間とウォームアップ時間を分離します。
この cold run の時間には、プロセス起動・モジュール import・回路/Hamiltonian の準備は含みません。
その後、同じ初期値からキャッシュを空にして定常 run を繰り返します。
BLAS は既定で1スレッド (`--blas-threads`) です。JAX 側のスレッド数を1にする設定では
ありません。比較環境では他の重い計算を止めてください。

各 `repeat_<n>.npz` にエネルギー誤差と時間の曲線、パラメータ、方向、詳細履歴を保存し、
全体の `summary.json` に秒数、更新回数、目標誤差への到達時間、有限性、残差、
初期値/Hamiltonian の SHA-256 を保存します。Matplotlib があれば PNG の収束図も作ります。
目標誤差に到達していない場合、到達時間は `null` です。

各 solver の最終 repeat の初回から最終更新まで等間隔の5点（`--direction-checks` で変更可能）で、
その solver 自身の `theta` における新しい exact QFIM を再計算し、方向の相対誤差を調べます。
これらの検証・ファイル保存・作図は最適化時間とメモリ測定の外です。
キャッシュ方式の方向誤差には古い計量を使う影響と低ランク打ち切りの影響が含まれます。
検証点は `validation_indices` に記録します。更新間隔と検証点が一致して再構築直後ばかり
評価しないよう、`--direction-checks` を調整できます。保存済みの測定を変えずに点を増やすには
`python src/common/tools/benchmark_qng.py --recheck-directions output/qng_benchmark/depth1 --direction-checks 5`
を使います。

psutil があれば5 ms 間隔でプロセスの RSS をサンプリングし、cold run と定常 run を
別々に記録します。RSS には JAX 実行コード、ランタイム、保持済みメモリ領域も含み、
5 ms 未満のピークを取り逃がす場合があります。NumPy 配列の容量や GPU メモリとは
区別してください。既定の履歴保存は運用時と同じで、exact は密な QFIM 履歴、
高速 solver は計量更新時の Gram 履歴です。このため既定のメモリ比較には保存方式の違いも
含まれます。`--no-dense-history` は全 solver で密な QFIM 履歴を無効にし、
`--dense-history` は全 solver で密な QFIM 履歴を保存します。
ベンチマーク summary の `history_bytes` は optimizer が返した履歴の容量で、
保存時に付け加える誤差曲線・初期値・Hamiltonian の容量は含みません。

`--include-adam` は Optax があれば既存の `build_dpqc_vqe_optimizer("adam", ...)`
を使います。ベンチマーク共通の単一試行ホストループで実行し、実運用 VQE のバッチ処理や
早期停止の throughput を測るものではありません。Adam の既定学習率は既存設定と同じ
`0.001` (`--adam-learning-rate`)、QNG は `0.01` であり、学習率の最適化比較ではありません。
Optax がなければ、その理由を summary に明記してスキップします。

短い実験は動作と局所的な速度の確認用です。初期値や深さによる差、SVD の追加コスト、
キャッシュに起因する収束の変化、コンパイル時間を含む総時間を踏まえて判断してください。

## 実測結果（2026-10-20、CPU）

Windows 11、Intel64 Family 6 Model 151、Python 3.12.3、JAX 0.5.3、NumPy 2.1.3、
BLAS 1スレッドで測定しました。全て seed=0、trial=1、`h=0.1`、
`learning_rate=0.01`、`regularization=0.001`、`tau_rho=1e-12`、JVP chunk=8 です。
履歴保存は既定の運用設定、各条件1 repeat、各条件の前に独立プロセス内で2更新の
ウォームアップを行いました。1回の測定なので時間差の統計的な有意性は評価していません。
同じ深さの全 solver・両回路で、初期パラメータと Hamiltonian の SHA-256 が一致しました。

測定は深さ1で全7種類・21更新、深さ2で全7種類・5更新、深さ5で
exact / woodbury / cached20 / lowrank64 / lowrank128・5更新、合計38条件です。
全て有限値で完了しました。目標エネルギー誤差0.01に到達した条件はなく、
到達時間は全て `null` です。Optax が未インストールのため Adam 実測はスキップしました。
以下は定常更新時間と初回コンパイルを分けた結果です。

### 深さ1（P=60、21更新）

| 回路 | mode | compile (s) | warmup (ms) | 定常 ms/更新 | 最終絶対エネルギー誤差 | 計量更新数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reset | exact | 6.136 | 3.6 | 4.020 | 4.198206 | 21 |
| Reset | woodbury | 6.205 | 3.6 | 4.614 | 4.198206 | 21 |
| Reset | cached10 | 12.034 | 4.4 | 1.515 | 3.505502 | 3 |
| Reset | cached20 | 10.418 | 4.1 | 1.248 | 4.833722 | 2 |
| Reset | cached50 | 11.566 | 4.5 | 1.044 | 4.212123 | 1 |
| Reset | lowrank64 | 11.833 | 4.5 | 1.171 | 4.671032 | 2 |
| Reset | lowrank128 | 10.960 | 4.6 | 1.300 | 4.671032 | 2 |
| Unitary | exact | 5.095 | 2.9 | 3.784 | 4.198206 | 21 |
| Unitary | woodbury | 6.404 | 2.8 | 3.903 | 4.198206 | 21 |
| Unitary | cached10 | 8.941 | 3.5 | 1.213 | 3.472038 | 3 |
| Unitary | cached20 | 10.272 | 3.3 | 1.231 | 5.133864 | 2 |
| Unitary | cached50 | 10.670 | 3.9 | 1.081 | 4.492540 | 1 |
| Unitary | lowrank64 | 8.683 | 3.7 | 1.263 | 5.136321 | 2 |
| Unitary | lowrank128 | 9.459 | 3.6 | 1.353 | 5.136321 | 2 |

この深さでは rank=64/128 は60に丸められ、特異値の打ち切りはありません。
それでも長いキャッシュ区間では丸め誤差が増幅され、SVD を介さない場合と異なる軌道に
なることがありました。例えば Reset の cached20 と lowrank64 の最初の方向差は相対
`5.29e-13`、パラメータ差は step1 で `3.46e-14`、step10 で `1.12e-7`、
step15 で `0.00482`、step19 で `14.85` でした。これはこの設定のキャッシュ更新の
感度を示しており、打ち切り誤差を測ったものではありません。

cached20 は定常更新を約3倍速くしましたが、最終誤差は両回路で exact より大きくなりました。
21更新では refresh=50 の2回目の更新は含みません。収束の優劣や適切な更新間隔を
決めるには、より長い run と複数初期値が必要です。

### 深さ5（P=300、5更新）

`metric_solve_spaces` を確認し、全高速 solver が dual 系を使うことを確認しました。

| 回路 | mode | compile (s) | warmup (ms) | 定常 ms/更新 | 定常最適化全体 (s) | 最終絶対エネルギー誤差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reset | exact | 8.004 | 65.6 | 77.014 | 0.3865 | 5.076272 |
| Reset | woodbury | 6.960 | 64.9 | 72.229 | 0.3626 | 5.076272 |
| Reset | cached20 | 15.192 | 65.5 | 16.965 | 0.0859 | 4.582854 |
| Reset | lowrank64 | 14.349 | 63.6 | 19.957 | 0.1006 | 4.461731 |
| Reset | lowrank128 | 14.373 | 67.3 | 19.426 | 0.0981 | 4.606886 |
| Unitary | exact | 6.460 | 32.2 | 49.904 | 0.2510 | 5.136275 |
| Unitary | woodbury | 5.482 | 29.2 | 39.933 | 0.2009 | 5.136275 |
| Unitary | cached20 | 11.972 | 34.4 | 9.043 | 0.0463 | 4.795150 |
| Unitary | lowrank64 | 13.463 | 36.0 | 13.525 | 0.0686 | 4.795150 |
| Unitary | lowrank128 | 12.020 | 37.0 | 12.145 | 0.0617 | 4.795150 |

5更新の計量更新数は exact/woodbury が5、cached/lowrank が1です。
この短い実験では cached20 の定常更新は Reset 約4.5倍、Unitary 約5.5倍速くなりましたが、
追加の逆モード微分コンパイル時間が計算時間の節約より大きいため、
単一の短い cold run の総時間が速くなったとは言えません。
同一深さの複数試行ではコンパイル済み evaluator を再利用します。

以下は5更新全体の計算内訳です（ms）。exact の分解は求解欄に含まれます。
更新時と再利用時で勾配時間の内容が異なる点は上記の計時定義を参照してください。

| 回路 | mode | 勾配 | 計量構築 | 分解/SVD | 求解 | 計量更新1回（構築+別計測の分解） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reset | exact | 0.98 | 374.24 | — | 9.27 | 74.85 |
| Reset | woodbury | 1.05 | 346.89 | 11.10 | 1.66 | 71.60 |
| Reset | cached20 | 7.94 | 72.49 | 2.39 | 1.66 | 74.88 |
| Reset | lowrank64 | 7.05 | 71.29 | 20.38 | 0.82 | 91.67 |
| Reset | lowrank128 | 7.57 | 71.66 | 16.71 | 0.95 | 88.37 |
| Unitary | exact | 1.09 | 237.06 | — | 10.67 | 47.41 |
| Unitary | woodbury | 1.12 | 186.91 | 9.97 | 1.39 | 39.37 |
| Unitary | cached20 | 7.55 | 34.40 | 1.88 | 1.17 | 36.28 |
| Unitary | lowrank64 | 7.40 | 38.81 | 20.38 | 0.81 | 59.20 |
| Unitary | lowrank128 | 7.42 | 36.91 | 15.23 | 0.93 | 52.14 |

この条件では低ランク SVD の追加コストがあり、cached20 より速くなりませんでした。
深さ2でも全7種類が成功し、exact → cached20 の定常時間は
Reset `13.767 → 3.474 ms/更新`、Unitary `9.230 → 2.930 ms/更新` でした。
最終誤差はそれぞれ `4.686735 → 4.180649`、`4.599001 → 5.367435` であり、
速度差だけで収束を評価することはできません。

### メモリと方向誤差

深さ5の配列容量は両回路で同じでした。RSS は各独立プロセスの定常 run での
サンプリング最大値で、追加検証は含みません。

| mode | 計量キャッシュ (KiB) | optimizer 履歴 (KiB) | Reset RSS (MiB) | Unitary RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| exact | 1406.25 | 3554.40 | 375.59 | 357.17 |
| woodbury | 1112.00 | 3038.73 | 369.47 | 339.21 |
| cached20 | 1112.00 | 638.70 | 473.81 | 439.76 |
| lowrank64 | 184.00 | 188.70 | 476.22 | 429.01 |
| lowrank128 | 430.00 | 338.70 | 475.98 | 434.41 |

キャッシュ/履歴の配列容量は小さくなっても、追加の JAX 実行コード等を保持する
キャッシュ方式の RSS は今回増加しました。プロセス全体のメモリ削減とは言えません。
また浅い回路では `d**2 > P` のため、毎回の Gram 履歴は密な F 履歴より大きくなります。
深さ1の woodbury 履歴は2554.73 KiB、exact は625.52 KiB でした。

全深さ・両回路で、woodbury と現在点の exact の方向の相対差は検証点で最大
`2.63e-12`、両者のエネルギー履歴の最大絶対差は `3.60e-14` でした。
全38条件で、実際に使用した計量に対する求解の相対残差は最大 `5.68e-12` でした。
NaN/Inf はありませんでした。

古い計量や打ち切り計量に対する小さい残差は、新しい exact 計量への一致を保証しません。
例えば Reset 深さ5の初回方向の相対差は rank64 で `26.3`、rank128 で `0.00186` でした。
Unitary 深さ5の cached20 は再利用ステップで相対差が最大 `2.23e3` となりました。
深さ1は測定後に検証点を `[0,5,10,15,20]` に追加し、cached10 の再利用ステップでも
相対差約 `1.02e3` を確認しました。元の時間・メモリ測定値は変更していません。
この設定で近似方向や長期収束の精度を保証する結果ではありません。

ローカルに生成した詳細 JSON・NPZ・収束 PNG は以下です（Git の対象外）。

- [深さ1の測定結果](../../../output/qng_benchmark/depth1/summary.json)
- [深さ2の測定結果](../../../output/qng_benchmark/depth2/summary.json)
- [深さ5の測定結果](../../../output/qng_benchmark/depth5/summary.json)

## テスト

2026-10-20 のローカル CPU 検証で既存・追加の全183テストが成功し、最終的な
計量更新時の勾配再利用を反映した関連74テストも再実行して成功しました。
実 Gram と従来 SLD-QFIM、primal/dual と密求解、`refresh=1` の履歴、
`refresh=20` の更新回数、低ランクの上限・PSD、純粋状態に近い密度行列、
両方の実回路、CLI 転送、保存形式・上書き防止を検証しています。
さらに両方の `*_compute.py` を Windows CPU で実際に起動し、各2更新が成功しました。
Reset の cached20 は計量更新1回・Gram 履歴 `(1,256,60)`、
Unitary の cached_lowrank/rank32 と `--store-qfim-history` は
Gram 履歴 `(1,32,60)`・密な履歴 `(2,60,60)` を保存しました。
両起動処理の初期パラメータ一致、有限な方向、履歴容量の整合性も確認しました。

```powershell
python -m pytest src/tests -q
```

## 変更ファイル

| ファイル（`src/` 以下） | 変更内容 |
| --- | --- |
| `common/numerics/qng.py` | 実 Gram、primal/dual 求解、SVD、試行内キャッシュ、計時・残差・履歴復元 |
| `common/config_overparam.py` | solver・更新間隔・rank・履歴保存の初期設定 |
| `common/runtime/qng_cli.py` | 新 CLI オプションの検証と子プロセスへの転送 |
| `common/runtime/qng_stage.py` | 各試行への設定適用、solver ごとの出力分離、メタデータ保存 |
| `dpqc/DPQC_overparam_reset_compute.py` | 起動スクリプトの solver 利用例 |
| `unitary_pqc/unitary_pqc_overparam_compute.py` | 起動スクリプトの solver 利用例 |
| `common/tools/benchmark_qng.py` | 実回路の再現可能な時間・メモリ・収束・方向誤差比較 |
| `tests/test_qng_fast.py` | Gram/求解の一致、キャッシュ、rank、境界条件、両実回路の検証 |
| `tests/test_qng_fast_stage.py` | CLI 転送、出力分離、保存形式の検証 |
| `tests/test_qng_stage.py` | 従来 exact 互換性の明示的な検証 |
| `tests/test_qng_sweep.py` | 従来 exact sweep 互換性の明示的な検証 |
| `tests/test_qng_audit_regressions.py` | 従来 exact 監査テストの solver 指定 |
| `common/docs/README_qng_solvers.md` | 本説明書・検証報告 |
| `common/README.md` | 本説明書へのリンク |
| `dpqc/README_reset_workflow.md` | QNG 設定・出力・履歴の説明更新 |
| `unitary_pqc/README_workflow.md` | QNG 設定・出力・履歴の説明更新 |

回路構造、Hamiltonian、パラメータ初期化・共有バンク、既存 Adam/VQE の実装には
変更を加えていません。従来の密な QNG は `solver="exact"` で引き続き利用できます。
