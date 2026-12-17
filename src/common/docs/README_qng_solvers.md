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
| `diagonal` (`QNG` / `qng`) | 毎回 | SLD-QFIM の対角だけを直接計算し、要素ごとに除算 |
| `woodbury` | 毎回 | Gram 行列、Cholesky、primal/dual の小さい方 |
| `cached_woodbury` | `t = 0, K, 2K, ...` | Gram 行列と Cholesky 分解を再利用 |
| `cached_lowrank` | `t = 0, K, 2K, ...` | 計量更新時に SVD、上位 rank を残して同じ求解 |

`exact`、`woodbury`、`diagonal` の更新間隔は常に1です。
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
python src/dpqc/DPQC_overparam_reset_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver QNG
python src/unitary_pqc/unitary_pqc_overparam_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver diagonal
python src/unitary_pqc/unitary_pqc_overparam_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver woodbury
python src/dpqc/DPQC_overparam_reset_compute.py --device cpu --layers 5 --trial-id 1 --steps 100 --solver cached_lowrank --metric-rank 64
```

各 `*_qng.py` でも同じ QNG オプションが使えます。
GPU と Windows/WSL の振り分けは既存の `--device` 処理を使います。
JAX の状態・微分計算は選択したデバイス上、密度行列の固有分解・SVD・Cholesky・求解は
ホスト CPU の float64/complex128 です。diagonal の基底変換・縮約は JAX のデバイス上で行います。
GPU 動作の検証は別途必要です。

## 対角 QNG

`--solver diagonal`（別名 `--solver QNG` / `--solver qng`）では、従来と同じ
`rho = U diag(p) U†` の固有分解・固有値和の閾値を使い、
`D_i = U† (partial_i rho) U` から次の対角成分を直接縮約します。

```text
F_ii = sum_{a,b: p[a]+p[b] > tau_rho} 2*abs(D_i[a,b])**2/(p[a]+p[b])
direction_i = gradient_i / (F_ii + regularization)
theta_next_i = theta_i - learning_rate * direction_i
```

完全 QFIM を作ってから対角を抜き出す処理はありません。JVP は `--jvp-chunk` 個ずつ
対角と勾配に縮約し、全パラメータの密度微分・Gram 因子・パラメータ間の非対角成分を
保持しません。計量ベクトルは float64 の `8*P` bytes（完全 QFIM は `8*P**2` bytes）です。
回路、角度の順序・初期値、エネルギー、学習率、正則化、既定 solver は変えません。
勾配の前処理は対角近似になるため、完全 QFIM の QNG とは更新方向・学習曲線が異なります。

NPZ の既存キー・配列形式を維持し、solver は別名も含め `diagonal` として記録します。
保存先は既存の規則に従い `diagonal_refresh_1_rank_full/` です。
既定の compact モードでは計量履歴を蓄積しません。`--history-mode full` を明示すると、
互換性のため `qfim_history` に `diag(F_ii)` を従来と同じ `(steps,P,P)` 形状で保存します。
これは対角値からゼロ埋めするだけで、非対角 QFIM は計算しませんが、履歴のメモリは二乗で増えます。
行列履歴を避ける場合は compact または `--history-mode full --no-store-qfim-history` を使います。

以下は開発時に確認した数値一致と性能の記録です。
同一角度での完全 QFIM の対角との差を確認し、JIT のコンパイル・初回実行を除いた
同期済み実行時間を計測しました。
メモリ比較の配列サイズはプロセス全体のピーク RSS や JAX の作業領域を表すものではありません。

Windows CPU / JAX 0.5.3 / float64・complex128、seed=0、trial=1、h=0.1 の計測例では、
両回路の L=1,2,5,10,16（10条件）で最大対角誤差は `1.67e-15` でした。
16層・960パラメータの評価＋更新の中央値（7回）は次のとおりです。

| 回路 | 完全 QFIM | 対角 QFIM | 速度比 |
| --- | ---: | ---: | ---: |
| Reset-DPQC | 222.898 ms | 174.551 ms | 1.28倍 |
| Unitary-PQC | 197.104 ms | 148.355 ms | 1.33倍 |

計量出力配列は両回路とも `7,372,800 → 7,680 bytes`（1/960）です。
浅い1層の評価＋更新は約1.00〜1.02倍で、速度向上は回路の深さや実行環境に依存します。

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

`--history-mode full` と `QNG_STORE_QFIM_HISTORY=None` では exact/diagonal は `qfim_history`、Gram solver は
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
