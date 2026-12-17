# 共通パラメータ点

各層数 `L`・試行IDについて、Unitary-PQC と Reset-DPQC は VQE の初期値を
同じパラメータバンクから読み込みます。ランダム点の QFIM も
その試行の VQE 初期値と完全に同じパラメータで評価します。
比較の対応は層数・試行IDで決まり、異なる `h` の結果を読み込んで揃える処理はありません。

## 実行

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --stage all --parameter-seed 42
python src/unitary_pqc/unitary_pqc_overparam_compute.py --stage all --parameter-seed 42
```

各 `*_vqe.py`、`*_qfim.py` を別々に実行しても、同じシードなら
同じ点を読み込みます。`--seed-base` は `--parameter-seed` の別名です。
省略時は `config_overparam.py` の `PARAMETER_SEED`（初期設定は `0`）を使います。
`0` も固定シードです。論文の初期値とランダム点を再現するには、
`implement.ipynb` と同じく両回路・全磁場で `--parameter-seed 42` を指定します。
従来の `VQE_SEED_BASE`、`QFIM_SAMPLE_SEED_BASE`、
`UNITARY_PQC_QFIM_SAMPLE_SEED_BASE` は、両回路の初期点には使いません。

`*_compute.py` で `--stage` を省略すると解析のみを実行します。
論文の Adam による最適化のみを実行するときは `--stage vqe` を指定します。

## 生成と保存

既定の保存先は、作業ディレクトリによらずプロジェクト直下の
`figs/shared_parameters/u3_cartan/seed_<seed>/` です。
両回路の VQE・QFIM で共有します。
`h` は生成規則に含まれないため、同じシード・層数・試行IDなら `h` を変えても同じ点です。
別の保存先には `--parameter-bank-dir <directory>` を指定できます。
指定したディレクトリに異なるシード・パラメータ数・生成規則のバンクがある場合は
エラーにし、既存値を上書きしません。

- 試行IDは `1, 2, ..., X`、層番号も `1` から始まります。
- 各 `(seed, trial_id, layer)` に独立した乱数系列を割り当てます。
  具体的には `SeedSequence(seed, spawn_key=(1, trial_id, layer))` と
  `PCG64` を使用し、各層の60個の角度を `uniform(-pi, pi)`、`float64` で生成します。
- 深さ `L` の配列は、第1層から第 `L` 層までを層順に連結したものです。
  深さを飛ばした場合も、途中の層を含む必要な未生成ブロックだけを生成します。
  例えば同じ試行の深さ2の初期値は、深さ5の初期値の先頭120個と一致します。
  各深さはこの共通初期値から独立に最適化し、浅い回路の最適化済み値を引き継ぎません。
- 生成済みブロックは `trial_<trial_id>/layer_<layer>.npz` から読み込みます。
  各ファイルに角度、試行ID、層番号、シード、生成規則、バンクID、チェックサムを保存します。
  `manifest.json` に保存形式と共通の生成規則を記録します。
- ファイルは完成後に原子的に公開し、既存ファイルを置き換えません。
  試行数・最大深さ・実行順序・バッチサイズは乱数系列に入りません。

試行数は既存の `NUM_RUNS`（VQE）と `NUM_QFIM_SAMPLES`（解析）で指定します。
両者を `X` に揃えると、全ての処理で `X` 試行が対応します。
数が異なる場合も、共通する試行IDのパラメータは一致します。
層スケジュールが異なる場合は、両方に含まれる層数で対応します。

各結果アーカイブにも `trial_ids`、`parameter_seed`、`parameter_generation_rule`、
`parameter_bank_id`、`parameter_bank_dir` などの出自情報を保存します。
VQE には `L<L>_theta_initial`、ランダム点の QFIM には `L<L>_theta` を保存します。
`plot_random_point_gradients.py` は QFIM に保存された角度をそのまま使います。
勾配分布と勾配射影の NPZ を新たに作成するときは、元の QFIM に記録された
シード、生成規則、バンク ID も引き継ぎます。記録がない項目は省略します。
旧方式で作成済みの結果は自動変換しません。新しい対応関係で比較する結果は、
同じシードで VQE・QFIM を再計算してください。

## Python からの読み込み・確認

プロジェクト直下から、次のように利用できます。

```python
import numpy as np
from src.common.runtime.shared_parameters import ParameterBank

bank = ParameterBank(seed=42)
theta_2 = bank.get(2, num_trials=3)
theta_5 = bank.get(5, num_trials=6)
np.testing.assert_array_equal(theta_2, theta_5[:3, :120])

# 試行を任意の順序・バッチで取得しても値は同じです。
batch = bank.get(5, trial_ids=[6, 2])
np.testing.assert_array_equal(batch, theta_5[[5, 1]])
bank.verify(batch, 5, trial_ids=[6, 2])
```

最適化開始後は全ての学習対象パラメータを通常どおり更新します。
最適化経路上の QFIM は、保存された各時点のパラメータで評価します。
共通初期値に置き換える処理はありません。
追加層の角度もランダムなので、異なる深さで初期出力状態が一致するとは限りません。
