# Reset-DPQCのGPU実行

学習は搭載されているNVIDIA GeForce RTX 3080（10GB）、QFIM・Hessian解析はCPUで実行するのが既定の動作です。どちらもWSL2の`Ubuntu-24.04`内の同じJAX環境を使用します。このPCでは専用環境の作成と、GPU上のfloat64演算の確認が完了しています。以下はプロジェクトのルートで実行してください。

## 学習と解析

学習を実行する場合は、`--stage vqe`を明示します。回路の評価、勾配計算、パラメータ更新をJAXの`jit`でコンパイルし、選択したデバイス上で実行します。早期停止が有効な場合も`vmap`で試行を並列に計算します。各判定時点で停止した試行を除き、次の区間では継続中の試行だけを計算します。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --stage vqe --h-param 0.1
```

ランダム点のQFIM・Hessianを計算する場合は、次を実行します。**既定の`--stage analysis`は学習を実行しません。** ランダム点の解析には学習結果自体も不要です。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --h-param 0.1
```

学習から解析まで実行する場合だけ`--stage all`を指定します。`--device`を省略すれば学習だけGPU、後続のQFIM・HessianはCPUになります。各工程を別プロセスで順に実行するため、学習プロセス終了時にGPUメモリが解放されます。専用ファイルを直接実行する場合も同じ既定値です。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --stage all --h-param 0.1
```

| 処理 | Reset-DPQC |
| --- | --- |
| 学習 | `DPQC_overparam_reset_vqe.py` |
| QFIM | `DPQC_overparam_reset_qfim.py` |
| Hessian | `DPQC_overparam_reset_hessian.py` |
| 工程の選択 | `DPQC_overparam_reset_compute.py` |

## デバイスの選択

| 指定 | このPCの設定での動作 |
| --- | --- |
| `--device auto`（既定） | 設定済みWSL環境で学習はGPU、QFIM・HessianはCPU |
| `--device gpu` | 選択したすべての工程でGPUを必須とし、使用できなければ計算開始前にエラー |
| `--device cpu` | 選択したすべての工程を同じWSL環境のCPUで実行 |

実行時の`[DPQC] JAX backend: ...; devices: ...`に、実際に選択されたデバイスが表示されます。`gpu`を明示した処理がCPUに切り替わることはありません。

`--device`を省略したときは環境変数`DPQC_DEVICE`も利用できます。`DPQC_DEVICE=gpu`が設定されている場合は解析もGPUになるため、工程ごとの自動選択を使うには変数を削除するか`--device auto`を明示してください。WSL/Linux上の学習の`auto`はJAXが選ぶ既定デバイスと外部のJAXプラットフォーム設定に従います。解析の`auto`はCPUを指定します。

CPU解析ではCUDAカーネルを生成しないため、QFIM・HessianでのGPU共有メモリ上限やVRAM不足によるエラーを避けられます。解析時間はCPU性能に依存し、計算規模が大きい場合のシステムRAM不足まで防ぐ設定ではありません。

WindowsのPythonを直接使用する場合は、PowerShellで次のようにWSLへの引き継ぎを無効にできます。そのPython環境には数値計算の依存パッケージが必要です。

```powershell
$env:DPQC_USE_WSL = "0"
python src/dpqc/DPQC_overparam_reset_compute.py --stage hessian --h-param 0.1 --device cpu
Remove-Item Env:DPQC_USE_WSL
```

## 数値精度・バッチ・保存先

WSLのGPU実行では、CUDA Graphs（XLA command buffer）を既定で無効にします。
2026-10-06に、このPCのRTX 3080・JAX 0.5.3で、h=0.9・L=1・100試行・
最大10,000 stepの早期停止付き最適化が、CUDAドライバ内のSIGSEGVで中断する
ことを再現しました。回避設定はJAXの読み込み前に
`--xla_gpu_enable_command_buffer=`を追加します。これはGPUへの命令の発行方法を
変更する設定で、h、100試行、最大10,000更新、停止条件、数値精度は維持します。
実行時は`[DPQC] CUDA Graphs: disabled`と表示します。CUDA Graphsの無効化方法は
[NVIDIAのXLA設定](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md)
に説明されています。実行時間はCUDA Graphs有効時と異なる場合があります。

修正後、h=0.9のL=1・L=16を、それぞれ100試行・最大10,000更新・既定の
早期停止条件でGPU検証しました。L=1は46試行が早期停止、54試行が10,000更新に
到達し、L=16は1試行が早期停止、99試行が10,000更新に到達しました。
全出力は有限値でした。所要時間はそれぞれ約205秒・744秒です。
検証結果は`tmp/cuda_crash_validation/validation_summary.json`に保存しています。
検証は通常の学習アーカイブを更新せず、全13層の学習の再実行とは区別します。

ネイティブLinuxの既定値は変更しません。利用者が明示したcommand-bufferの
`XLA_FLAGS`を優先します。ドライバ修正後にWSLでCUDA Graphsを再度使う場合は
`DPQC_CUDA_GRAPHS=1`で既定の回避設定を外せます。WindowsからWSLへは両方の
環境変数を引き継ぎます。異常終了時はステージ、h、デバイスと終了コードを表示し、
SIGSEGVではPythonの実行箇所も出力します。

実数はfloat64、複素数はcomplex128を維持しています。回路、初期パラメータの乱数キー、学習率、最適化手法などは既存の`src/common/config_overparam.py`に従います。GPUの選択によってAdam以外の設定をAdamへ変更することはありません。CPUとGPUでは浮動小数点演算の順序による小さな差が生じるため、比較には許容誤差を用います。

`--vqe-batch-size`は同時に計算する試行数の上限です。早期停止が有効な場合は、既定では200 stepごとに各試行の停止条件を個別に判定し、停止した試行をバッチから除きます。各試行の最適化状態は独立して保持します。途中で別の試行を補充せず、全試行が終了してから次のバッチを開始します。末尾のバッチも実際の残り試行数だけ実行します。早期停止を無効にした場合は、指定数の試行を最大回数までまとめて評価し、末尾の不完全なバッチをパディングして有効な試行だけ保存します。指定値が総試行数`NUM_RUNS`より大きい場合は、実効バッチサイズを`NUM_RUNS`に制限します。学習アーカイブには`vqe_batch_size`、`requested_vqe_batch_size`、`vqe_execution_mode`を記録します。GPUメモリは、利用者が別のJAX設定を指定していなければ必要に応じて確保します。

早期停止によって継続試行数を減らしつつ、残った試行を並列に計算します。ただし判定時のデバイスとの同期や、継続試行数が変わる際のJAXコンパイルに時間がかかります。時間短縮の程度は停止率や回路の層数、デバイスによって変わります。停止条件と保存履歴の扱いは[早期停止の説明](README_reset_workflow.md#vqe-の早期停止)を参照してください。変更は次回起動する計算から適用されます。

WSLは`/mnt/c/`を通じて同じプロジェクトを使用します。保存先は修正版reset回路専用の`figs/dpqc_reset/u3_cartan/h_<h>/numerical_results/`です。旧reset回路の`figs/dpqc_reset/h_<h>/`はそのまま保持します。同じモデルの保存済み結果を描画する際に、学習の再実行は必要ありません。

`VQE_BATCH_SIZE` の既定値は100です。通常の学習コマンドで `--vqe-batch-size` を省略しても、最大100試行が並列に実行されます。

## VQEの4量子ビット計算

`src/common/config_overparam.py` の `VQE_STATE_REPRESENTATION` で、
学習時のエネルギーを求める状態計算を選べます。

| 値 | 計算 |
| --- | --- |
| `"reduced4"`（既定） | リセットされる中心を消去した4量子ビット、16×16密度行列 |
| `"full5"` | 従来の5量子ビット、32×32密度行列 |

`reduced4` は、中心が各層の先頭でゼロ状態にあることを利用し、最後の
2量子ビットゲートとリセットを2つのKraus演算子で表します。
同じ回路のエネルギーと勾配を求め、全60L個のパラメータと
float64/complex128精度を維持します。QFIMと補助量子ビットの確率の計算は
従来の5量子ビット表現を使います。演算順序が変わるため、長いAdam学習の
パラメータ履歴は丸め誤差の影響で完全一致しない場合があります。

通常は既定の `reduced4` でVQEを実行します。従来の `full5` を使う場合は、
設定を次のように変更してから実行します。

```python
VQE_STATE_REPRESENTATION = "full5"
```

結果アーカイブには `vqe_state_representation` を記録します。
保存先は計算方式ごとに分かれないため、比較する結果は別途保存してください。

短い学習による速度比較は、GPU上の他の計算が終わってから実行します。
学習結果やパラメータバンクは書き換えず、`tmp/reset_vqe_benchmark/` に
デバイス名・実行条件・コンパイルを含む初回時間・反復実行時間・数値差をJSONで保存します。

```powershell
python src/dpqc/benchmark_reset_vqe.py --device gpu --layers 10 16 --steps 100 --batch-size 20 --repeats 3
```

`--device cpu` でも比較できます。両方式とも同じ初期値・Adam・学習率を使い、
初回呼び出し（JITコンパイルを含む）と、その後の反復実行を分けて計測します。
停止判定・試行除外・必要になった追加コンパイルも測定時間に含めます。
実行時間は全出力の完了を待って測り、3回の中央値を報告します。GPUでの `full5` は従来どおり
`DPQC_DENSITY_KERNEL=auto` のelementwise演算です。

2026-09-29のWSL CPU測定では、h=0.1・20試行・100 step・Adam(0.001)で
次の結果でした。JAXは0.5.3、`full5` の密度演算はgenericです。

| 層数 | full5実行時間 | reduced4実行時間 | 速度比 |
| --- | ---: | ---: | ---: |
| 10 | 2.908秒 | 0.881秒 | 3.30倍 |
| 16 | 5.235秒 | 1.553秒 | 3.37倍 |

両方式のエネルギー履歴の最大絶対差は `2.40e-14` 以下でした。
状態・エネルギー・全勾配は1・2・10・16層で比較し、短いAdam学習と
不完全バッチもテストしています。GPUは別の計算が実行中だったため未測定です。
この速度比は上記のCPU測定条件に限り、10000 stepの総所要時間やGPUでの速度を
保証する値ではありません。

`STEPS` を5000から10000へ変更すると、初期パラメータから10000回更新します。
現在の保存形式はAdamの内部状態を含まないため、5000回目からの厳密な再開には
対応していません。

## 早期停止と並列化の速度確認

2026-09-30のWSL CPU測定で、`reduced4`・h=0.1・20試行・100 stepを、
試行ごとの逐次実行と、継続試行を並列に計算する現在の方式で比較しました。
同じ初期値とAdamを使い、初回コンパイル後の3回の中央値は次のとおりです。

| 層数 | 逐次実行 | 並列実行 | 速度比 |
| --- | ---: | ---: | ---: |
| 1 | 0.105秒 | 0.064秒 | 1.64倍 |
| 10 | 1.502秒 | 0.903秒 | 1.66倍 |

エネルギー履歴の最大差は `3.11e-15` 以下でした。測定は100 stepで終了するため、
この比較中には早期停止は発生していません。試行除外後の状態継続は別のテストで
確認しています。GPUの速度や10,000 stepの総時間を保証する測定ではありません。
測定結果は `tmp/parallel_stopping_validation/cpu_comparison.json` に保存しています。

## 行列計算の簡略化とGPUの並列数

Reset-DPQCのペア行列は、RY-RZ-RYとCartan回転の積を解析式で組み立てます。
1ブロックあたり12回の小さな行列積を1回に減らし、全60Lパラメータと
float64/complex128を維持します。行列・全1階微分・全2階微分を、元の
ゲート積と比較しています。保存形式と可視化の変更は不要です。

2026-09-30、RTX 3080・JAX 0.5.3・reduced4・h=0.1・Adam(0.001)で、
20試行を100 step実行した比較です。初回コンパイル後の3回の中央値を示します。

| 層数 | 元の行列積 | 解析式 | 速度比 |
| --- | ---: | ---: | ---: |
| 10 | 3.477秒 | 1.840秒 | 1.89倍 |
| 16 | 5.286秒 | 2.749秒 | 1.92倍 |

エネルギー履歴の最大絶対差は `2.54e-14` 以下、勾配ノルムの差は `1.65e-14`
以下でした。初回呼び出しは元の方式で約19～20秒、解析式で約21～22秒です。
測定結果は `tmp/speed_validation/block_comparison_gpu.json` にあります。
演算順序の変化による丸め誤差はあるため、長いAdamのパラメータ履歴の完全一致を
保証するものではありません。

並列数は、同じ総試行数で計測して選べます。次のツールは同じ初期値の100試行を
バッチ20・50・100で比較し、全試行の完了までを測ります。既存の学習結果や
パラメータバンクは変更せず、JSONを `tmp/vqe_batch_benchmark/` に保存します。

```powershell
python src/dpqc/benchmark_reset_vqe_batches.py --device gpu --layers 10 16 --batch-sizes 20 50 100 --num-runs 100 --steps 100 --repeats 3
```

同日の上記GPU条件で、解析式を使った100試行全体の反復実行時間は次のとおりでした。

| 層数 | バッチ20 | バッチ50 | バッチ100 | 20→100の速度比 |
| --- | ---: | ---: | ---: | ---: |
| 10 | 8.636秒 | 4.035秒 | 2.767秒 | 3.12倍 |
| 16 | 13.006秒 | 6.090秒 | 4.133秒 | 3.15倍 |

この測定では、並列数によるエネルギー・勾配ノルム・最終パラメータの差は0でした。
JSONは `tmp/vqe_batch_benchmark/batch_sweep_gpu_20260930T094148_758629Z.json` にあります。
100試行を同時に計算する実行例です。各試行の停止判定は引き続き独立です。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --stage vqe --h-param 0.1 --vqe-batch-size 100
```

初回の計測にはコンパイルを含み、反復計測とは分けて記録します。100 stepの測定では
早期停止は起こりません。長い学習での停止率・継続試行数の変化による追加コンパイルを
含む総時間は別途評価してください。GPUで他の学習が走っていない状態で比較します。

## 深い回路のQFIM計算

QFIMの微分方向は、`config_overparam.py`の`RED_JVP_CHUNK`ごとに`jax.lax.map`で処理します。微分方向をまとめて処理する数を制限し、コンパイルとメモリ使用量を抑えます。

QFIMだけを実行するコマンドは次のとおりです。設定された層・サンプルを最初から計算し、完了時に同じ保存先へ書き出します。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --stage qfim --h-param 0.1
```

`lax.map`のコンパイルとメモリ使用量については[JAX公式ドキュメント](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html)を参照してください。

## 環境の再作成

WindowsからWSLへ引き継ぐ設定は、Gitの管理対象外の`.dpqc-gpu-wsl.json`に保存されます。専用Python環境はWSL内の`~/.venvs/dpqc-gpu`です。通常の実行時に再セットアップする必要はありません。

別の環境に再作成する場合は、WSL内でプロジェクトのルートに移動し、次を実行します。

```bash
python3 src/common/tools/setup_dpqc_gpu_wsl.py
```

セットアップは`src/common/tools/requirements-dpqc-gpu.txt`から専用環境に依存パッケージをインストールし、GPUとfloat64演算を検証してからWindows用設定を書き込みます。既にインストール済みの環境を検証・登録する場合は`--skip-install`を指定できます。

学習・解析・描画の詳細は[Reset-DPQCの手順](README_reset_workflow.md)を参照してください。
