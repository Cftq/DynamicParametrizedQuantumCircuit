# CPU・GPUとWSLでの実行

数値計算の入口は `DPQC_overparam_reset_compute.py` と `unitary_pqc_overparam_compute.py` です。
最適化は `--stage qng`（既定）または `--stage vqe`、QFIMは `--stage qfim` を使用します。
計算精度はfloat64 / complex128です。

## デバイスの選択

- `--device auto`: VQEは利用可能なGPU、QNG・QFIMはCPUを選択します。
- `--device cpu`: CPUで実行します。
- `--device gpu`: GPUを必須にします。

```powershell
python src/dpqc/DPQC_overparam_reset_compute.py --h-param 0.1 --device auto --parameter-seed 42
python src/unitary_pqc/unitary_pqc_overparam_compute.py --h-param 0.1 --device auto --parameter-seed 42
python src/dpqc/DPQC_overparam_reset_compute.py --stage qfim --h-param 0.1 --device cpu --parameter-seed 42
python src/unitary_pqc/unitary_pqc_overparam_compute.py --stage qfim --random-only --h-param 0.1 --device cpu --parameter-seed 42
```

## Windowsから既存のWSL環境を使用する

プロジェクト直下の `.dpqc-gpu-wsl.json` に、WSLディストリビューションとPython実行ファイルを指定します。
このプロジェクトの設定例です。

```json
{
  "distribution": "Ubuntu-24.04",
  "python": "/home/hkent/.venvs/dpqc-gpu/bin/python"
}
```

設定が存在すると、数値計算コマンドは指定したWSL環境へ引き継がれます。
`--device cpu` も同じ依存環境を使います。`DPQC_USE_WSL=0` でWindows側のPythonを明示的に選択できます。
Linux側から直接実行する場合は、通常の `python src/...` を使用します。
引数の出力先と共有パラメータバンクのWindowsパスはWSL向けに変換します。

必要な依存パッケージの一覧は [requirements-dpqc-gpu.txt](../common/tools/requirements-dpqc-gpu.txt) にあります。
可視化のみのコマンドは保存済み結果を読み込み、学習やQFIMを再計算しません。
