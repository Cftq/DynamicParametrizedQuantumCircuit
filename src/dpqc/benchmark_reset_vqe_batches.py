#!/usr/bin/env python
"""Compare VQE batch sizes on the same trials without writing training results.

Example: python src/dpqc/benchmark_reset_vqe_batches.py --device gpu
Timings cover all --num-runs trials, so different batch sizes do equal work.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

_DIRECTORY = Path(__file__).resolve().parent
for _path in (_DIRECTORY, _DIRECTORY.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import config_overparam as cfg
import dpqc_reset_model as model
from common.runtime.dpqc_backend import add_device_argument
from common.runtime.dpqc_wsl import maybe_relaunch_in_wsl


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_argument(parser)
    parser.add_argument("--layers", nargs="+", type=model._positive_int, default=[10, 16])
    parser.add_argument("--batch-sizes", nargs="+", type=model._positive_int, default=[20, 50, 100])
    parser.add_argument("--num-runs", type=model._positive_int, default=100)
    parser.add_argument("--steps", type=model._positive_int, default=100)
    parser.add_argument("--repeats", type=model._positive_int, default=3)
    parser.add_argument("--h-param", type=model._finite_float, default=float(cfg.H_PARAM))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/vqe_batch_benchmark"))
    return parser


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(arguments)
    status = maybe_relaunch_in_wsl(__file__, arguments, args.device)
    if status is not None:
        return status

    runtime = model._load_base_stage_module(
        "vqe", h_param=args.h_param, vqe_batch_size=args.batch_sizes[0], device=args.device,
    )
    model._install_reset_model(runtime)
    import numpy as np
    from common.runtime.vqe_early_stopping import EarlyStoppingConfig

    jax, jnp = runtime.jax, runtime.jnp
    sizes = list(dict.fromkeys(min(size, args.num_runs) for size in args.batch_sizes))
    samples = np.unique(np.asarray([0, 1, args.steps], dtype=np.int64))
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_kind": getattr(runtime.JAX_DEVICE, "device_kind", str(runtime.JAX_DEVICE)),
        "platform": runtime.JAX_DEVICE.platform, "jax_version": jax.__version__,
        "state_representation": "reduced4", "precision": "float64/complex128",
        "optimizer": runtime.vqe_optimizer_name, "learning_rate": float(runtime.lr),
        "h_param": args.h_param, "num_runs": args.num_runs, "steps": args.steps,
        "batch_sizes": sizes, "repeats": args.repeats, "initial_parameter_seed": 709,
        "early_stopping": {
            key: value.item()
            for key, value in EarlyStoppingConfig.from_config(cfg).metadata().items()
        },
        "timing_scope": (
            "All trials including batch dispatch and device synchronization; excludes "
            "full-history host copies. First workload includes compilation. Warm repeats "
            "reuse compiled shapes. Short runs need not exercise actual early stopping."
        ),
        "layers": [],
    }

    for layer in dict.fromkeys(args.layers):
        theta = jnp.asarray(np.random.default_rng(709 + layer).uniform(
            -np.pi, np.pi, (args.num_runs, model.num_trainable_parameters(layer)),
        ), dtype=jnp.float64)
        runner = runtime.make_vqe_batch_runner(
            layer, num_steps=args.steps, sample_iterations=samples,
            optimizer=runtime.build_dpqc_vqe_optimizer(runtime.vqe_optimizer_name, runtime.lr),
            state_representation="reduced4", return_stop_info=True,
        )
        # Prepare slices before timing: input construction is not optimizer work.
        batches = {
            size: tuple(theta[start:start + size] for start in range(0, args.num_runs, size))
            for size in sizes
        }
        jax.block_until_ready(batches)

        def workload(size):
            return [jax.block_until_ready(runner(batch)) for batch in batches[size]]

        measurements, outputs = {}, {}
        for size in sizes:
            start = perf_counter()
            outputs[size] = workload(size)
            measurements[size] = {
                "first_workload_seconds": perf_counter() - start, "execution_seconds": [],
            }
            print(
                f"L={layer}, batch={size}: first workload "
                f"{measurements[size]['first_workload_seconds']:.3f}s",
                flush=True,
            )
        for repeat in range(args.repeats):
            for size in (sizes if repeat % 2 == 0 else sizes[::-1]):
                start = perf_counter()
                outputs[size] = workload(size)
                measurements[size]["execution_seconds"].append(perf_counter() - start)
        for value in measurements.values():
            value["median_seconds"] = float(np.median(value["execution_seconds"]))

        merged = {
            size: tuple(np.concatenate(parts, axis=0) for parts in zip(*jax.device_get(values)))
            for size, values in outputs.items()
        }
        reference = merged[sizes[0]]
        for size, values in merged.items():
            if not all(np.all(np.isfinite(value)) for value in values):
                raise RuntimeError(f"Nonfinite result for L={layer}, batch={size}.")
            np.testing.assert_allclose(values[1], reference[1], rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(values[2], reference[2], rtol=1e-8, atol=1e-9)
            np.testing.assert_array_equal(values[4], reference[4])
            np.testing.assert_array_equal(values[5], reference[5])
            measurements[size]["max_energy_difference"] = float(np.max(np.abs(values[1] - reference[1])))
            measurements[size]["max_grad_norm_difference"] = float(np.max(np.abs(values[2] - reference[2])))
            measurements[size]["max_periodic_parameter_difference"] = float(np.max(np.abs(
                (values[0] - reference[0] + np.pi) % (2 * np.pi) - np.pi,
            )))
        result = {"layer": layer, "batches": measurements}
        report["layers"].append(result)
        print(json.dumps(result), flush=True)
        del runner, outputs, merged, reference, theta, batches
        jax.clear_caches()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    filename = "batch_sweep_" + report["platform"] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json"
    destination = args.output_dir / filename
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved benchmark: {destination.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
