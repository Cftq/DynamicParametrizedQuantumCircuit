#!/usr/bin/env python
# coding: utf-8
"""Compare full5 and reduced4 VQE execution without writing training archives.

Example: python src/dpqc/benchmark_reset_vqe.py --device gpu --layers 10 16
The first call (including compilation) is separate from repeated execution.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

_MODULE_DIR = Path(__file__).resolve().parent
for _directory in (_MODULE_DIR, _MODULE_DIR.parent):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from common import config_overparam as cfg
import dpqc_reset_model as model
from common.runtime.dpqc_backend import add_device_argument
from common.runtime.dpqc_wsl import maybe_relaunch_in_wsl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_argument(parser)
    parser.add_argument("--layers", nargs="+", type=model._positive_int, default=[10, 16])
    parser.add_argument("--steps", type=model._positive_int, default=100)
    parser.add_argument("--batch-size", type=model._positive_int, default=20)
    parser.add_argument("--repeats", type=model._positive_int, default=3)
    parser.add_argument("--h-param", type=model._finite_float, default=float(cfg.H_PARAM))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/reset_vqe_benchmark"))
    return parser


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(arguments)
    wsl_returncode = maybe_relaunch_in_wsl(__file__, arguments, args.device)
    if wsl_returncode is not None:
        return wsl_returncode

    # This configures the device before importing JAX or creating its arrays.
    runtime = model._load_base_stage_module(
        "vqe", h_param=args.h_param, vqe_batch_size=args.batch_size,
        device=args.device,
    )
    model._install_reset_model(runtime)
    import numpy as np
    import optax
    from common.runtime.vqe_early_stopping import EarlyStoppingConfig

    jax, jnp = runtime.jax, runtime.jnp
    optimizer = optax.adam(float(cfg.LEARNING_RATE))
    representations = ("full5", "reduced4")
    sample_iterations = np.unique(np.array([1, args.steps], dtype=np.int64))

    def synchronize(outputs):
        for leaf in jax.tree_util.tree_leaves(outputs):
            leaf.block_until_ready()
        return outputs

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(runtime.JAX_DEVICE),
        "device_kind": getattr(runtime.JAX_DEVICE, "device_kind", "unknown"),
        "platform": runtime.JAX_DEVICE.platform,
        "jax_version": jax.__version__,
        "full5_density_kernel": runtime.DENSITY_KERNEL,
        "reduced4_density_kernel": "pair_unitaries_and_kraus",
        "precision": {"real": "float64", "complex": "complex128"},
        "optimizer": "adam", "learning_rate": float(cfg.LEARNING_RATE),
        "h_param": args.h_param, "steps": args.steps,
        "batch_size": args.batch_size, "repeats": args.repeats,
        "initial_parameter_seed": 0, "sample_iterations": sample_iterations.tolist(),
        "vqe_execution_mode": EarlyStoppingConfig.from_config(cfg).execution_mode,
        "timing_scope": (
            "end-to-end batch runner; includes stopping checks, compaction and "
            "any active-shape compilation; all output leaves synchronized; "
            "excludes full-history copies to host"
        ),
        "layers": [],
    }

    for layer in dict.fromkeys(args.layers):
        rng = np.random.default_rng(np.random.SeedSequence([0, layer]))
        theta = jnp.asarray(
            rng.uniform(-np.pi, np.pi, (args.batch_size, model.num_trainable_parameters(layer))),
            dtype=jnp.float64,
        )
        theta.block_until_ready()
        runners, measurements, outputs = {}, {}, {}
        for representation in representations:
            runner = runtime.make_vqe_batch_runner(
                layer, num_steps=args.steps, sample_iterations=sample_iterations,
                optimizer=optimizer, state_representation=representation,
            )
            start = perf_counter()
            runners[representation] = runner
            outputs[representation] = synchronize(runner(theta))
            measurements[representation] = {
                "first_call_including_compilation_seconds": perf_counter() - start,
                "execution_seconds": [],
            }
        # Alternate ordering to reduce bias from GPU temperature or clock drift.
        for repeat in range(args.repeats):
            order = representations if repeat % 2 == 0 else representations[::-1]
            for representation in order:
                start = perf_counter()
                outputs[representation] = synchronize(runners[representation](theta))
                measurements[representation]["execution_seconds"].append(perf_counter() - start)
        for values in measurements.values():
            values["median_execution_seconds"] = float(np.median(values["execution_seconds"]))

        reference = jax.device_get(outputs["full5"])
        candidate = jax.device_get(outputs["reduced4"])
        if not all(np.isfinite(value).all() for value in (*reference, *candidate)):
            raise RuntimeError(f"Nonfinite benchmark output at L={layer}.")
        differences = {
            name: float(np.max(np.abs(np.asarray(old) - np.asarray(new))))
            for name, old, new in zip(
                ("theta_final", "energy_trace", "grad_norm_trace", "theta_samples"),
                reference, candidate,
            )
        }
        speedup = measurements["full5"]["median_execution_seconds"] / measurements["reduced4"]["median_execution_seconds"]
        report["layers"].append({
            "layer": layer, "representations": measurements,
            "full5_over_reduced4_speedup": speedup,
            "max_abs_differences": differences,
        })
        print(f"L={layer}: full5/reduced4 speedup={speedup:.3f}; max energy difference={differences['energy_trace']:.3e}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    filename = f"benchmark_{runtime.JAX_DEVICE.platform}_{timestamp}.json"
    destination = args.output_dir / filename
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved benchmark report: {destination.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
