#!/usr/bin/env python
"""Reproducible CPU comparison of QNG solvers on both actual circuit models.

Each circuit/depth/mode runs in a fresh process. JIT compilation and warmup
are separate from repeated steady runs. Direction checks run after timing.
Run with --help for smaller smoke runs or longer convergence experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

MODES = {
    "exact": ("exact", 1, None),
    "woodbury": ("woodbury", 1, None),
    "cached10": ("cached_woodbury", 10, None),
    "cached20": ("cached_woodbury", 20, None),
    "cached50": ("cached_woodbury", 50, None),
    "lowrank64": ("cached_lowrank", 20, 64),
    "lowrank128": ("cached_lowrank", 20, 128),
}


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text):
    import math

    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


class _RssSampler:
    """Optional sampled process RSS (not accelerator memory or Python heap)."""

    def __enter__(self):
        self.initial = self.peak = None
        self.stop_event = threading.Event()
        self.thread = None
        try:
            import psutil
        except ImportError:
            return self
        self.process = psutil.Process()
        self.initial = self.peak = self.process.memory_info().rss

        def sample():
            while not self.stop_event.wait(0.005):
                self.peak = max(self.peak, self.process.memory_info().rss)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        if self.thread is not None:
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.stop_event.set()
            self.thread.join()

    def report(self):
        return {
            "rss_initial_bytes": self.initial,
            "sampled_peak_rss_bytes": self.peak,
            "sampled_rss_growth_bytes": (
                None if self.initial is None else self.peak - self.initial
            ),
            "rss_sampling_interval_seconds": 0.005,
        }


def _json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _direction_checks(result, evaluate, *, learning_rate, regularization, count):
    import numpy as np
    from common.numerics.qng import qng_step

    steps = result["direction_history"].shape[0]
    indices = np.unique(np.linspace(0, steps - 1, min(count, steps), dtype=int))
    checks = []
    for index in indices:
        theta = result["theta_history"][index]
        exact = evaluate(theta)
        reference = qng_step(theta, exact, learning_rate=learning_rate,
                             regularization=regularization)["direction"]
        observed = result["direction_history"][index]
        checks.append({
            "step": int(index),
            "relative_direction_error_to_fresh_exact": float(
                np.linalg.norm(observed - reference) / max(np.linalg.norm(reference), 1e-30)
            ),
            "fresh_system_relative_residual": float(np.linalg.norm(
                exact["qfim"] @ observed + regularization * observed - exact["gradient"]
            ) / max(np.linalg.norm(exact["gradient"]), 1e-30)),
        })
    return checks


def _recheck_directions(output, count):
    """Validate saved iterates without changing any original timed results."""
    from common.runtime import dpqc_backend
    dpqc_backend.configure_jax_backend("cpu")
    dpqc_backend.initialize_jax_backend()
    import numpy as np
    from common.numerics.hamiltonian import build_H_matrix_jax, hamiltonian_terms
    from common.numerics.qng import make_qng_evaluator
    from common.runtime.qng_stage import make_circuit_density

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    evaluators = {}
    for row in summary["records"]:
        if row["mode"] == "adam":
            continue
        key = (row["circuit"], row["layers"], row["h_param"], row["jvp_chunk"])
        if key not in evaluators:
            evaluators[key] = make_qng_evaluator(
                make_circuit_density(row["circuit"], layers=row["layers"]),
                build_H_matrix_jax(hamiltonian_terms(row["h_param"]), 4),
                jvp_chunk=row["jvp_chunk"],
            )
        with np.load(Path(row["directory"]) / f"repeat_{row['repeats'] - 1}.npz", allow_pickle=False) as result:
            row["direction_checks"] = _direction_checks(
                result, evaluators[key], learning_rate=row["learning_rate"],
                regularization=row["regularization"], count=count,
            )
        row["validation_indices"] = [check["step"] for check in row["direction_checks"]]
        _json_write(Path(row["directory"]) / "summary.json", row)
        print(f"Validated {row['circuit']} L={row['layers']} {row['mode']}: {row['validation_indices']}", flush=True)
    _json_write(output / "summary.json", summary)


def _make_adam_runner(theta0, evaluate, *, learning_rate):
    """Use the existing Optax optimizer, in this benchmark's host loop."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from common.numerics.dpqc_overparam_common import build_dpqc_vqe_optimizer

    optimizer = build_dpqc_vqe_optimizer("adam", learning_rate)
    theta = jnp.asarray(theta0)
    state = optimizer.init(theta)

    @jax.jit
    def apply(theta, gradient, state):
        updates, state = optimizer.update(gradient, state, theta)
        return optax.apply_updates(theta, updates), state

    warmup = evaluate.warmup(theta0, metric=False, gradient=True)
    started = time.perf_counter()
    compiled = apply.lower(theta, jnp.zeros_like(theta), state).compile()
    compile_seconds = time.perf_counter() - started + warmup["compile_seconds"]
    # Compiled application is pure, so this warmup does not advance the state.
    started = time.perf_counter()
    jax.block_until_ready(compiled(theta, jnp.zeros_like(theta), state))
    warmup_seconds = time.perf_counter() - started + warmup["warmup_seconds"]
    first_run = True

    def run(steps):
        nonlocal first_run
        theta = jnp.asarray(theta0)
        state = optimizer.init(theta)
        histories = {
            "theta_history": np.empty((steps + 1, theta.size)),
            "energy_history": np.empty(steps + 1),
            "elapsed_seconds_history": np.empty(steps + 1),
            "step_seconds_history": np.empty(steps),
            "gradient_seconds_history": np.empty(steps),
        }
        started = time.perf_counter()
        for step in range(steps + 1):
            step_started = time.perf_counter()
            if step == steps:
                value = evaluate.value(theta)
                energy = value["energy"]
            else:
                value = evaluate.value_and_grad(theta)
                energy = value["energy"]
                histories["gradient_seconds_history"][step] = time.perf_counter() - step_started
            histories["theta_history"][step] = theta
            histories["energy_history"][step] = energy
            histories["elapsed_seconds_history"][step] = time.perf_counter() - started
            if step < steps:
                theta, state = compiled(theta, jnp.asarray(value["gradient"]), state)
                jax.block_until_ready((theta, state))
                histories["step_seconds_history"][step] = time.perf_counter() - step_started
        histories.update(
            optimization_seconds=time.perf_counter() - started,
            compile_seconds=compile_seconds if first_run else 0.0,
            warmup_seconds=warmup_seconds if first_run else 0.0,
            metric_update_count=0,
            metric_cache_bytes_peak=0,
            history_bytes=sum(array.nbytes for array in histories.values()),
        )
        first_run = False
        return histories

    return run


def _worker(config_path):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    from common.runtime import dpqc_backend

    dpqc_backend.configure_jax_backend("cpu")
    dpqc_backend.initialize_jax_backend()
    import jax
    import numpy as np
    from common.numerics.hamiltonian import build_H_matrix_jax, hamiltonian_terms
    from common.numerics.qng import make_qng_evaluator, run_qng
    from common.runtime.qng_stage import make_circuit_density

    with np.load(cfg["input_path"], allow_pickle=False) as data:
        theta0 = data["theta0"]
    hamiltonian = np.asarray(build_H_matrix_jax(hamiltonian_terms(cfg["h_param"]), 4))
    ground_energy = float(np.linalg.eigvalsh(hamiltonian)[0])
    evaluate = make_qng_evaluator(
        make_circuit_density(cfg["circuit"], layers=cfg["layers"]),
        hamiltonian, jvp_chunk=cfg["jvp_chunk"],
    )
    is_adam = cfg["mode"] == "adam"
    adam_run = None

    def run(steps):
        nonlocal adam_run
        if is_adam:
            if adam_run is None:
                adam_run = _make_adam_runner(theta0, evaluate, learning_rate=cfg["adam_learning_rate"])
            return adam_run(steps)
        solver, refresh, rank = MODES[cfg["mode"]]
        return run_qng(
            theta0, evaluate, steps=steps,
            learning_rate=cfg["learning_rate"], regularization=cfg["regularization"],
            solver=solver, metric_refresh=refresh, metric_rank=rank,
            store_qfim_history=cfg["dense_history"],
        )

    with _RssSampler() as cold_memory:
        cold_started = time.perf_counter()
        cold = run(min(2, cfg["steps"]))
        cold_seconds = time.perf_counter() - cold_started
    cold_summary = {
        "wall_seconds": cold_seconds,
        "compile_seconds": float(cold["compile_seconds"]),
        "warmup_seconds": float(cold["warmup_seconds"]),
        **cold_memory.report(),
    }
    del cold
    repeats = []
    final_result = None
    for repeat in range(cfg["repeats"]):
        with _RssSampler() as memory:
            started = time.perf_counter()
            result = run(cfg["steps"])
            elapsed = time.perf_counter() - started
        errors = np.abs(result["energy_history"] - ground_energy)
        reached = np.flatnonzero(errors <= cfg["target_error"])
        repeat_summary = {
            "repeat": repeat,
            "wall_seconds": elapsed,
            "optimization_seconds": float(result["optimization_seconds"]),
            "mean_step_seconds": float(np.mean(result["step_seconds_history"])),
            "final_energy_error": float(errors[-1]),
            "target_error_reached": bool(reached.size),
            "time_to_target_seconds": (
                float(result["elapsed_seconds_history"][reached[0]]) if reached.size else None
            ),
            "metric_update_count": int(result["metric_update_count"]),
            "metric_cache_bytes_peak": int(result["metric_cache_bytes_peak"]),
            "history_bytes": int(result["history_bytes"]),
            "finite": all(
                bool(np.all(np.isfinite(result[key])))
                for key in ("theta_history", "energy_history", "elapsed_seconds_history")
            ),
            **memory.report(),
        }
        for part in ("gradient", "metric", "factorization", "solve"):
            key = part + "_seconds_history"
            repeat_summary[part + "_seconds"] = (
                float(np.sum(result[key])) if key in result else 0.0
            )
        count = repeat_summary["metric_update_count"]
        repeat_summary["mean_metric_refresh_seconds"] = (
            (repeat_summary["metric_seconds"] + repeat_summary["factorization_seconds"]) / count
            if count else None
        )
        if "relative_residual_history" in result:
            repeat_summary["max_cached_system_relative_residual"] = float(
                np.max(result["relative_residual_history"])
            )
            repeat_summary["finite"] &= bool(np.all(np.isfinite(result["direction_history"])))
        repeats.append(repeat_summary)
        # Curves are kept for every repeat; only the last run receives expensive
        # fresh-metric checks. Validation never affects timed memory or timings.
        np.savez_compressed(
            Path(cfg["directory"]) / f"repeat_{repeat}.npz", **result,
            energy_error_history=errors, ground_energy=ground_energy,
            theta0=theta0, hamiltonian=hamiltonian,
        )
        final_result = result
        if repeat + 1 < cfg["repeats"]:
            del result, final_result
    checks = []
    if not is_adam:
        checks = _direction_checks(
            final_result, evaluate, learning_rate=cfg["learning_rate"],
            regularization=cfg["regularization"], count=cfg["direction_checks"],
        )
    summary = {
        **cfg,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "jax_devices": [str(device) for device in jax.devices()],
        "ground_energy": ground_energy,
        "initial_energy": float(final_result["energy_history"][0]),
        "theta0_sha256": hashlib.sha256(theta0.tobytes()).hexdigest(),
        "hamiltonian_sha256": hashlib.sha256(hamiltonian.tobytes()).hexdigest(),
        "cold_start": cold_summary,
        "steady_repeats": repeats,
        "direction_checks": checks,
        "validation_indices": [check["step"] for check in checks],
        "mean_optimization_seconds": float(np.mean([r["optimization_seconds"] for r in repeats])),
        "mean_step_seconds": float(np.mean([r["mean_step_seconds"] for r in repeats])),
    }
    _json_write(Path(cfg["directory"]) / "summary.json", summary)
    print(
        f"{cfg['circuit']:7s} L={cfg['layers']:2d} {cfg['mode']:10s} "
        f"{summary['mean_step_seconds']:.6f} s/step, "
        f"final error={repeats[-1]['final_energy_error']:.6g}, "
        f"refreshes={repeats[-1]['metric_update_count']}", flush=True,
    )


def _plot(output, summaries):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    combinations = sorted({(row["circuit"], row["layers"]) for row in summaries})
    for circuit, layers in combinations:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for row in summaries:
            if (row["circuit"], row["layers"]) != (circuit, layers):
                continue
            with np.load(Path(row["directory"]) / "repeat_0.npz", allow_pickle=False) as data:
                error = np.maximum(data["energy_error_history"], 1e-15)
                axes[0].semilogy(error, label=row["mode"])
                axes[1].semilogy(data["elapsed_seconds_history"], error, label=row["mode"])
        axes[0].set_xlabel("Update")
        axes[1].set_xlabel("Steady optimization time (s)")
        for axis in axes:
            axis.set_ylabel("Absolute energy error")
            axis.grid(alpha=0.25)
        axes[1].legend(fontsize=8)
        figure.suptitle(f"{circuit}, depth {layers}, first repeat")
        figure.savefig(output / f"convergence_{circuit}_L{layers}.png", dpi=160)
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuits", nargs="+", choices=("reset", "unitary"), default=["reset", "unitary"])
    parser.add_argument("--layers", nargs="+", type=_positive_int, default=[1, 2])
    parser.add_argument("--modes", nargs="+", choices=tuple(MODES), default=list(MODES))
    parser.add_argument("--steps", type=_positive_int, default=20)
    parser.add_argument("--repeats", type=_positive_int, default=2)
    parser.add_argument("--parameter-seed", type=int, default=0)
    parser.add_argument("--trial-id", type=_positive_int, default=1)
    parser.add_argument("--h-param", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=_positive_float, default=0.01)
    parser.add_argument("--regularization", type=_positive_float, default=0.001)
    parser.add_argument("--target-error", type=_positive_float, default=0.01)
    parser.add_argument("--jvp-chunk", type=_positive_int, default=8)
    parser.add_argument("--direction-checks", type=_positive_int, default=5)
    parser.add_argument("--blas-threads", type=_positive_int, default=1)
    parser.add_argument("--dense-history", action=argparse.BooleanOptionalAction, default=None,
                        help="Default: production history policy (exact dense, fast compact). Use --no-dense-history for a solve comparison.")
    parser.add_argument("--include-adam", action="store_true",
                        help="Include existing Optax Adam if installed (same models, single-trial host loop).")
    parser.add_argument("--adam-learning-rate", type=_positive_float, default=0.001)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--recheck-directions", type=Path,
                        help="Revalidate a saved benchmark directory at --direction-checks iterates, without rerunning timings.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _worker(args.worker)
        return 0
    if args.recheck_directions:
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[key] = str(args.blas_threads)
        _recheck_directions(args.recheck_directions.resolve(), args.direction_checks)
        return 0
    import math
    if not math.isfinite(args.h_param):
        parser.error("--h-param must be finite")
    if not 0 <= args.parameter_seed <= 2**63 - 1:
        parser.error("--parameter-seed must be in [0, 2**63-1]")
    import numpy as np
    from common.runtime.shared_parameters import ParameterBank

    output = (args.output or (_SRC.parent / "figs" / "qng_benchmark" / time.strftime("%Y%m%d_%H%M%S"))).resolve()
    output.mkdir(parents=True, exist_ok=True)
    bank = ParameterBank(output / "parameter_bank", seed=args.parameter_seed)
    modes = list(dict.fromkeys(args.modes))
    adam_status = "not requested"
    if args.include_adam:
        if importlib.util.find_spec("optax") is not None:
            modes.append("adam")
            adam_status = "existing Optax Adam, benchmark host loop; not production batched VQE throughput"
        else:
            adam_status = "skipped: optax is not installed"
            print(f"Adam {adam_status}", flush=True)
    environment = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        environment[key] = str(args.blas_threads)
    summaries, failures = [], []
    for layers in dict.fromkeys(args.layers):
        input_path = output / f"input_L{layers}.npz"
        np.savez(input_path, theta0=bank.get(layers, trial_ids=[args.trial_id])[0])
        for circuit in dict.fromkeys(args.circuits):
            for mode in modes:
                directory = output / f"{circuit}_L{layers}_{mode}"
                directory.mkdir(parents=True, exist_ok=True)
                config = {
                    key: value for key, value in vars(args).items()
                    if key not in ("circuits", "layers", "modes", "output", "worker", "no_plots", "recheck_directions")
                }
                config.update(circuit=circuit, layers=layers, mode=mode,
                              directory=str(directory), input_path=str(input_path))
                if mode != "adam":
                    solver, refresh, rank = MODES[mode]
                    config.update(solver=solver, metric_refresh=refresh, metric_rank=rank)
                else:
                    config.update(solver="adam", metric_refresh=None, metric_rank=None)
                config_path = directory / "config.json"
                _json_write(config_path, config)
                print(f"Running {circuit} depth {layers}: {mode}", flush=True)
                completed = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", str(config_path)],
                    env=environment, check=False, capture_output=True, text=True,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                if completed.stdout:
                    print(completed.stdout.rstrip(), flush=True)
                if completed.returncode:
                    if completed.stderr:
                        print(completed.stderr.rstrip(), file=sys.stderr, flush=True)
                    failures.append({"circuit": circuit, "layers": layers, "mode": mode,
                                     "exit_code": completed.returncode})
                else:
                    summaries.append(json.loads((directory / "summary.json").read_text(encoding="utf-8")))
                _json_write(output / "summary.json", {
                    "schema_version": 1, "adam_status": adam_status,
                    "records": summaries, "failures": failures,
                    "notes": [
                        "Fresh worker per circuit/depth/mode; repeated runs reuse compiled evaluator, never optimizer/metric state.",
                        "Same saved theta0, hamiltonian, seed and trial ID for all solvers within a depth.",
                        "Cold run includes compilation and warmup; steady measurements exclude direction validation, archive writing and plotting.",
                        "RSS is sampled process resident memory every 5 ms; caches/allocator reservation remain after warmup. It is not accelerator memory.",
                        "Cache/history nbytes are owned NumPy arrays, not a process peak. Different convergence trajectories need not match exact.",
                        "dense_history=null uses production defaults (exact dense, fast compact); false disables dense histories in every mode.",
                        "Direction checks compare each run's direction to a newly evaluated exact metric at that run's own theta.",
                        "Target times are null when the target is not reached; short runs do not establish asymptotic convergence.",
                    ],
                })
    if not args.no_plots and summaries:
        _plot(output, summaries)
    print(f"Saved benchmark results: {output}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
