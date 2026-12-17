#!/usr/bin/env python
"""Record and plot every VQE update for the fixed-reset DPQC experiment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

import dpqc_reset_model as model
from common import config_overparam as cfg
from common.runtime.dpqc_backend import add_device_argument
from common.runtime.dpqc_wsl import maybe_relaunch_in_wsl
from common.runtime.shared_parameters import ParameterBank, resolve_parameter_seed
from common.runtime.vqe_early_stopping import EarlyStoppingConfig


DEFAULT_LAYERS = (*range(1, 11), 12, 14, 16)
DEFAULT_H = 0.5
DEFAULT_PARAMETER_SEED = 42


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_argument(parser)
    parser.add_argument(
        "--parameter-seed", type=int, default=DEFAULT_PARAMETER_SEED,
        help=f"Shared initial parameter seed (default: {DEFAULT_PARAMETER_SEED}, as in implement.ipynb).",
    )
    parser.add_argument("--parameter-bank-dir", type=Path, help="Directory for shared initial parameters.")
    parser.add_argument("--h-param", type=model._finite_float, default=DEFAULT_H)
    parser.add_argument("--layers", nargs="+", type=model._positive_int, default=DEFAULT_LAYERS)
    parser.add_argument("--num-trials", type=model._positive_int, default=100)
    parser.add_argument("--steps", type=model._positive_int, default=10_000)
    parser.add_argument("--vqe-batch-size", type=model._positive_int, default=cfg.VQE_BATCH_SIZE)
    parser.add_argument("--success-tolerance", type=model._finite_float, default=cfg.TOLERANCE)
    parser.add_argument("--output-dir", type=Path, help="Directory for figures and trajectory data.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compute-only", action="store_true", help="Save trajectories without plotting.")
    mode.add_argument("--plot-only", action="store_true", help="Plot already-computed trajectories.")
    return parser


def _experiment_metadata(args):
    return {
        "schema_version": 1,
        "model_id": model.MODEL_ID,
        "h_param": args.h_param,
        "num_trials": args.num_trials,
        "num_steps": args.steps,
        "parameter_seed": args.parameter_seed,
        "optimizer": cfg.DPQC_VQE_OPTIMIZER,
        "learning_rate": cfg.LEARNING_RATE,
        "state_representation": cfg.VQE_STATE_REPRESENTATION,
        "early_stopping": False,
    }


def _read_trajectory(path, *, layer, metadata):
    with np.load(path, allow_pickle=False) as archive:
        for key, expected in {**metadata, "depth": layer}.items():
            if key not in archive or archive[key].item() != expected:
                raise ValueError(f"{path} does not match this experiment ({key}). Use another output directory.")
        expected_steps = np.arange(metadata["num_steps"] + 1)
        expected_ids = np.arange(1, metadata["num_trials"] + 1)
        shape = (expected_ids.size, expected_steps.size)
        if not np.array_equal(archive["step_indices"], expected_steps):
            raise ValueError(f"{path} does not contain all requested optimization steps.")
        if not np.array_equal(archive["trial_ids"], expected_ids):
            raise ValueError(f"{path} does not contain all requested trial IDs.")
        purity = archive["purity"]
        energy = archive["energy"]
        if purity.shape != shape or energy.shape != shape:
            raise ValueError(f"Incomplete trajectory data in {path}. Expected shape {shape}.")
        ground_energy = float(archive["ground_energy"].item())
        if not np.isfinite(ground_energy) or not np.isfinite(energy).all() or not np.isfinite(purity).all():
            raise ValueError(f"Nonfinite trajectory data in {path}.")
        if np.any(purity < 1.0 / 16 - 1e-10) or np.any(purity > 1.0 + 1e-10):
            raise ValueError(f"Purity outside the four-qubit physical range in {path}.")
    return ground_energy, {"trial_ids": expected_ids, "purity": purity, "energy": energy}


def _save_trajectory(path, data, *, layer, metadata):
    """Publish a validated depth atomically for interrupted or overlapping runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            np.savez(file, **data)
        _read_trajectory(temporary, layer=layer, metadata=metadata)
        try:
            os.link(temporary, path)
        except FileExistsError:
            _read_trajectory(path, layer=layer, metadata=metadata)
    finally:
        temporary.unlink(missing_ok=True)


def _compute_missing(paths, args, metadata):
    missing = {}
    for layer, path in paths.items():
        if path.is_file():
            _read_trajectory(path, layer=layer, metadata=metadata)
            print(f"L={layer}: reusing {path.name}", flush=True)
        else:
            missing[layer] = path
    if not missing:
        return

    runtime = model._load_base_stage_module(
        "vqe", h_param=args.h_param, vqe_batch_size=args.vqe_batch_size, device=args.device,
    )
    model._install_reset_model(runtime)
    parameter_bank = ParameterBank(
        args.parameter_bank_dir,
        seed=args.parameter_seed,
        parameters_per_layer=model.UNITARY_PARAMS_PER_LAYER,
    )
    optimizer = runtime.build_dpqc_vqe_optimizer(runtime.vqe_optimizer_name, runtime.lr)
    batch_size = min(args.vqe_batch_size, args.num_trials)
    step_indices = np.arange(args.steps + 1, dtype=np.int64)
    trial_ids = np.arange(1, args.num_trials + 1, dtype=np.int64)
    shape = (trial_ids.size, step_indices.size)
    print(
        f"Fixed-reset DPQC h={args.h_param:g}: {trial_ids.size} trials, "
        f"{args.steps} updates, batch={batch_size}, seed={parameter_bank.seed}, "
        f"device={runtime.JAX_DEVICE}",
        flush=True,
    )
    for layer, path in missing.items():
        started = perf_counter()
        initial_parameters = parameter_bank.get(layer, trial_ids=trial_ids)
        run_batch = runtime.make_vqe_batch_runner(
            layer,
            num_steps=args.steps,
            sample_iterations=(),
            optimizer=optimizer,
            early_stopping=EarlyStoppingConfig(enabled=False),
            record_purity=True,
        )
        energy = np.empty(shape, dtype=np.float64)
        purity = np.empty_like(energy)
        for start in range(0, trial_ids.size, batch_size):
            stop = min(start + batch_size, trial_ids.size)
            parameters = runtime.jnp.asarray(initial_parameters[start:stop])
            parameters, count = runtime._pad_vqe_theta_batch(parameters, batch_size)
            _, batch_energy, _, _, batch_purity = run_batch(parameters)
            batch_energy, batch_purity = runtime.jax.device_get((batch_energy, batch_purity))
            energy[start:stop] = batch_energy[:count]
            purity[start:stop] = batch_purity[:count]
            print(f"L={layer}: {stop}/{trial_ids.size} trials", flush=True)
        _save_trajectory(path, {
            **metadata,
            "depth": layer,
            "step_indices": step_indices,
            "trial_ids": trial_ids,
            "ground_energy": runtime.smallest_eigval,
            "energy": energy,
            "purity": purity,
            "parameter_bank_id": parameter_bank.bank_id,
            "batch_size": batch_size,
            "device": str(runtime.JAX_DEVICE),
        }, layer=layer, metadata=metadata)
        print(f"L={layer}: saved {path.name} ({perf_counter() - started:.1f} s)", flush=True)


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    parser = _build_parser()
    args = parser.parse_args(arguments)
    try:
        args.parameter_seed = resolve_parameter_seed(args.parameter_seed)
    except ValueError as error:
        parser.error(str(error))
    if args.success_tolerance <= 0:
        parser.error("--success-tolerance must be positive.")
    if len(set(args.layers)) != len(args.layers):
        parser.error("--layers must contain distinct depths.")
    if not args.plot_only:
        wsl_returncode = maybe_relaunch_in_wsl(__file__, arguments, args.device)
        if wsl_returncode is not None:
            return wsl_returncode

    root = model.reset_output_dir(args.h_param)
    output_dir = args.output_dir or root / "purity"
    paths = {
        layer: output_dir / "trajectory_data" / f"L{layer:02d}.npz"
        for layer in sorted(args.layers)
    }
    if args.output_dir is None:
        legacy = root / "figures" / "energy" / "optimization_trajectories" / "trajectory_data"
        for layer, path in paths.items():
            if not path.exists() and (legacy / path.name).is_file():
                paths[layer] = legacy / path.name
    metadata = _experiment_metadata(args)
    if not args.plot_only:
        _compute_missing(paths, args, metadata)
    if args.compute_only:
        return 0

    from common.analysis.energy.optimization_trajectory_heatmaps import (
        save_optimization_trajectory_heatmaps,
    )

    trajectories = {}
    ground_energies = set()
    for layer, path in paths.items():
        ground_energy, trajectories[layer] = _read_trajectory(path, layer=layer, metadata=metadata)
        ground_energies.add(ground_energy)
    if len(ground_energies) != 1:
        raise ValueError("Trajectory archives disagree on the ground-state energy.")
    save_optimization_trajectory_heatmaps(
        trajectories,
        ground_energy=ground_energies.pop(),
        output_dir=output_dir,
        step_indices=np.arange(args.steps + 1),
        success_tolerance=args.success_tolerance,
        h_param=args.h_param,
    )
    print(f"Saved {2 * len(paths)} heatmaps in PDF and PNG to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
