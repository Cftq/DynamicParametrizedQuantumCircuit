"""QNG depth/trial sweeps for the existing Cartan circuit state functions.

This module stays lightweight until a stage is called. QNG uses its own
archive and never configures or launches the VQE/QFIM/Hessian pipelines.
"""

from __future__ import annotations

import math
import operator
import os
from pathlib import Path
import tempfile
from types import ModuleType


SYSTEM_WIRES = (0, 1, 2, 3)
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _integer(value, name: str, *, minimum: int = 1, maximum=None) -> int:
    import numpy as np

    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}.") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be <= {maximum}.")
    return parsed


def _finite(value, name: str, *, minimum=None, strict=False) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and (parsed <= minimum if strict else parsed < minimum):
        comparison = ">" if strict else ">="
        raise ValueError(f"{name} must be {comparison} {minimum}.")
    return parsed


def _unitary_common():
    # Importing this module only defines the existing circuit and helpers;
    # configure_unitary_pqc_overparam would additionally set up entire result
    # pipelines and is intentionally unnecessary for this single state map.
    from unitary_pqc import unitary_pqc_overparam_common as common

    if common._PSI_FULL_INIT is None:
        common._PSI_FULL_INIT = common.jnp.zeros(
            2**common.num_total_qubits, dtype=common.COMPLEX_DTYPE,
        ).at[0].set(1.0)
    return common


def _make_reset_runtime():
    """Supply the existing reset model with only its density-kernel context."""
    import jax
    import jax.numpy as jnp
    from dpqc import dpqc_reset_model as model
    from common.numerics.qfim import hermitian

    common = _unitary_common()
    runtime = ModuleType("single_trial_qng_reset_model")
    runtime.jax = jax
    runtime.jnp = jnp
    runtime.REAL_DTYPE = jnp.float64
    runtime._hermitian = hermitian
    runtime.wrap_to_pi = common.wrap_to_pi
    # This helper only performs a local U rho U-dagger update, with wire 0
    # the most significant bit, matching both circuit implementations.
    runtime.apply_unitary_on_rho = common.apply_unitary_on_rho
    runtime._RHO_QUBIT_ZERO = jnp.zeros((2, 2), dtype=jnp.complex128).at[0, 0].set(1.0)
    runtime._RHO_KEEP_INIT = jnp.zeros((32, 32), dtype=jnp.complex128).at[0, 0].set(1.0)
    model._install_reset_model(runtime)
    return runtime


def make_circuit_density(circuit: str, *, layers: int):
    """Return the existing reduced state on wires (0,1,2,3), in that order.

    Call after selecting the JAX device. The reset state sums over every
    measurement outcome through the model's exact Kraus channel; no outcome
    is sampled or postselected. Both models use the existing layer-major
    60-angle order and return a complex128 matrix of shape (16,16).
    """
    layers = _integer(layers, "layers", maximum=2**32 - 1)
    if circuit == "unitary":
        common = _unitary_common()

        def density(theta):
            return common.rho_keep_sequential_unitary_pqc(
                theta, num_layers=layers, keep_wires=SYSTEM_WIRES,
            )

    elif circuit == "reset":
        runtime = _make_reset_runtime()

        def density(theta):
            return runtime.rho_system_sequential_dpqc(theta, n_layer=layers)

    else:
        raise ValueError("circuit must be 'unitary' or 'reset'.")
    return density


def _model_metadata(circuit, layers):
    import numpy as np

    if circuit == "unitary":
        from unitary_pqc import unitary_pqc_model as model
        family = model.ANSATZ_NAME
        model_id = "unitary_pqc_u3_cartan"
    else:
        from dpqc import dpqc_reset_model as model
        family = model.OUTPUT_FAMILY
        model_id = model.MODEL_ID
    names = [
        f"L{layer}_B{block}_{name}"
        for layer in range(1, layers + 1)
        for block in range(model.NUM_BLOCKS)
        for name in model.BLOCK_PARAMETER_NAMES
    ]
    return {
        "ansatz": np.asarray(family),
        "model_id": np.asarray(model_id),
        "output_variant": np.asarray(model.OUTPUT_VARIANT),
        "parameter_names": np.asarray(names),
        "parameter_order": np.asarray(
            "layer-major, then four LAYER_PAIRS blocks, then BLOCK_PARAMETER_NAMES"
        ),
        "layer_pairs": np.asarray(model.LAYER_PAIRS, dtype=np.int64),
        "block_parameter_names": np.asarray(model.BLOCK_PARAMETER_NAMES),
        "num_params_per_layer": np.asarray(60, dtype=np.int64),
    }


def _save_archive(path, arrays):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".qng-", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _archive_path(output):
    path = Path(output).expanduser().resolve()
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(path.suffix + ".npz")
    if path.is_dir():
        raise ValueError(f"QNG output must be a file: {path}")
    for parent in path.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"QNG output parent must be a directory: {parent}")
    return path


def run_qng_stage(
    circuit: str, *, layers=None, steps=None, learning_rate=None,
    regularization=None, tau_rho=None, negative_eigenvalue_tolerance=None,
    jvp_chunk=None, trial_id=None, trial_ids=None, num_runs=None, h_param=None,
    device=None, parameter_seed=None, parameter_bank_dir=None, output=None,
) -> Path:
    """Optimize every selected (depth, trial ID) independently with full QNG.

    ``layers`` accepts one depth or a sequence; omitted selections follow
    config_overparam, as do omitted QNG optimizer settings. Choose exactly one
    of ``num_runs`` (IDs 1..N), a single
    ``trial_id``, or explicit ``trial_ids``. Every initial vector comes from
    the shared parameter bank, never from an earlier optimized trial/depth.

    Trials run sequentially, reusing one derivative evaluator per depth.
    Complete histories (including unregularized F) are saved and released
    after each trial. A sweep additionally saves a compact summary with
    energy histories, relative archive paths, and completion flags. This
    avoids keeping all trials' quadratic-size F histories in memory.

    For one selected pair, return its trial archive (the original API).
    Otherwise return the sweep summary. ``output`` names that returned file;
    All sweep outputs keep trial archives in a sibling <stem>_trials
    directory, separate from standalone trials and other sweep summaries.
    Default summaries and standalone archives stay in numerical_results/qng. GPU selection applies
    to state/derivative evaluation; NumPy spectral algebra/solves use CPU.
    """
    from common import config_overparam as cfg
    from common.runtime.qng_selection import resolve_qng_selection

    if circuit not in ("unitary", "reset"):
        raise ValueError("circuit must be 'unitary' or 'reset'.")
    layer_values, trial_values = resolve_qng_selection(
        layers, num_runs=num_runs, trial_id=trial_id, trial_ids=trial_ids,
    )
    steps = _integer(cfg.QNG_STEPS if steps is None else steps, "steps", minimum=0)
    jvp_chunk = _integer(cfg.QNG_JVP_CHUNK if jvp_chunk is None else jvp_chunk, "jvp_chunk")
    learning_rate = _finite(
        cfg.QNG_LEARNING_RATE if learning_rate is None else learning_rate,
        "learning_rate", minimum=0.0, strict=True,
    )
    regularization = _finite(
        cfg.QNG_REGULARIZATION if regularization is None else regularization,
        "regularization", minimum=0.0, strict=True,
    )
    tau_rho = _finite(cfg.QNG_TAU_RHO if tau_rho is None else tau_rho, "tau_rho", minimum=0.0)
    negative_eigenvalue_tolerance = _finite(
        cfg.QNG_NEGATIVE_EIGENVALUE_TOLERANCE
        if negative_eigenvalue_tolerance is None else negative_eigenvalue_tolerance,
        "negative_eigenvalue_tolerance", minimum=0.0,
    )
    from common.runtime import dpqc_backend
    from common.runtime.shared_parameters import ParameterBank, resolve_parameter_seed

    h_param = _finite(cfg.H_PARAM if h_param is None else h_param, "h_param")
    parameter_seed = resolve_parameter_seed(parameter_seed)
    model_metadata = _model_metadata(circuit, layer_values[0])
    model_directory = (
        _PROJECT_ROOT / "figs" / str(model_metadata["ansatz"].item())
        / "u3_cartan" / f"h_{h_param}"
    ).resolve()
    if circuit == "reset":
        from dpqc import dpqc_reset_model as reset_model

        model_directory = reset_model.reset_output_dir(h_param, root=_PROJECT_ROOT).resolve()
    is_sweep = len(layer_values) * len(trial_values) > 1
    default_filename = (
        "qng_sweep_results.npz" if is_sweep
        else f"qng_L{layer_values[0]}_trial_{trial_values[0]}.npz"
    )
    path = _archive_path(
        model_directory / "numerical_results" / "qng" / default_filename
        if output is None else output
    )
    trial_directory = (
        path.parent / f"{path.stem}_trials" if is_sweep
        else path.parent
    )
    trial_paths = [
        [
            _archive_path(trial_directory / f"qng_L{depth}_trial_{trial}.npz")
            if is_sweep else path
            for trial in trial_values
        ]
        for depth in layer_values
    ]
    if is_sweep and any(
        path.name == trial_path.name for row in trial_paths for trial_path in row
    ):
        raise ValueError("The sweep summary output must not collide with a trial archive.")
    # Other reset stages reject every unidentified archive under this tree,
    # including a QNG-only result. Establish/validate their model marker
    # before producing the first QNG archive so subsequent stages still work.
    if circuit == "reset" and path.is_relative_to(model_directory):
        reset_model._ensure_model_metadata(model_directory, h_param)

    selected = dpqc_backend.resolve_stage_device(device, "qng")
    dpqc_backend.configure_jax_backend(selected)
    from common.runtime.dpqc_precision import ensure_jax_x64

    ensure_jax_x64()
    jax_device = dpqc_backend.initialize_jax_backend()
    import numpy as np
    from common.numerics.hamiltonian import build_H_matrix_jax, hamiltonian_terms
    from common.numerics.qng import make_qng_evaluator, run_qng

    # local_term_to_matrix builds kron(q0,q1,q2,q3), exactly the reduced
    # state's order. h is fixed once for this entire sweep.
    hamiltonian = build_H_matrix_jax(hamiltonian_terms(h_param), 4)
    bank = ParameterBank(parameter_bank_dir, seed=parameter_seed, parameters_per_layer=60)
    shared_arrays = {
        "schema_version": np.asarray(1, dtype=np.int64),
        "optimizer": np.asarray("quantum_natural_gradient"),
        "circuit": np.asarray(circuit),
        "metric": np.asarray("SLD-QFIM"),
        "metric_normalization": np.asarray("F=4*g_FS for pure states; no rescaling"),
        "qfim_history_definition": np.asarray("unregularized F(theta_t), before update t"),
        "update_rule": np.asarray("solve(F + regularization*I, gradient); theta_next=theta-learning_rate*direction"),
        "keep_wires": np.asarray(SYSTEM_WIRES, dtype=np.int64),
        "basis_order": np.asarray("|q0 q1 q2 q3>; q0 most significant bit"),
        "state_dimension": np.asarray(16, dtype=np.int64),
        "steps": np.asarray(steps, dtype=np.int64),
        "h_param": np.asarray(h_param, dtype=np.float64),
        "hamiltonian": np.asarray(hamiltonian, dtype=np.complex128),
        "learning_rate": np.asarray(learning_rate, dtype=np.float64),
        "regularization": np.asarray(regularization, dtype=np.float64),
        "tau_rho": np.asarray(tau_rho, dtype=np.float64),
        "negative_eigenvalue_tolerance": np.asarray(negative_eigenvalue_tolerance, dtype=np.float64),
        "jvp_chunk": np.asarray(jvp_chunk, dtype=np.int64),
        "jax_backend": np.asarray(jax_device.platform),
        "spectral_solve_backend": np.asarray("numpy_cpu_float64"),
        "real_dtype": np.asarray("float64"),
        "complex_dtype": np.asarray("complex128"),
    }
    summary = None
    if is_sweep:
        shape = (len(layer_values), len(trial_values))
        summary = {
            **shared_arrays,
            **{key: value for key, value in model_metadata.items() if key != "parameter_names"},
            **bank.metadata(trial_ids=trial_values),
            "archive_type": np.asarray("qng_sweep_summary"),
            "status": np.asarray("running"),
            "layers": np.asarray(layer_values, dtype=np.int64),
            "num_parameters_by_layer": 60 * np.asarray(layer_values, dtype=np.int64),
            "num_runs": np.asarray(len(trial_values), dtype=np.int64),
            "trial_archive_paths": np.asarray([
                [trial_path.relative_to(path.parent).as_posix() for trial_path in row]
                for row in trial_paths
            ]),
            "energy_history": np.full(shape + (steps + 1,), np.nan, dtype=np.float64),
            "initial_energies": np.full(shape, np.nan, dtype=np.float64),
            "final_energies": np.full(shape, np.nan, dtype=np.float64),
            "completed": np.zeros(shape, dtype=np.bool_),
        }
        # Publish a fresh incomplete summary first: an interrupted rerun
        # must not leave a previous run's 'complete' summary in place.
        _save_archive(path, summary)

    print(
        f"[QNG] {circuit}, layers={list(layer_values)}, trials={len(trial_values)}, "
        f"steps={steps}, h={h_param}; metric=SLD-QFIM, keep={SYSTEM_WIRES}",
        flush=True,
    )
    active_layer, active_trial = layer_values[0], trial_values[0]
    try:
        for layer_index, depth in enumerate(layer_values):
            active_layer, active_trial = depth, trial_values[0]
            rho_fn = make_circuit_density(circuit, layers=depth)
            evaluate = make_qng_evaluator(
                rho_fn, hamiltonian, tau_rho=tau_rho,
                negative_eigenvalue_tolerance=negative_eigenvalue_tolerance,
                jvp_chunk=jvp_chunk,
            )
            model_metadata = _model_metadata(circuit, depth)
            for trial_index, current_trial in enumerate(trial_values):
                active_trial = current_trial
                # Read one initial vector at a time, with identical trial/layer
                # prefix semantics in both circuit families and all depths.
                theta0 = bank.get(depth, trial_ids=[current_trial])[0]
                print(
                    f"[QNG] L={depth}, P={theta0.size}, trial={current_trial} "
                    f"({trial_index + 1}/{len(trial_values)})", flush=True,
                )
                histories = run_qng(
                    theta0, evaluate, steps=steps, learning_rate=learning_rate,
                    regularization=regularization,
                )
                arrays = {
                    **shared_arrays, **histories, **model_metadata,
                    **bank.metadata(trial_ids=[current_trial]),
                    "layers": np.asarray(depth, dtype=np.int64),
                    "num_parameters": np.asarray(theta0.size, dtype=np.int64),
                    "trial_id": np.asarray(current_trial, dtype=np.int64),
                }
                trial_path = trial_paths[layer_index][trial_index]
                _save_archive(trial_path, arrays)
                initial_energy = float(histories["energy_history"][0])
                final_energy = float(histories["energy_history"][-1])
                if summary is not None:
                    summary["energy_history"][layer_index, trial_index] = histories["energy_history"]
                    summary["initial_energies"][layer_index, trial_index] = initial_energy
                    summary["final_energies"][layer_index, trial_index] = final_energy
                    summary["completed"][layer_index, trial_index] = True
                    _save_archive(path, summary)
                # The summary holds only energy scalars/traces, never theta,
                # derivative or F histories from completed trials.
                del arrays, histories, theta0
                print(
                    f"[QNG] E: {initial_energy:.12g} -> {final_energy:.12g}; "
                    f"saved {trial_path}", flush=True,
                )
            del evaluate, rho_fn
    except Exception as error:
        if summary is not None:
            summary["status"] = np.asarray("failed")
            summary["failed_layer"] = np.asarray(active_layer, dtype=np.int64)
            summary["failed_trial_id"] = np.asarray(active_trial, dtype=np.int64)
            summary["error"] = np.asarray(f"{type(error).__name__}: {error}")
            try:
                _save_archive(path, summary)
            except OSError:
                # Preserve the calculation exception if the output disk also
                # fails. The last saved summary still reports an incomplete run.
                pass
        raise
    if summary is not None:
        summary["status"] = np.asarray("complete")
        summary["energy_mean_history"] = np.mean(summary["energy_history"], axis=1)
        summary["energy_std_history"] = np.std(summary["energy_history"], axis=1)
        _save_archive(path, summary)
    return path
