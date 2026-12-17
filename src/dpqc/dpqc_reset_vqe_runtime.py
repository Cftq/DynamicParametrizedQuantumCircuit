#!/usr/bin/env python
# coding: utf-8
"""Reset-DPQC VQE numerical runtime.

Numerical kernels retained from the former split DPQC stage; the fixed-reset
60-angle model is installed by dpqc_reset_model. Use the reset entry point.
"""

import argparse
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Tuple


# Shared configuration and helpers live in src/common.
_MODULE_DIR = Path(__file__).resolve().parent
_SRC_DIR = _MODULE_DIR.parent
for _path in (_MODULE_DIR, _SRC_DIR):
    _path_string = str(_path)
    if _path_string not in sys.path:
        sys.path.insert(0, _path_string)


from common import config_overparam as cfg
import dpqc_reset_model as reset_model
from common.runtime.shared_parameters import ParameterBank
from common.runtime.vqe_early_stopping import (
    EarlyStoppingConfig,
    make_early_stopping_batch_runner,
)

_CLI_ARGS = argparse.Namespace(
    h_param=float(cfg.H_PARAM),
    vqe_batch_size=int(getattr(cfg, "VQE_BATCH_SIZE", 5)),
    device=None,
)
from common.runtime.dpqc_backend import (
    configure_jax_backend,
    effective_vqe_batch_size,
    initialize_jax_backend,
)


REQUESTED_VQE_BATCH_SIZE = int(_CLI_ARGS.vqe_batch_size)
RUN_VQE_STAGE = True
RUN_QFIM_STAGE = False

# ------------------------------------------------------------
# IMPORTANT: env vars should be set BEFORE importing jax
# ------------------------------------------------------------
configure_jax_backend(_CLI_ARGS.device)

import jax

JAX_DEVICE = initialize_jax_backend()

import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc
from tqdm.auto import tqdm

jax.config.update("jax_enable_x64", True)

# The shared Hamiltonian helper obtains Pauli tensors from TensorCircuit.
# Preserve its historical JAX/complex128 backend; no circuit is constructed or
# drawn in this VQE script.
tc.set_backend("jax")
tc.set_dtype("complex128")

REAL_DTYPE = jnp.float64
COMPLEX_DTYPE = jnp.complex128
NP_REAL_DTYPE = np.float64
NP_COMPLEX_DTYPE = np.complex128
NP_INT_DTYPE = np.int64

from common.numerics.dpqc_density_kernels import apply_rz_density, apply_rxx_density

# Avoid the many tiny matrix products of generic gate conjugation on a GPU.
# The elementwise formulas implement exactly the same Rz and Rxx unitaries.
_density_kernel_request = os.environ.get("DPQC_DENSITY_KERNEL", "auto")
if _density_kernel_request not in ("auto", "generic", "elementwise"):
    raise ValueError("DPQC_DENSITY_KERNEL must be auto, generic, or elementwise.")
USE_ELEMENTWISE_DENSITY_KERNELS = (
    _density_kernel_request == "elementwise"
    or (_density_kernel_request == "auto" and getattr(JAX_DEVICE, "platform", None) == "gpu")
)
DENSITY_KERNEL = "elementwise" if USE_ELEMENTWISE_DENSITY_KERNELS else "generic"
print(f"[DPQC] Full5 density kernel: {DENSITY_KERNEL}", flush=True)

from common.numerics.dpqc_overparam_common import (
    _thr_tag,
    build_dpqc_vqe_optimizer,
    build_H_matrix_jax,
    build_layer_list,
    dpqc_vqe_optimizer_display_name,
    hamiltonian_terms,
    load_npz_result,
    normalize_dpqc_vqe_optimizer_name,
    rho_zero_state,
    threshold_psd_eigvals_for_rank,
)

# ============================================================
# Shared constants / helpers
# ============================================================
num_system_qubits = 5
h_param = float(_CLI_ARGS.h_param)
tolerance = cfg.TOLERANCE
steps = cfg.STEPS
num_runs = int(cfg.NUM_RUNS)
if RUN_VQE_STAGE and num_runs <= 0:
    raise ValueError("cfg.NUM_RUNS must be a positive integer.")
VQE_BATCH_SIZE = effective_vqe_batch_size(REQUESTED_VQE_BATCH_SIZE, num_runs)
VQE_STATE_REPRESENTATION = getattr(cfg, "VQE_STATE_REPRESENTATION", "reduced4")
if VQE_STATE_REPRESENTATION not in ("full5", "reduced4"):
    raise ValueError("VQE_STATE_REPRESENTATION must be full5 or reduced4.")
lr = cfg.LEARNING_RATE
vqe_optimizer_name = normalize_dpqc_vqe_optimizer_name(
    getattr(cfg, "DPQC_VQE_OPTIMIZER", "adam")
)
success_probability_thresholds = np.asarray(
    cfg.SUCCESS_PROBABILITY_THRESHOLDS,
    dtype=NP_REAL_DTYPE,
)

# Optimization-history sampling points saved for downstream diagnostics.
eps = 1e-12
sample_every = cfg.SAMPLE_EVERY

# Store optimized-path parameters at these iterations for the QFIM stage.
# We intentionally use iteration 1 instead of iteration 0 because the
# user request is for optimized-path parameters at
#   1, 1000, 2000, ..., 10000.
sample_iters = np.asarray(
    [1] + list(range(sample_every, steps + 1, sample_every)),
    dtype=NP_INT_DTYPE,
)

sample_iters = sample_iters[
    (sample_iters >= 1) & (sample_iters <= steps)
]

sample_iters = np.unique(sample_iters).astype(NP_INT_DTYPE)
sample_iter_set = set(int(t) for t in sample_iters.tolist())

NUM_BLOCKS = 4
PARAMS_PER_BLOCK = reset_model.PARAMS_PER_BLOCK
EXTRA_PARAMS_PER_LAYER = 0
n_param_per_layer = NUM_BLOCKS * PARAMS_PER_BLOCK + EXTRA_PARAMS_PER_LAYER

TOP, LEFT, RIGHT, BOTTOM, ANC_CENTER = 0, 1, 2, 3, 4

LAYER_PAIRS = (
    (LEFT, BOTTOM),
    (RIGHT, BOTTOM),
    (TOP, RIGHT),
    (TOP, ANC_CENTER),
)

RED4_COLOR = "blue"

# Reduced-system QFIM identifiers used in filenames and figure titles.
# Define these near the top so later cells/sections cannot hit NameError.
keep_key = "keep0123"
keep_label = "Reduced (0,1,2,3)"
keep_key_5 = "keep01234"
keep_label_5 = "Reduced (0,1,2,3,4)"


def jax_to_np(x, dtype=None):
    return np.asarray(jax.device_get(x), dtype=dtype)


# ==============================
# Hamiltonian & ground truth
# ==============================
H_terms = tuple(hamiltonian_terms(h_param))

H_matrix = build_H_matrix_jax(H_terms, num_system_qubits)

smallest_eigval = float(
    np.linalg.eigvalsh(np.array(H_matrix, dtype=NP_COMPLEX_DTYPE)).min().real
)


# ==============================
# Parameter wrapping
# ==============================
@jax.jit
def wrap_to_pi(x: jnp.ndarray) -> jnp.ndarray:
    two_pi = jnp.asarray(2.0 * jnp.pi, dtype=x.dtype)
    return (x + jnp.pi) % two_pi - jnp.pi


# ============================================================
# Sequential Kraus-channel machinery
# ============================================================
X2 = jnp.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)
_RHO_QUBIT_ZERO = jnp.array([[1, 0], [0, 0]], dtype=COMPLEX_DTYPE)


def apply_unitary_on_rho(
    rho: jnp.ndarray,
    U: jnp.ndarray,
    wires,
    k: int,
) -> jnp.ndarray:
    wires = tuple(int(w) for w in wires)
    m = len(wires)

    assert U.shape == (2**m, 2**m)

    others = [i for i in range(k) if i not in wires]
    perm = list(wires) + others + [w + k for w in wires] + [o + k for o in others]

    inv_perm = [0] * (2 * k)
    for i, a in enumerate(perm):
        inv_perm[a] = i

    rho_p = jnp.transpose(jnp.reshape(rho, (2,) * (2 * k)), perm)

    dk = 2**m
    dr = 2 ** (k - m)
    rho_p = jnp.reshape(rho_p, (dk, dr, dk, dr))

    rho1 = jnp.einsum("ij,jrks->irks", U, rho_p)
    rho2 = jnp.einsum("irps,bp->irbs", rho1, jnp.conjugate(U))

    rho2 = jnp.reshape(
        rho2,
        (2,) * m + (2,) * (k - m) + (2,) * m + (2,) * (k - m),
    )

    return jnp.reshape(jnp.transpose(rho2, inv_perm), (2**k, 2**k))


def _hermitian(a: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (a + jnp.conjugate(a.T))


_RHO_KEEP_INIT = rho_zero_state(num_system_qubits, dtype=COMPLEX_DTYPE)


@jax.jit
def energy_from_rho_keep(rho_keep: jnp.ndarray) -> jnp.ndarray:
    return jnp.real(jnp.einsum("ij,ji->", rho_keep, H_matrix))


def partial_trace_one_qubit(
    rho: jnp.ndarray,
    n_qubits: int,
    trace_wire: int,
) -> jnp.ndarray:
    n_qubits = int(n_qubits)
    trace_wire = int(trace_wire)

    if not 0 <= trace_wire < n_qubits:
        raise ValueError("trace_wire out of range.")

    keep = [i for i in range(n_qubits) if i != trace_wire]
    perm = keep + [trace_wire] + [i + n_qubits for i in keep] + [
        trace_wire + n_qubits
    ]

    rho_p = jnp.transpose(jnp.reshape(rho, (2,) * (2 * n_qubits)), perm)

    dim_keep = 2 ** (n_qubits - 1)
    rho_p = jnp.reshape(rho_p, (dim_keep, 2, dim_keep, 2))

    return rho_p[:, 0, :, 0] + rho_p[:, 1, :, 1]


def rho4_from_rho5(rho5: jnp.ndarray) -> jnp.ndarray:
    """Trace wire 4 from rho5, preserving any leading batch dimensions."""
    rho5 = jnp.asarray(rho5)
    expected_shape = (2**num_system_qubits, 2**num_system_qubits)
    if rho5.ndim < 2 or tuple(rho5.shape[-2:]) != expected_shape:
        raise ValueError(
            "rho5 must end in density-matrix dimensions "
            f"{expected_shape}, got {rho5.shape}."
        )

    dim_keep = 2 ** (num_system_qubits - 1)
    rho5_tensor = jnp.reshape(
        rho5,
        rho5.shape[:-2] + (dim_keep, 2, dim_keep, 2),
    )

    # The final two-dimensional axes are ket/bra wire 4.  This works for both
    # rho5 with shape (32, 32) and d_rho5 chunks with shape (B, 32, 32).
    return jnp.trace(rho5_tensor, axis1=-3, axis2=-1)


# ------------------------------------------------------------
# Layer schedules
# ------------------------------------------------------------
vqe_dense_until_layer = cfg.VQE_DENSE_UNTIL_LAYER
vqe_max_layer = cfg.VQE_MAX_LAYER
vqe_sparse_step = cfg.VQE_SPARSE_STEP

vqe_layer_list = build_layer_list(
    vqe_max_layer,
    vqe_dense_until_layer,
    vqe_sparse_step,
)

qfim_dense_until_layer = cfg.DPQC_QFIM_DENSE_UNTIL_LAYER
qfim_max_layer = cfg.DPQC_QFIM_MAX_LAYER
qfim_sparse_step = cfg.DPQC_QFIM_SPARSE_STEP

qfim_layer_list = build_layer_list(
    qfim_max_layer,
    qfim_dense_until_layer,
    qfim_sparse_step,
)

if RUN_VQE_STAGE and not vqe_layer_list:
    raise ValueError(
        "vqe_layer_list is empty. Check vqe_max_layer, "
        "vqe_dense_until_layer, and vqe_sparse_step."
    )

if RUN_QFIM_STAGE and not qfim_layer_list:
    raise ValueError(
        "qfim_layer_list is empty. Check DPQC_QFIM_MAX_LAYER, "
        "DPQC_QFIM_DENSE_UNTIL_LAYER, and DPQC_QFIM_SPARSE_STEP."
    )

save_dir = str(reset_model.reset_output_dir(h_param))

energy_fig_dir = os.path.join(save_dir, "energy_figures")
qfim_fig_dir = os.path.join(save_dir, "qfim_figures")
numerical_results_dir = os.path.join(save_dir, "numerical_results")
energy_results_dir = os.path.join(numerical_results_dir, "energy")
qfim_results_dir = os.path.join(numerical_results_dir, "qfim")


def save_npz_result(outpath: str, **arrays) -> None:
    outdir = os.path.dirname(outpath)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    np.savez(outpath, **arrays)


def _layer_arrays_for_npz(data_by_layer: dict, suffix: str) -> dict:
    return {
        f"L{int(L)}_{suffix}": np.asarray(arr)
        for L, arr in data_by_layer.items()
    }


def _finite_mean_sem(values, *, axis=0):
    """Return finite-value mean, sample SEM, and contributing counts."""
    values = np.asarray(values, dtype=NP_REAL_DTYPE)
    values = np.moveaxis(values, axis, 0)
    output_shape = values.shape[1:]
    means = np.full(output_shape, np.nan, dtype=NP_REAL_DTYPE)
    sems = np.full(output_shape, np.nan, dtype=NP_REAL_DTYPE)
    counts = np.zeros(output_shape, dtype=NP_INT_DTYPE)

    for output_index in np.ndindex(output_shape):
        sample = values[(slice(None),) + output_index]
        sample = sample[np.isfinite(sample)]
        count = int(sample.size)
        counts[output_index] = count
        if count:
            means[output_index] = NP_REAL_DTYPE(np.mean(sample))
        if count > 1:
            sems[output_index] = NP_REAL_DTYPE(
                np.std(sample, ddof=1) / np.sqrt(count)
            )

    return means, sems, counts


def _multiple_tolerance_success_statistics(
    final_energies_by_layer,
    *,
    layers,
    thresholds,
    ground_energy,
    num_trials,
):
    """Compute final-energy success statistics at several error thresholds.

    The trial error is clipped only from below,
    ``max(E_final - E0, 0)``, and threshold equality counts as success.
    """
    layers = np.asarray(layers, dtype=NP_INT_DTYPE)
    thresholds = np.asarray(thresholds, dtype=NP_REAL_DTYPE)
    ground_energy = NP_REAL_DTYPE(ground_energy)
    num_trials = int(num_trials)

    if layers.ndim != 1 or layers.size == 0:
        raise ValueError("layers must be a non-empty one-dimensional array.")
    if np.unique(layers).size != layers.size:
        raise ValueError("layers must not contain duplicates.")
    if thresholds.ndim != 1 or thresholds.size == 0:
        raise ValueError("thresholds must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(thresholds)) or np.any(thresholds <= 0.0):
        raise ValueError("All success-probability thresholds must be finite and positive.")
    if np.any(np.diff(thresholds) >= 0.0):
        raise ValueError(
            "Success-probability thresholds must be strictly decreasing."
        )
    if not np.isfinite(ground_energy):
        raise ValueError("ground_energy must be finite.")
    if num_trials <= 0:
        raise ValueError("num_trials must be positive.")

    final_energies = np.stack(
        [
            np.asarray(final_energies_by_layer[int(layer)], dtype=NP_REAL_DTYPE)
            for layer in layers
        ],
        axis=0,
    )
    expected_energy_shape = (layers.size, num_trials)
    if final_energies.shape != expected_energy_shape:
        raise ValueError(
            "Final-energy matrix has shape "
            f"{final_energies.shape}; expected {expected_energy_shape} "
            "(one final energy per independent trial and layer)."
        )
    if not np.all(np.isfinite(final_energies)):
        raise ValueError("All final energies must be finite.")

    raw_final_energy_errors = final_energies - ground_energy
    final_energy_errors = np.maximum(raw_final_energy_errors, 0.0)
    success_indicators = (
        final_energy_errors[:, :, None] <= thresholds[None, None, :]
    ).astype(NP_INT_DTYPE)
    success_counts = np.sum(
        success_indicators,
        axis=1,
        dtype=NP_INT_DTYPE,
    )
    success_probabilities = (
        success_counts.astype(NP_REAL_DTYPE) / NP_REAL_DTYPE(num_trials)
    )

    expected_indicator_shape = (
        layers.size,
        num_trials,
        thresholds.size,
    )
    expected_summary_shape = (layers.size, thresholds.size)
    if success_indicators.shape != expected_indicator_shape:
        raise AssertionError(
            "Success-indicator shape mismatch: "
            f"{success_indicators.shape} != {expected_indicator_shape}."
        )
    if success_counts.shape != expected_summary_shape:
        raise AssertionError(
            "Success-count shape mismatch: "
            f"{success_counts.shape} != {expected_summary_shape}."
        )
    if success_probabilities.shape != expected_summary_shape:
        raise AssertionError(
            "Success-probability shape mismatch: "
            f"{success_probabilities.shape} != {expected_summary_shape}."
        )
    if not np.array_equal(
        success_counts,
        np.sum(success_indicators, axis=1, dtype=NP_INT_DTYPE),
    ):
        raise AssertionError("Success counts do not equal the indicator sums.")
    if not np.array_equal(
        success_probabilities,
        success_counts.astype(NP_REAL_DTYPE) / NP_REAL_DTYPE(num_trials),
    ):
        raise AssertionError(
            "Success probabilities do not equal success_counts / num_trials."
        )
    if np.any(np.diff(success_indicators, axis=2) > 0):
        raise AssertionError(
            "Indicators must be nonincreasing for decreasing thresholds."
        )
    if np.any(np.diff(success_probabilities, axis=1) > 0.0):
        raise AssertionError(
            "Success probabilities must be nonincreasing for decreasing thresholds."
        )

    return {
        "layers": layers,
        "thresholds": thresholds,
        "num_trials": np.asarray(num_trials, dtype=NP_INT_DTYPE),
        "ground_energy": np.asarray(ground_energy, dtype=NP_REAL_DTYPE),
        "final_energies": final_energies,
        "raw_final_energy_errors": raw_final_energy_errors,
        "final_energy_errors": final_energy_errors,
        "success_indicators": success_indicators,
        "success_counts": success_counts,
        "success_probabilities": success_probabilities,
    }


# ============================================================
# VQE optimization: compute and save numerical results
# ============================================================
vqe_optimization_result_path = os.path.join(
    energy_results_dir,
    "vqe_optimization_histories.npz",
)


def _vqe_sample_slot_by_iteration(
    num_steps: int,
    sample_iterations,
) -> np.ndarray:
    """Map an optimization iteration to its fixed sample-buffer slot."""
    num_steps = int(num_steps)
    sample_iterations = np.asarray(sample_iterations, dtype=NP_INT_DTYPE)

    if num_steps < 0:
        raise ValueError("num_steps must be nonnegative.")
    if sample_iterations.ndim != 1:
        raise ValueError("sample_iterations must be one-dimensional.")
    if np.unique(sample_iterations).size != sample_iterations.size:
        raise ValueError("sample_iterations must not contain duplicates.")
    if np.any(sample_iterations < 0) or np.any(sample_iterations > num_steps):
        raise ValueError(
            "sample_iterations must lie in the inclusive range "
            f"[0, {num_steps}]."
        )

    slot_by_iteration = np.full(num_steps + 1, -1, dtype=np.int32)
    slot_by_iteration[sample_iterations] = np.arange(
        sample_iterations.size,
        dtype=np.int32,
    )
    return slot_by_iteration


def make_vqe_energy_function(
    current_layer: int, *, state_representation=None, hamiltonian_matrix=None,
    record_purity=False,
):
    """Evaluate energy and, when requested, final reduced-system purity."""
    representation = (
        VQE_STATE_REPRESENTATION
        if state_representation is None else state_representation
    )
    if representation == "full5":
        def energy_fn(theta):
            rho = rho_keep_sequential_dpqc(theta, n_layer=current_layer)
            if hamiltonian_matrix is None:
                energy = energy_from_rho_keep(rho)
            else:
                energy = jnp.real(jnp.einsum("ij,ji->", rho, hamiltonian_matrix))
            if record_purity:
                rho_system = rho4_from_rho5(rho)
                return energy, jnp.real(jnp.einsum("ij,ji->", rho_system, rho_system))
            return energy
    elif representation == "reduced4":
        # H acts only on wires 0..3, so H5 = H4 tensor I_center.
        matrix = H_matrix if hamiltonian_matrix is None else hamiltonian_matrix
        h_system = matrix.reshape((16, 2, 16, 2))[:, 0, :, 0]

        def energy_fn(theta):
            rho = rho_system_sequential_dpqc(theta, n_layer=current_layer)
            energy = jnp.real(jnp.einsum("ij,ji->", h_system, rho))
            if record_purity:
                return energy, jnp.real(jnp.einsum("ij,ji->", rho, rho))
            return energy
    else:
        raise ValueError("state_representation must be full5 or reduced4.")
    return energy_fn


def make_vqe_batch_runner(
    current_layer: int,
    *,
    num_steps: int,
    sample_iterations,
    optimizer,
    state_representation=None,
    early_stopping=None,
    return_stop_info=False,
    record_purity=False,
):
    """Build parallel execution, optionally appending a purity trace."""
    current_layer = int(current_layer)
    num_steps = int(num_steps)
    _vqe_sample_slot_by_iteration(
        num_steps,
        sample_iterations,
    )
    energy_fn = make_vqe_energy_function(
        current_layer, state_representation=state_representation,
        record_purity=record_purity,
    )
    return make_early_stopping_batch_runner(
        energy_fn=energy_fn,
        wrap_fn=lambda theta: wrap_theta_periodic_only(
            theta, n_layer=current_layer,
        ),
        optimizer=optimizer,
        num_steps=num_steps,
        sample_iterations=sample_iterations,
        config=(
            EarlyStoppingConfig.from_config(cfg)
            if early_stopping is None else early_stopping
        ),
        history_includes_endpoint=True,
        return_stop_info=return_stop_info,
        record_auxiliary=record_purity,
    )


def _pad_vqe_theta_batch(
    theta_batch: jnp.ndarray,
    batch_size: int,
) -> Tuple[jnp.ndarray, int]:
    """Pad a final partial batch without changing any valid vmap lane."""
    batch_size = int(batch_size)
    valid_count = int(theta_batch.shape[0])

    if not 1 <= valid_count <= batch_size:
        raise ValueError(
            f"Expected between 1 and {batch_size} runs, got {valid_count}."
        )
    if valid_count == batch_size:
        return theta_batch, valid_count

    padding = jnp.repeat(
        theta_batch[-1:, :],
        repeats=batch_size - valid_count,
        axis=0,
    )
    return jnp.concatenate((theta_batch, padding), axis=0), valid_count


def _run_vqe_optimization(*, parameter_seed=None, parameter_bank_dir=None):
    """Run VQE up to convergence or its step budget and save fixed-size histories."""
    early_stopping = EarlyStoppingConfig.from_config(cfg)
    parameter_bank = ParameterBank(
        parameter_bank_dir, seed=parameter_seed,
        parameters_per_layer=n_param_per_layer,
    )
    theta_initial_by_layer = {}
    optimizer = build_dpqc_vqe_optimizer(vqe_optimizer_name, lr)
    print(
        "VQE optimizer: "
        f"{dpqc_vqe_optimizer_display_name(vqe_optimizer_name)} "
        f"(learning_rate={float(lr):g})"
    )
    print(
        f"VQE batch size: {VQE_BATCH_SIZE} "
        f"(requested={REQUESTED_VQE_BATCH_SIZE}, trials={num_runs})"
    )
    print(f"VQE state representation: {VQE_STATE_REPRESENTATION}")
    print(f"VQE execution: {early_stopping.execution_mode}")
    print(
        f"VQE budget: {steps} maximum updates per trial; "
        f"{len(vqe_layer_list)} layers; h={h_param:g}",
        flush=True,
    )

    theta_history = {}
    ancilla_p1_stats_by_layer = {}
    final_theta_periodic_only_rmsdist_by_layer = {}
    energy_traces_by_layer = {}
    purity_traces_by_layer = {}
    grad_norm_traces_by_layer = {}
    theta_sample_traces_by_layer = {}
    stop_steps_by_layer = {}
    stopped_early_by_layer = {}
    success_rates_history = {}
    final_stats = {
        "layer": [],
        "success_rate": [],
        "mean_energy": [],
        "std_energy": [],
    }

    for current_layer in tqdm(
        vqe_layer_list,
        desc="Layers (VQE)",
        unit="layer",
    ):
        n_total_params = n_param_per_layer * current_layer
        run_vqe_batch = make_vqe_batch_runner(
            current_layer,
            num_steps=steps,
            sample_iterations=sample_iters,
            optimizer=optimizer,
            early_stopping=early_stopping,
            return_stop_info=True,
            record_purity=True,
        )

        initial_theta = parameter_bank.get(current_layer, num_runs)
        theta_initial_by_layer[current_layer] = initial_theta.copy()
        theta_initial_runs = jnp.asarray(initial_theta, dtype=REAL_DTYPE)

        output_dtypes = (NP_REAL_DTYPE,) * 4 + (NP_INT_DTYPE, np.bool_, NP_REAL_DTYPE)
        output_parts = tuple([] for _ in output_dtypes)
        batch_starts = range(0, num_runs, VQE_BATCH_SIZE)

        for batch_start in tqdm(
            batch_starts,
            total=(num_runs + VQE_BATCH_SIZE - 1) // VQE_BATCH_SIZE,
            desc=f"Run batches (L={current_layer}, batch={VQE_BATCH_SIZE})",
            unit="batch",
            leave=False,
        ):
            batch_end = min(batch_start + VQE_BATCH_SIZE, num_runs)
            theta_batch = theta_initial_runs[batch_start:batch_end]
            valid_count = batch_end - batch_start
            if not early_stopping.enabled:
                theta_batch, valid_count = _pad_vqe_theta_batch(
                    theta_batch, VQE_BATCH_SIZE,
                )

            # Parallel intervals remain on the device; the runner removes
            # stopped trials between intervals. Transfer full histories once.
            host_outputs = jax.device_get(run_vqe_batch(theta_batch))
            for parts, values, dtype in zip(output_parts, host_outputs, output_dtypes):
                parts.append(
                    np.asarray(
                        values[:valid_count],
                        dtype=dtype,
                    )
                )

        (
            theta_final_data,
            energy_data,
            gradnorm_data,
            theta_sample_data,
            stop_steps_data,
            stopped_early_data,
            purity_data,
        ) = (
            np.concatenate(parts, axis=0)
            for parts in output_parts
        )

        expected_shapes = (
            (num_runs, n_total_params),
            (num_runs, steps + 1),
            (num_runs, steps + 1),
            (num_runs, sample_iters.size, n_total_params),
            (num_runs,),
            (num_runs,),
            (num_runs, steps + 1),
        )
        actual_shapes = tuple(
            array.shape
            for array in (
                theta_final_data,
                energy_data,
                gradnorm_data,
                theta_sample_data,
                stop_steps_data,
                stopped_early_data,
                purity_data,
            )
        )
        if actual_shapes != expected_shapes:
            raise AssertionError(
                f"Unexpected VQE output shapes for L={current_layer}: "
                f"{actual_shapes} != {expected_shapes}."
            )

        best_final_theta = None
        best_final_energy = np.inf
        for run_index in range(num_runs):
            final_energy = energy_data[run_index, -1]
            if final_energy < best_final_energy:
                best_final_energy = final_energy
                best_final_theta = theta_final_data[run_index].copy()

        if best_final_theta is None:
            raise FloatingPointError(
                f"No finite final VQE energy was produced for L={current_layer}."
            )

        theta_history[current_layer] = theta_final_data
        theta_runs_jnp = jnp.asarray(theta_final_data, dtype=REAL_DTYPE)
        theta_ref_jnp = jnp.asarray(best_final_theta, dtype=REAL_DTYPE)

        d_theta_runs = jax.vmap(
            lambda th: rms_theta_distance_periodic_only(
                th,
                theta_ref_jnp,
                n_layer=current_layer,
            )
        )(theta_runs_jnp)

        final_theta_periodic_only_rmsdist_by_layer[current_layer] = (
            jax_to_np(d_theta_runs, dtype=NP_REAL_DTYPE)
        )
        energy_traces_by_layer[current_layer] = energy_data
        purity_traces_by_layer[current_layer] = purity_data
        grad_norm_traces_by_layer[current_layer] = gradnorm_data
        theta_sample_traces_by_layer[current_layer] = theta_sample_data
        stop_steps_by_layer[current_layer] = stop_steps_data
        stopped_early_by_layer[current_layer] = stopped_early_data
        print(
            f"L={current_layer}: {int(np.sum(stopped_early_data))}/{num_runs} "
            f"runs converged early; updates {int(np.min(stop_steps_data))}"
            f"..{int(np.max(stop_steps_data))} (budget={steps})",
            flush=True,
        )

        p1_runs = jax_to_np(
            jax.jit(
                jax.vmap(
                    lambda th: ancilla_p1_sequential_dpqc(
                        th,
                        n_layer=current_layer,
                    )
                )
            )(theta_runs_jnp),
            dtype=NP_REAL_DTYPE,
        )
        anc_ids = np.arange(
            num_system_qubits,
            num_system_qubits + current_layer,
            dtype=NP_INT_DTYPE,
        )
        ancilla_p1_stats_by_layer[current_layer] = {
            "ancilla_qubits": anc_ids.copy(),
            "p1_runs": p1_runs,
            "mean": np.mean(p1_runs, axis=0),
            "var": np.var(p1_runs, axis=0, ddof=0),
            "std": np.std(p1_runs, axis=0, ddof=0),
        }

        mean_trace = np.mean(energy_data, axis=0)
        std_trace = np.std(energy_data, axis=0)
        success_rate_per_step = np.mean(
            np.abs(energy_data - smallest_eigval) <= tolerance,
            axis=0,
        )
        success_rates_history[current_layer] = success_rate_per_step
        final_stats["layer"].append(current_layer)
        final_stats["success_rate"].append(success_rate_per_step[-1])
        final_stats["mean_energy"].append(mean_trace[-1])
        final_stats["std_energy"].append(std_trace[-1])

    save_npz_result(
        vqe_optimization_result_path,
        **parameter_bank.metadata(num_runs),
        **early_stopping.metadata(),
        history_includes_endpoint=np.asarray(True, dtype=np.bool_),
        **_layer_arrays_for_npz(stop_steps_by_layer, "stop_steps"),
        **_layer_arrays_for_npz(stopped_early_by_layer, "stopped_early"),
        **_layer_arrays_for_npz(
            {layer: values[:, -1] for layer, values in energy_traces_by_layer.items()},
            "final_energies",
        ),
        **_layer_arrays_for_npz(theta_initial_by_layer, "theta_initial"),
        h_param=np.asarray(h_param, dtype=NP_REAL_DTYPE),
        tolerance=np.asarray(tolerance, dtype=NP_REAL_DTYPE),
        steps=np.asarray(steps, dtype=NP_INT_DTYPE),
        num_runs=np.asarray(num_runs, dtype=NP_INT_DTYPE),
        vqe_batch_size=np.asarray(VQE_BATCH_SIZE, dtype=NP_INT_DTYPE),
        requested_vqe_batch_size=np.asarray(
            REQUESTED_VQE_BATCH_SIZE, dtype=NP_INT_DTYPE,
        ),
        optimizer_name=np.asarray(vqe_optimizer_name),
        vqe_state_representation=np.asarray(VQE_STATE_REPRESENTATION),
        lr=np.asarray(lr, dtype=NP_REAL_DTYPE),
        smallest_eigval=np.asarray(
            smallest_eigval,
            dtype=NP_REAL_DTYPE,
        ),
        sample_every=np.asarray(sample_every, dtype=NP_INT_DTYPE),
        sample_iters=np.asarray(sample_iters, dtype=NP_INT_DTYPE),
        vqe_layers=np.asarray(vqe_layer_list, dtype=NP_INT_DTYPE),
        qfim_layers=np.asarray(qfim_layer_list, dtype=NP_INT_DTYPE),
        final_stats_layer=np.asarray(
            final_stats["layer"],
            dtype=NP_INT_DTYPE,
        ),
        final_stats_success_rate=np.asarray(
            final_stats["success_rate"],
            dtype=NP_REAL_DTYPE,
        ),
        final_stats_mean_energy=np.asarray(
            final_stats["mean_energy"],
            dtype=NP_REAL_DTYPE,
        ),
        final_stats_std_energy=np.asarray(
            final_stats["std_energy"],
            dtype=NP_REAL_DTYPE,
        ),
        **_layer_arrays_for_npz(energy_traces_by_layer, "energy_traces"),
        **_layer_arrays_for_npz(purity_traces_by_layer, "purity_traces"),
        **_layer_arrays_for_npz(
            grad_norm_traces_by_layer,
            "grad_norm_traces",
        ),
        **_layer_arrays_for_npz(theta_history, "theta_final"),
        **_layer_arrays_for_npz(
            theta_sample_traces_by_layer,
            "theta_samples",
        ),
        **_layer_arrays_for_npz(success_rates_history, "success_rates"),
        **_layer_arrays_for_npz(
            final_theta_periodic_only_rmsdist_by_layer,
            "theta_rmsdist",
        ),
        **{
            f"L{int(layer)}_ancilla_qubits": data["ancilla_qubits"]
            for layer, data in ancilla_p1_stats_by_layer.items()
        },
        **{
            f"L{int(layer)}_ancilla_p1_runs": data["p1_runs"]
            for layer, data in ancilla_p1_stats_by_layer.items()
        },
        **{
            f"L{int(layer)}_ancilla_p1_mean": data["mean"]
            for layer, data in ancilla_p1_stats_by_layer.items()
        },
        **{
            f"L{int(layer)}_ancilla_p1_var": data["var"]
            for layer, data in ancilla_p1_stats_by_layer.items()
        },
        **{
            f"L{int(layer)}_ancilla_p1_std": data["std"]
            for layer, data in ancilla_p1_stats_by_layer.items()
        },
    )

    final_energies_by_layer = {
        int(layer): np.asarray(
            energy_traces_by_layer[int(layer)][:, -1],
            dtype=NP_REAL_DTYPE,
        )
        for layer in vqe_layer_list
    }
    multiple_tolerance_success = _multiple_tolerance_success_statistics(
        final_energies_by_layer,
        layers=vqe_layer_list,
        thresholds=success_probability_thresholds,
        ground_energy=smallest_eigval,
        num_trials=num_runs,
    )
    multiple_tolerance_success_result_path = os.path.join(
        energy_results_dir,
        "vqe_success_probability_multiple_tolerances.npz",
    )

    save_npz_result(
        multiple_tolerance_success_result_path,
        **parameter_bank.metadata(num_runs),
        **early_stopping.metadata(),
        **_layer_arrays_for_npz(stop_steps_by_layer, "stop_steps"),
        **_layer_arrays_for_npz(stopped_early_by_layer, "stopped_early"),
        stop_steps=np.stack([stop_steps_by_layer[layer] for layer in vqe_layer_list]),
        stopped_early=np.stack([stopped_early_by_layer[layer] for layer in vqe_layer_list]),
        h_param=np.asarray(h_param, dtype=NP_REAL_DTYPE),
        final_iteration=np.asarray(steps, dtype=NP_INT_DTYPE),
        optimizer_name=np.asarray(vqe_optimizer_name),
        lr=np.asarray(lr, dtype=NP_REAL_DTYPE),
        layers=multiple_tolerance_success["layers"],
        thresholds=multiple_tolerance_success["thresholds"],
        tolerances=multiple_tolerance_success["thresholds"],
        num_trials=multiple_tolerance_success["num_trials"],
        num_runs=multiple_tolerance_success["num_trials"],
        R=multiple_tolerance_success["num_trials"],
        trial_indices=np.arange(1, num_runs + 1, dtype=NP_INT_DTYPE),
        ground_energy=multiple_tolerance_success["ground_energy"],
        smallest_eigval=multiple_tolerance_success["ground_energy"],
        final_energies=multiple_tolerance_success["final_energies"],
        raw_final_energies=multiple_tolerance_success["final_energies"],
        raw_final_energy_errors=multiple_tolerance_success[
            "raw_final_energy_errors"
        ],
        final_energy_errors=multiple_tolerance_success[
            "final_energy_errors"
        ],
        success_indicators=multiple_tolerance_success[
            "success_indicators"
        ],
        success_counts=multiple_tolerance_success["success_counts"],
        success_probabilities=multiple_tolerance_success[
            "success_probabilities"
        ],
        energy_error_clipped_at_zero=np.asarray(True, dtype=np.bool_),
        success_comparison=np.asarray("<="),
        probability_denominator=np.asarray("num_trials"),
        **_layer_arrays_for_npz(
            {
                int(layer): multiple_tolerance_success["final_energies"][
                    layer_index
                ]
                for layer_index, layer in enumerate(
                    multiple_tolerance_success["layers"]
                )
            },
            "final_energies",
        ),
        **_layer_arrays_for_npz(
            {
                int(layer): multiple_tolerance_success[
                    "raw_final_energy_errors"
                ][layer_index]
                for layer_index, layer in enumerate(
                    multiple_tolerance_success["layers"]
                )
            },
            "raw_final_energy_errors",
        ),
        **_layer_arrays_for_npz(
            {
                int(layer): multiple_tolerance_success[
                    "final_energy_errors"
                ][layer_index]
                for layer_index, layer in enumerate(
                    multiple_tolerance_success["layers"]
                )
            },
            "final_energy_errors",
        ),
        **_layer_arrays_for_npz(
            {
                int(layer): multiple_tolerance_success[
                    "success_indicators"
                ][layer_index]
                for layer_index, layer in enumerate(
                    multiple_tolerance_success["layers"]
                )
            },
            "success_indicators",
        ),
        **_layer_arrays_for_npz(
            {
                int(layer): multiple_tolerance_success["success_counts"][
                    layer_index
                ]
                for layer_index, layer in enumerate(
                    multiple_tolerance_success["layers"]
                )
            },
            "success_counts",
        ),
        **_layer_arrays_for_npz(
            {
                int(layer): multiple_tolerance_success[
                    "success_probabilities"
                ][layer_index]
                for layer_index, layer in enumerate(
                    multiple_tolerance_success["layers"]
                )
            },
            "success_probabilities",
        ),
    )

    return theta_sample_traces_by_layer


def run_vqe(*, parameter_seed=None, parameter_bank_dir=None):
    """Execute VQE, save all results, and return sampled parameter histories."""
    return _run_vqe_optimization(
        parameter_seed=parameter_seed, parameter_bank_dir=parameter_bank_dir,
    )


# Install the same reset circuit for direct runtime consumers and entry points.
reset_model._install_reset_model(sys.modules[__name__])
