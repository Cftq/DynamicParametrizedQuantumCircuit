#!/usr/bin/env python
# coding: utf-8
"""Reset-DPQC signed Hessians at persisted, shared parameter points.

This reset-specific runtime uses chunked Hessian kernels and stores spectra
plus entrywise sums. Random evaluations read the same bank as VQE and QFIM.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
from functools import reduce
from pathlib import Path
from typing import Iterable, Sequence


_MODULE_DIR = Path(__file__).resolve().parent
_SRC_DIR = _MODULE_DIR.parent
for _path in (_MODULE_DIR, _SRC_DIR):
    _path_string = str(_path)
    if _path_string not in sys.path:
        sys.path.insert(0, _path_string)

from common import config_overparam as cfg
from common.runtime.shared_parameters import (
    ParameterBank, add_parameter_arguments, resolve_parameter_seed,
)
import dpqc_reset_model as reset_model
from common.runtime.dpqc_backend import (
    add_device_argument,
    configure_jax_backend,
    initialize_jax_backend,
    resolve_stage_device,
)
from common.runtime.dpqc_wsl import maybe_relaunch_in_wsl


NUM_OBSERVED_QUBITS = 4
NUM_KEPT_QUBITS = 5
RESET_NUM_PARAMS_PER_LAYER = reset_model.UNITARY_PARAMS_PER_LAYER

OUTPUT_FAMILY_RESET = "dpqc_reset"
SUPPORTED_OUTPUT_FAMILIES = (OUTPUT_FAMILY_RESET,)
MODEL_ID_BY_OUTPUT_FAMILY = {
    OUTPUT_FAMILY_RESET: reset_model.MODEL_ID,
}

TOP, LEFT, RIGHT, BOTTOM, CENTRE = 0, 1, 2, 3, 4
LAYER_PAIRS = (
    (LEFT, BOTTOM),
    (RIGHT, BOTTOM),
    (TOP, RIGHT),
    (TOP, CENTRE),
)

DEFAULT_NUM_SAMPLES = int(cfg.NUM_QFIM_SAMPLES)
DEFAULT_SEED_BASE = resolve_parameter_seed()
DEFAULT_HVP_CHUNK_SIZE = 8
HESSIAN_METHOD = "chunked_forward_over_reverse_hvp"
RESET_SCHEMA_VERSION = 4


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
        if parsed <= 0:
            raise ValueError("value must be positive")
        return parsed
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(
            "value must be a positive integer"
        ) from exc


def _parse_layer_list(value: str) -> tuple[int, ...]:
    tokens = value.split(",")
    if not tokens or any(token.strip() == "" for token in tokens):
        raise argparse.ArgumentTypeError(
            "expected a nonempty comma-separated list of positive integers"
        )
    try:
        parsed = tuple(int(token.strip()) for token in tokens)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of positive integers"
        ) from exc
    if any(layer <= 0 for layer in parsed):
        raise argparse.ArgumentTypeError("layers must be positive")
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("layers must not be duplicated")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_argument(parser)
    parser.add_argument(
        "--output-family",
        choices=SUPPORTED_OUTPUT_FAMILIES,
        default=OUTPUT_FAMILY_RESET,
        help=(
            "DPQC model/result family to analyze "
            f"(default: {OUTPUT_FAMILY_RESET})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. By default, use "
            "./figs/dpqc_reset/u3_cartan/h_<h>/numerical_results/hessian "
            "for dpqc_reset."
        ),
    )
    parser.add_argument(
        "--h-param",
        type=_finite_float,
        default=float(cfg.H_PARAM),
        help="Hamiltonian parameter (default: config_overparam.H_PARAM).",
    )
    parser.add_argument(
        "--layers",
        type=_parse_layer_list,
        default=None,
        help=(
            "Comma-separated positive layers (default: the DPQC QFIM layer "
            "schedule from config_overparam.py)."
        ),
    )
    parser.add_argument(
        "--num-samples",
        type=_positive_int,
        default=DEFAULT_NUM_SAMPLES,
        help=(
            "Random points per layer "
            f"(default: NUM_QFIM_SAMPLES={DEFAULT_NUM_SAMPLES})."
        ),
    )
    add_parameter_arguments(parser)
    parser.add_argument(
        "--hvp-chunk-size",
        type=_positive_int,
        default=DEFAULT_HVP_CHUNK_SIZE,
        help=(
            "Hessian-vector products per compiled batch "
            f"(default: {DEFAULT_HVP_CHUNK_SIZE})."
        ),
    )
    return parser


# Parse the complete CLI before importing JAX, so --help stays lightweight and
# Windows GPU requests can be relaunched in the configured WSL environment.
if __name__ == "__main__":
    _CLI_ARGS = build_parser().parse_args()
    _CLI_ARGS.device = resolve_stage_device(_CLI_ARGS.device, "hessian")
    _wsl_returncode = maybe_relaunch_in_wsl(
        __file__, sys.argv[1:], _CLI_ARGS.device,
    )
    if _wsl_returncode is not None:
        raise SystemExit(_wsl_returncode)
    configure_jax_backend(_CLI_ARGS.device)
else:
    _CLI_ARGS = None
    configure_jax_backend(resolve_stage_device(None, "hessian"))

import jax

initialize_jax_backend()

import jax.numpy as jnp
import numpy as np


jax.config.update("jax_enable_x64", True)

REAL_DTYPE = jnp.float64
COMPLEX_DTYPE = jnp.complex128
NP_REAL_DTYPE = np.float64
NP_INT_DTYPE = np.int64


def _validated_output_family(output_family: str) -> str:
    """Return one supported result/model family name."""
    normalized = str(output_family)
    if normalized not in SUPPORTED_OUTPUT_FAMILIES:
        raise ValueError(
            f"output_family must be one of {SUPPORTED_OUTPUT_FAMILIES}, "
            f"got {normalized!r}."
        )
    return normalized


def _parameters_per_layer(output_family: str) -> int:
    output_family = _validated_output_family(output_family)
    return RESET_NUM_PARAMS_PER_LAYER


# ---------------------------------------------------------------------------
# Side-effect-free DPQC state and energy map
# ---------------------------------------------------------------------------


def _kron_all(matrices: Iterable[jnp.ndarray]) -> jnp.ndarray:
    return reduce(jnp.kron, matrices)


I2 = jnp.eye(2, dtype=COMPLEX_DTYPE)
X2 = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=COMPLEX_DTYPE)
Z2 = jnp.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=COMPLEX_DTYPE)
ZERO_RHO = jnp.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=COMPLEX_DTYPE)
INITIAL_STATE = _kron_all([ZERO_RHO] * NUM_KEPT_QUBITS)


def _apply_unitary(
    rho: jnp.ndarray,
    unitary: jnp.ndarray,
    wires: Sequence[int],
    *,
    num_qubits: int = NUM_KEPT_QUBITS,
) -> jnp.ndarray:
    wires = tuple(int(wire) for wire in wires)
    num_targets = len(wires)
    if unitary.shape != (2**num_targets, 2**num_targets):
        raise ValueError("Unitary shape does not match the selected wires.")

    other_wires = [wire for wire in range(num_qubits) if wire not in wires]
    permutation = (
        list(wires)
        + other_wires
        + [wire + num_qubits for wire in wires]
        + [wire + num_qubits for wire in other_wires]
    )
    inverse_permutation = [0] * (2 * num_qubits)
    for position, axis in enumerate(permutation):
        inverse_permutation[axis] = position

    rho_permuted = jnp.transpose(
        jnp.reshape(rho, (2,) * (2 * num_qubits)),
        permutation,
    )
    target_dimension = 2**num_targets
    rest_dimension = 2 ** (num_qubits - num_targets)
    rho_permuted = jnp.reshape(
        rho_permuted,
        (target_dimension, rest_dimension, target_dimension, rest_dimension),
    )
    left_applied = jnp.einsum("ij,jrks->irks", unitary, rho_permuted)
    both_applied = jnp.einsum(
        "irps,bp->irbs",
        left_applied,
        jnp.conjugate(unitary),
    )
    both_applied = jnp.reshape(
        both_applied,
        (2,) * num_targets
        + (2,) * (num_qubits - num_targets)
        + (2,) * num_targets
        + (2,) * (num_qubits - num_targets),
    )
    return jnp.reshape(
        jnp.transpose(both_applied, inverse_permutation),
        (2**num_qubits, 2**num_qubits),
    )


def _apply_reset_channel(rho: jnp.ndarray) -> jnp.ndarray:
    """Reset the retained centre qubit to zero after tracing its input state.

    This is the exact reduced channel induced by a fresh ``|0>`` wire followed
    by ``CX(centre -> fresh)`` and ``CRX(fresh -> centre, pi)``.
    """
    kept_dimension = 2**NUM_KEPT_QUBITS
    if rho.shape != (kept_dimension, kept_dimension):
        raise ValueError(
            f"Expected rho shape {(kept_dimension, kept_dimension)}, "
            f"got {rho.shape}."
        )

    rest_dimension = 2 ** (NUM_KEPT_QUBITS - 1)
    blocks = jnp.reshape(rho, (rest_dimension, 2, rest_dimension, 2))
    reduced_rest_state = blocks[:, 0, :, 0] + blocks[:, 1, :, 1]
    output = jnp.einsum("rs,ab->rasb", reduced_rest_state, ZERO_RHO)
    return jnp.reshape(output, (kept_dimension, kept_dimension))


def _hermitian(matrix: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (matrix + jnp.conjugate(matrix.T))


def _one_reset_layer(
    rho: jnp.ndarray,
    layer_theta: jnp.ndarray,
) -> jnp.ndarray:
    """Apply one 60-parameter U3-Cartan layer and the fixed-Rx(pi) reset."""
    blocks = jnp.reshape(
        layer_theta,
        (reset_model.NUM_BLOCKS, reset_model.PARAMS_PER_BLOCK),
    )
    for wires, block in zip(reset_model.LAYER_PAIRS, blocks):
        rho = _apply_unitary(
            rho, reset_model.unitary_block_matrix(block, jnp), wires,
        )
    return _apply_reset_channel(rho)


def full_state(
    theta: jnp.ndarray,
    layer: int,
    output_family: str = OUTPUT_FAMILY_RESET,
) -> jnp.ndarray:
    """Return the five-retained-qubit state for one DPQC model and depth."""

    layer = int(layer)
    if layer <= 0:
        raise ValueError("layer must be positive.")
    output_family = _validated_output_family(output_family)
    parameters_per_layer = _parameters_per_layer(output_family)
    layer_function = _one_reset_layer
    theta = jnp.asarray(theta, dtype=REAL_DTYPE)
    expected_parameters = layer * parameters_per_layer
    if theta.shape != (expected_parameters,):
        raise ValueError(
            f"Expected theta shape {(expected_parameters,)}, got {theta.shape}."
        )
    layer_parameters = jnp.reshape(theta, (layer, parameters_per_layer))

    def scan_layer(rho: jnp.ndarray, parameters: jnp.ndarray):
        return layer_function(rho, parameters), None

    endpoint, _ = jax.lax.scan(scan_layer, INITIAL_STATE, layer_parameters)
    return _hermitian(endpoint)


def reduced_state(
    theta: jnp.ndarray,
    layer: int,
    output_family: str = OUTPUT_FAMILY_RESET,
) -> jnp.ndarray:
    """Trace the retained centre qubit and return the observed state."""

    rho5 = full_state(theta, layer, output_family=output_family)
    observed_dimension = 2**NUM_OBSERVED_QUBITS
    tensor = jnp.reshape(rho5, (observed_dimension, 2, observed_dimension, 2))
    return _hermitian(jnp.trace(tensor, axis1=1, axis2=3))


def _pauli_string_matrix(operators: dict[int, jnp.ndarray]) -> jnp.ndarray:
    return _kron_all(
        [operators.get(wire, I2) for wire in range(NUM_OBSERVED_QUBITS)]
    )


HAMILTONIAN_PAULI_MATRICES = jnp.stack(
    (
        _pauli_string_matrix({0: Z2, 1: Z2}),
        _pauli_string_matrix({0: Z2, 2: Z2}),
        _pauli_string_matrix({1: Z2, 3: Z2}),
        _pauli_string_matrix({2: Z2, 3: Z2}),
        _pauli_string_matrix({0: X2, 1: X2, 2: X2, 3: X2}),
        _pauli_string_matrix({0: Z2}),
        _pauli_string_matrix({1: Z2}),
        _pauli_string_matrix({2: Z2}),
        _pauli_string_matrix({3: Z2}),
    ),
    axis=0,
)


def hamiltonian4(h_param: float) -> jnp.ndarray:
    h_value = jnp.asarray(h_param, dtype=REAL_DTYPE)
    coefficients = jnp.concatenate(
        (
            jnp.full((5,), -(1.0 - h_value), dtype=REAL_DTYPE),
            jnp.full((4,), -h_value, dtype=REAL_DTYPE),
        )
    )
    return jnp.einsum("a,aij->ij", coefficients, HAMILTONIAN_PAULI_MATRICES)


def make_energy_function(
    layer: int,
    h_param: float,
    output_family: str = OUTPUT_FAMILY_RESET,
):
    """Construct the exact scalar objective for one model and fixed depth."""

    layer = int(layer)
    output_family = _validated_output_family(output_family)
    hamiltonian = hamiltonian4(float(h_param))

    def energy_function(theta: jnp.ndarray) -> jnp.ndarray:
        rho4 = reduced_state(
            theta,
            layer,
            output_family=output_family,
        )
        return jnp.real(jnp.einsum("ij,ji->", hamiltonian, rho4))

    return energy_function


# ---------------------------------------------------------------------------
# Bounded-memory Hessian construction
# ---------------------------------------------------------------------------


def make_hessian_vector_chunk_function(energy_function):
    """Compile fixed-size batches of exact Hessian-vector products.

    A forward-mode JVP of the reverse-mode gradient gives Hessian columns
    without asking XLA to materialize every tangent direction simultaneously.
    """

    gradient_function = jax.grad(energy_function)

    def hessian_vector_chunk(
        theta: jnp.ndarray,
        tangent_vectors: jnp.ndarray,
    ) -> jnp.ndarray:
        def one_hessian_vector_product(tangent_vector: jnp.ndarray):
            return jax.jvp(
                gradient_function,
                (theta,),
                (tangent_vector,),
            )[1]

        return jax.vmap(one_hessian_vector_product)(tangent_vectors)

    return jax.jit(hessian_vector_chunk)


def assemble_hessian_from_hvp_chunks(
    theta: jnp.ndarray,
    hessian_vector_chunk_function,
    *,
    chunk_size: int,
) -> np.ndarray:
    """Assemble a dense Hessian from fixed-shape, bounded-memory HVP calls."""

    chunk_size = _require_positive_int(chunk_size, "chunk_size")
    theta = jnp.asarray(theta, dtype=REAL_DTYPE)
    if theta.ndim != 1 or int(theta.size) == 0:
        raise ValueError("theta must be a nonempty one-dimensional array.")

    dimension = int(theta.size)
    hessian = np.empty((dimension, dimension), dtype=NP_REAL_DTYPE)
    tangent_chunk = np.zeros((chunk_size, dimension), dtype=NP_REAL_DTYPE)

    # Zero-padding the last chunk keeps every compiled call at the same shape.
    for start in range(0, dimension, chunk_size):
        stop = min(start + chunk_size, dimension)
        valid_count = stop - start
        tangent_chunk.fill(0.0)
        local_indices = np.arange(valid_count)
        tangent_chunk[local_indices, start + local_indices] = 1.0
        hessian_columns = np.asarray(
            jax.device_get(
                hessian_vector_chunk_function(
                    theta,
                    jnp.asarray(tangent_chunk, dtype=REAL_DTYPE),
                )
            ),
            dtype=NP_REAL_DTYPE,
        )
        expected_shape = (chunk_size, dimension)
        if hessian_columns.shape != expected_shape:
            raise AssertionError(
                "Unexpected Hessian-vector chunk shape: "
                f"{hessian_columns.shape} != {expected_shape}."
            )
        hessian[:, start:stop] = hessian_columns[:valid_count].T

    return hessian


# ---------------------------------------------------------------------------
# QFIM-matched random samples
# ---------------------------------------------------------------------------


def generate_qfim_random_theta_samples(
    layer: int,
    *,
    num_samples: int,
    seed_base: int | None = None,
    parameter_seed: int | None = None,
    parameter_bank_dir: Path | None = None,
    output_family: str = OUTPUT_FAMILY_RESET,
) -> jnp.ndarray:
    """Read the bank points used by random QFIM and initial VQE evaluation."""
    if seed_base is not None and parameter_seed is not None:
        if int(seed_base) != int(parameter_seed):
            raise ValueError("seed_base and parameter_seed must agree.")
    seed = parameter_seed if parameter_seed is not None else seed_base
    bank = ParameterBank(
        parameter_bank_dir, seed=seed,
        parameters_per_layer=_parameters_per_layer(output_family),
    )
    return jnp.asarray(bank.get(layer, num_samples), dtype=REAL_DTYPE)


# ---------------------------------------------------------------------------
# Validation and output helpers
# ---------------------------------------------------------------------------


def _require_positive_int(value, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _default_layers() -> list[int]:
    max_layer = int(cfg.DPQC_QFIM_MAX_LAYER)
    dense_until_layer = int(cfg.DPQC_QFIM_DENSE_UNTIL_LAYER)
    sparse_step = int(cfg.DPQC_QFIM_SPARSE_STEP)
    dense_end = min(dense_until_layer, max_layer)
    return list(range(1, dense_end + 1)) + list(
        range(dense_end + sparse_step, max_layer + 1, sparse_step)
    )


def _validated_layers(layers: Sequence[int] | None) -> list[int]:
    selected = _default_layers() if layers is None else list(layers)
    if not selected:
        raise ValueError("At least one Hessian layer is required.")
    normalized = [
        _require_positive_int(layer, f"layers[{index}]")
        for index, layer in enumerate(selected)
    ]
    if len(set(normalized)) != len(normalized):
        raise ValueError("layers must not contain duplicates.")
    return sorted(normalized)


def _default_output_dir(
    h_param: float,
    output_family: str = OUTPUT_FAMILY_RESET,
) -> Path:
    output_family = _validated_output_family(output_family)
    return reset_model.reset_output_dir(h_param) / "numerical_results" / "hessian"


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


# ---------------------------------------------------------------------------
# Main random-point workflow
# ---------------------------------------------------------------------------


def run_hessian_analysis(
    *,
    output_dir: Path | None = None,
    h_param: float = float(cfg.H_PARAM),
    layers: Sequence[int] | None = None,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seed_base: int | None = None,
    parameter_seed: int | None = None,
    parameter_bank_dir: Path | None = None,
    hvp_chunk_size: int = DEFAULT_HVP_CHUNK_SIZE,
    output_family: str = OUTPUT_FAMILY_RESET,
) -> dict[str, Path]:
    """Save signed spectra and entrywise sums, reducing each Hessian in turn."""
    from common.analysis.hessian.hessian_storage import (
        MATRIX_STATISTIC_NAMES, summarize_hessian_matrices,
    )

    h_param = float(h_param)
    if not math.isfinite(h_param):
        raise ValueError("h_param must be finite.")
    output_family = _validated_output_family(output_family)
    parameters_per_layer = _parameters_per_layer(output_family)
    selected_layers = _validated_layers(layers)
    num_samples = _require_positive_int(num_samples, "num_samples")
    if seed_base is not None and parameter_seed is not None:
        if int(seed_base) != int(parameter_seed):
            raise ValueError("seed_base and parameter_seed must agree.")
    seed = parameter_seed if parameter_seed is not None else seed_base
    parameter_bank = ParameterBank(
        parameter_bank_dir, seed=seed,
        parameters_per_layer=parameters_per_layer,
    )
    seed_base = parameter_bank.seed
    hvp_chunk_size = _require_positive_int(hvp_chunk_size, "hvp_chunk_size")

    if output_dir is None:
        output_dir = _default_output_dir(h_param, output_family)
    output_dir = Path(output_dir).expanduser().resolve()
    output_path = output_dir / "hessian_random_points.npz"
    if (
        output_family == OUTPUT_FAMILY_RESET
        and output_dir == _default_output_dir(h_param, output_family).resolve()
    ):
        reset_model._ensure_model_metadata(output_dir.parent.parent, h_param)

    arrays: dict[str, np.ndarray] = {
        **parameter_bank.metadata(num_samples),
        "schema_version": np.asarray(
            RESET_SCHEMA_VERSION,
            dtype=NP_INT_DTYPE,
        ),
        "output_family": np.asarray(output_family),
        "model_id": np.asarray(MODEL_ID_BY_OUTPUT_FAMILY[output_family]),
        "h_param": np.asarray(h_param, dtype=NP_REAL_DTYPE),
        "layers": np.asarray(selected_layers, dtype=NP_INT_DTYPE),
        "num_hessian_samples": np.asarray(num_samples, dtype=NP_INT_DTYPE),
        "hessian_sample_seed_base": np.asarray(seed_base, dtype=NP_INT_DTYPE),
        "hessian_definition": np.asarray(
            "signed energy Hessian d2E / (dtheta_i dtheta_j), "
            "symmetrized as (H + H.T) / 2"
        ),
        "storage_mode": np.asarray("spectrum_and_entrywise_sums"),
        "eigenvalue_axes": np.asarray(["sample", "eigenvalue"]),
        "parameter_ordering": np.asarray(
            "layer-major; within each layer, blocks follow block_wire_pairs "
            "with unitary_block_parameter_order, then channel_parameter_order; "
            "Hessian rows and columns follow the shared parameter bank"
        ),
        "block_wire_pairs": np.asarray(LAYER_PAIRS, dtype=NP_INT_DTYPE),
        "unitary_block_parameter_order": np.asarray(
            reset_model.BLOCK_PARAMETER_NAMES
        ),
        "channel_parameter_order": np.asarray(
            [],
            dtype=np.str_,
        ),
        "parameter_distribution": np.asarray(
            "numpy PCG64 uniform[-pi, pi), float64; persisted per trial/layer"
        ),
        "parameters_per_layer": np.asarray(
            parameters_per_layer,
            dtype=NP_INT_DTYPE,
        ),
        "hessian_method": np.asarray(HESSIAN_METHOD),
        "hvp_chunk_size": np.asarray(hvp_chunk_size, dtype=NP_INT_DTYPE),
    }

    print(
        "Random-point Hessian matrix computation: "
        f"model={output_family}, h={h_param}, layers={selected_layers}, "
        f"samples={num_samples}, "
        f"seed_base={seed_base}, "
        f"hvp_chunk_size={hvp_chunk_size}",
        flush=True,
    )

    for layer_number, layer in enumerate(selected_layers, start=1):
        n_params = parameters_per_layer * layer
        theta_samples = jnp.asarray(
            parameter_bank.get(layer, num_samples), dtype=REAL_DTYPE,
        )
        energy_function = make_energy_function(
            layer,
            h_param,
            output_family=output_family,
        )
        hessian_vector_chunk_function = make_hessian_vector_chunk_function(
            energy_function
        )
        eigenvalues = np.empty((num_samples, n_params), dtype=NP_REAL_DTYPE)
        matrix_statistics = {
            name: np.empty(num_samples, dtype=NP_REAL_DTYPE)
            for name in MATRIX_STATISTIC_NAMES
        }

        print(
            f"[{layer_number}/{len(selected_layers)}] L={layer}: "
            f"{num_samples} Hessians of dimension {n_params}",
            flush=True,
        )
        progress_interval = max(1, num_samples // 10)
        for sample_index in range(num_samples):
            raw_hessian = assemble_hessian_from_hvp_chunks(
                theta_samples[sample_index],
                hessian_vector_chunk_function,
                chunk_size=hvp_chunk_size,
            )
            if not np.all(np.isfinite(raw_hessian)):
                raise FloatingPointError(
                    f"Non-finite Hessian at L={layer}, sample={sample_index}."
                )
            matrix = 0.5 * (
                raw_hessian + raw_hessian.T
            )
            eigenvalues[sample_index] = np.linalg.eigvalsh(matrix)
            for name, value in summarize_hessian_matrices(matrix).items():
                matrix_statistics[name][sample_index] = value
            del raw_hessian, matrix

            completed = sample_index + 1
            if completed == num_samples or completed % progress_interval == 0:
                print(
                    f"  L={layer}: {completed}/{num_samples} samples",
                    flush=True,
                )

        arrays[f"L{layer}_eigvals"] = eigenvalues
        for name, values in matrix_statistics.items():
            arrays[f"L{layer}_{name}"] = values

        del theta_samples
        del energy_function
        del hessian_vector_chunk_function
        jax.clear_caches()
        gc.collect()

    _atomic_savez(output_path, **arrays)
    print(
        f"Saved compact random-point Hessian spectra and statistics to: {output_path}",
        flush=True,
    )
    return {"random_points": output_path}


def main(argv: Sequence[str] | None = None) -> int:
    args = (
        _CLI_ARGS if argv is None and _CLI_ARGS is not None
        else build_parser().parse_args(argv)
    )
    if _CLI_ARGS is None or argv is not None:
        # Also validate callers that invoke main(argv) after importing us.
        configure_jax_backend(resolve_stage_device(args.device, "hessian"))
        initialize_jax_backend()
    run_hessian_analysis(
        output_dir=args.output_dir,
        h_param=args.h_param,
        layers=args.layers,
        num_samples=args.num_samples,
        parameter_seed=args.parameter_seed,
        parameter_bank_dir=args.parameter_bank_dir,
        hvp_chunk_size=args.hvp_chunk_size,
        output_family=args.output_family,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
