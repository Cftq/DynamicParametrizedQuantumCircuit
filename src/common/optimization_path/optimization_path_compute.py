#!/usr/bin/env python
"""Resume Reset-DPQC QFIM/Hessian spectra at saved VQE parameter checkpoints.

This analysis never trains a circuit or generates random parameters.  Each
per-layer archive retains the complete original trial/checkpoint axes, with a
``completed`` mask distinguishing computed points from missing ones.  QFIM is
the SLD metric of subsystem (0, 1, 2, 3); Hessian eigenvalues retain their signs.
Run this script in a fresh process when changing device.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
from pathlib import Path
import sys
import time
import uuid

# Support both direct script execution and package imports.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from common.optimization_path.optimization_path_io import replace_with_retry


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
SCHEMA_VERSION = 1
RANK_THRESHOLD = 1e-12
EIG_SUM_EPS = 1e-12
FAMILIES = ("dpqc_reset",)


def _indices(text: str) -> tuple[int, ...]:
    try:
        result = tuple(int(value.strip()) for value in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from exc
    if not result or len(set(result)) != len(result) or min(result) < 0:
        raise argparse.ArgumentTypeError("Indices must be distinct nonnegative integers")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, default="dpqc_reset")
    parser.add_argument("--h-param", type=float, required=True)
    parser.add_argument("--metric", choices=("qfim", "hessian"), required=True)
    parser.add_argument("--layers", type=_indices, help="Default: all saved VQE depths")
    parser.add_argument("--run-indices", type=_indices, help="Default: every original trial")
    parser.add_argument("--chunk-size", type=int, default=8,
                        help="Bounded JVP/HVP batch width (default: 8)")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--checkpoint-every", type=int, default=1,
                        help="Atomically save after this many trials (default: 1)")
    parser.add_argument("--output-dir", type=Path,
                        help="Override the metric's numerical_results/optimization_path directory")
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def result_directory(family: str, h_param: float) -> Path:
    if family not in FAMILIES or not np.isfinite(h_param):
        raise ValueError("A supported family and finite h_param are required")
    return PROJECT_ROOT / "figs" / family / "u3_cartan" / f"h_{h_param:g}"


def history_path(family: str, h_param: float) -> Path:
    filename = "vqe_optimization_histories.npz"
    return result_directory(family, h_param) / "numerical_results" / "energy" / filename


def validate_history(data, *, family: str, h_param: float, source_path: Path) -> dict:
    """Validate model identity and saved checkpoint coordinates, without JAX."""
    if family not in FAMILIES:
        raise ValueError(f"Unsupported circuit family: {family}")
    reset_dir = str(SRC_DIR / "dpqc")
    if reset_dir not in sys.path:
        sys.path.insert(0, reset_dir)
    import dpqc_reset_model
    dpqc_reset_model._validate_model_metadata(
        source_path.parents[2], h_param, require_vqe_archive=True,
    )
    model_id = dpqc_reset_model.MODEL_ID
    if data["h_param"].shape != () or float(data["h_param"].item()) != h_param:
        raise ValueError("Saved Hamiltonian parameter does not match --h-param")
    layers = np.asarray(data["vqe_layers"])
    sample_iters = np.asarray(data["sample_iters"])
    num_runs, steps = int(data["num_runs"].item()), int(data["steps"].item())
    if (layers.ndim != 1 or not layers.size or layers.dtype.kind not in "iu"
            or np.any(layers <= 0) or np.unique(layers).size != layers.size):
        raise ValueError("Saved layers must be distinct positive integers")
    if (sample_iters.ndim != 1 or not sample_iters.size or sample_iters.dtype.kind not in "iu"
            or np.any(np.diff(sample_iters) <= 0) or sample_iters[0] < 0
            or sample_iters[-1] > steps or num_runs < 1 or steps < 1):
        raise ValueError("Invalid saved optimization checkpoint coordinates")
    return dict(model_id=model_id, layers=layers.astype(np.int64),
                sample_iters=sample_iters.astype(np.int64), num_runs=num_runs, steps=steps)


def validate_theta(theta, *, layer: int, num_runs: int, num_samples: int) -> np.ndarray:
    theta = np.asarray(theta)
    expected = (num_runs, num_samples, 60 * layer)
    if theta.dtype != np.dtype(np.float64) or theta.shape != expected:
        raise ValueError(f"Saved theta must be float64 with shape {expected}, got {theta.dtype} {theta.shape}")
    if not np.all(np.isfinite(theta)):
        raise ValueError("Saved theta contains nonfinite parameters")
    return theta


def ranks_from_eigenvalues(eigenvalues, metric: str) -> np.ndarray:
    values = np.asarray(eigenvalues, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Eigenspectrum contains nonfinite values")
    if metric == "hessian":
        values = np.abs(values)
    elif metric != "qfim":
        raise ValueError(f"Unsupported metric: {metric}")
    return np.count_nonzero(values >= RANK_THRESHOLD, axis=-1).astype(np.int64)


def atomic_save(path: Path, payload: dict) -> None:
    """An interrupted write leaves the previous complete checkpoint intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_retry(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: Path, metadata: dict, shape: tuple[int, int, int]) -> dict:
    """Create or strictly validate a resumable, pickle-free per-layer result."""
    if not path.exists():
        return dict(metadata, eigenvalues=np.full(shape, np.nan, dtype=np.float64),
                    rank=np.full(shape[:2], -1, dtype=np.int64),
                    completed=np.zeros(shape[:2], dtype=bool),
                    elapsed_seconds=np.asarray(0.0, dtype=np.float64))
    with np.load(path, allow_pickle=False) as saved:
        result = {key: np.array(saved[key], copy=True) for key in saved.files}
    for key, value in metadata.items():
        # Device and chunk width can be changed when resuming exact analysis.
        if key in ("device", "chunk_size"):
            continue
        if key not in result or not np.array_equal(result[key], np.asarray(value)):
            raise ValueError(f"Cannot resume {path}: incompatible {key}")
    if (result["eigenvalues"].shape != shape or result["eigenvalues"].dtype != np.float64
            or result["rank"].shape != shape[:2] or result["rank"].dtype != np.int64
            or result["completed"].shape != shape[:2] or result["completed"].dtype != bool):
        raise ValueError(f"Cannot resume {path}: invalid result dimensions or precision")
    mask = result["completed"]
    if not np.array_equal(result["rank"][mask], ranks_from_eigenvalues(result["eigenvalues"][mask], str(metadata["metric"]))):
        raise ValueError(f"Cannot resume {path}: stored ranks disagree with spectra")
    if np.any(result["rank"][~mask] != -1) or np.any(np.isfinite(result["eigenvalues"][~mask])):
        raise ValueError(f"Cannot resume {path}: incomplete points must have rank=-1 and NaN spectra")
    return result


def _bounded_qfim_features(rho_fn, *, chunk_size: int):
    """Real orthonormal Hermitian coordinates of weighted SLD derivatives.

    A d-by-d Hermitian derivative has d**2 real coordinates: its diagonal,
    sqrt(2) times the upper-triangle real part, and sqrt(2) times the
    upper-triangle imaginary part. Their real Gram matrix is the SLD QFIM.
    """
    import jax
    import jax.numpy as jnp

    def features(theta):
        rho, rho_jvp = jax.linearize(rho_fn, theta)
        rho = 0.5 * (rho + rho.conj().T)
        eigenvalues, vectors = jnp.linalg.eigh(rho)
        eigenvalues = jnp.clip(eigenvalues, min=0.0)
        pair_sums = eigenvalues[:, None] + eigenvalues[None, :]
        active = pair_sums > EIG_SUM_EPS
        # A safe denominator also avoids evaluating an unused division by zero.
        sqrt_weight = jnp.sqrt(jnp.where(active, 2.0 / jnp.where(active, pair_sums, 1.0), 0.0))
        dimension, parameters = rho.size, theta.size
        upper = jnp.triu_indices(rho.shape[0], 1)
        width = min(chunk_size, parameters)
        chunks = (parameters + width - 1) // width
        def feature_chunk(index):
            directions = jax.nn.one_hot(index * width + jnp.arange(width), parameters, dtype=theta.dtype)
            derivatives = jax.vmap(rho_jvp)(directions)
            derivatives = 0.5 * (derivatives + jnp.swapaxes(derivatives.conj(), 1, 2))
            rotated = jax.vmap(lambda matrix: vectors.conj().T @ matrix @ vectors)(derivatives)
            weighted = rotated * sqrt_weight
            return jnp.concatenate((
                jnp.diagonal(weighted, axis1=1, axis2=2).real,
                jnp.sqrt(2.0) * weighted[:, upper[0], upper[1]].real,
                jnp.sqrt(2.0) * weighted[:, upper[0], upper[1]].imag,
            ), axis=1)
        return jax.lax.map(feature_chunk, jnp.arange(chunks)).reshape((-1, dimension))[:parameters]
    return features


def _bounded_qfim_matrix(rho_fn, *, chunk_size: int):
    """The full parameter-space QFIM, retained for numerical comparisons."""
    feature_fn = _bounded_qfim_features(rho_fn, chunk_size=chunk_size)
    def qfim(theta):
        features = feature_fn(theta)
        matrix = features @ features.T
        return 0.5 * (matrix + matrix.T)
    return qfim


def _reset_reduced_state4(theta, layer: int, *, model):
    """Exact Reset state with the reinitialized centre eliminated algebraically.

    The centre begins every layer in |0>.  Only the last pair (0, 4) touches
    it, so that pair and the subsequent trace/reset equal the local Kraus
    channel K_a = <a|U_(0,4)|0> on wire 0.  This retains all 60L coordinates
    and the original circuit's four-qubit initial state.  We use this form
    for the scalar energy/Hessian only: near-pure states make SLD inverse
    weights sensitive to floating-point changes of state representation.
    """
    import jax
    import jax.numpy as jnp
    theta = jnp.asarray(theta, dtype=jnp.float64)
    if theta.shape != (60 * layer,):
        raise ValueError(f"Expected theta shape {(60 * layer,)}, got {theta.shape}")
    initial = jnp.zeros((16, 16), dtype=jnp.complex128).at[0, 0].set(1.0)
    reset = model.reset_model

    def one_layer(rho, parameters):
        blocks = parameters.reshape((4, 15))
        for pair, block in zip(reset.LAYER_PAIRS[:3], blocks[:3]):
            rho = model._apply_unitary(
                rho, reset.unitary_block_matrix(block, jnp), pair, num_qubits=4,
            )
        unitary = reset.unitary_block_matrix(blocks[3], jnp).reshape((2, 2, 2, 2))
        kraus = jnp.transpose(unitary[:, :, :, 0], (1, 0, 2))
        output = jnp.einsum(
            "aij,jrks,alk->irls", kraus, rho.reshape((2, 8, 2, 8)), kraus.conj(),
        )
        return output.reshape((16, 16)), None

    state, _ = jax.lax.scan(one_layer, initial, theta.reshape((layer, 60)))
    return (state + state.conj().T) * 0.5


def make_spectrum_function(family: str, metric: str, layer: int, h_param: float, chunk_size: int):
    """Return one compiled float64 spectrum evaluator for a fixed circuit depth."""
    if family not in FAMILIES:
        raise ValueError(f"Unsupported family: {family}")
    import jax
    import jax.numpy as jnp
    if not jax.config.x64_enabled:
        raise RuntimeError("Optimization-path analysis requires JAX float64")
    for directory in (SRC_DIR / "common", SRC_DIR / "dpqc"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    import dpqc_reset_hessian_runtime as model
    if metric == "qfim":
        rho_fn = jax.jit(lambda theta: model.reduced_state(theta, layer, "dpqc_reset"))
        feature_fn = _bounded_qfim_features(rho_fn, chunk_size=chunk_size)
    else:
        hamiltonian = model.hamiltonian4(h_param)
        def energy(theta):
            rho = _reset_reduced_state4(theta, layer, model=model)
            return jnp.real(jnp.einsum("ij,ji->", hamiltonian, rho))
        hvp_chunk = model.make_hessian_vector_chunk_function(energy)
        parameters, width = 60 * layer, min(chunk_size, 60 * layer)
        chunks = (parameters + width - 1) // width
        def matrix_fn(theta):
            def chunk(index):
                directions = jax.nn.one_hot(index * width + jnp.arange(width), parameters, dtype=theta.dtype)
                return hvp_chunk(theta, directions)
            rows = jax.lax.map(chunk, jnp.arange(chunks)).reshape((-1, parameters))[:parameters]
            return 0.5 * (rows + rows.T)

    @jax.jit
    def spectrum(theta):
        if metric == "qfim":
            features = feature_fn(theta)
            parameters, coordinates = features.shape
            # B B.T and B.T B have identical nonzero eigenvalues. Retain the
            # full parameter-space spectrum by padding its exact null space.
            gram = features.T @ features if parameters > coordinates else features @ features.T
            values = jnp.linalg.eigvalsh(0.5 * (gram + gram.T))[::-1]
            return jnp.pad(jnp.clip(values, min=0.0), (0, max(0, parameters - coordinates)))
        matrix = matrix_fn(theta)
        values = jnp.linalg.eigvalsh(0.5 * (matrix + matrix.T))[::-1]
        return values
    return spectrum


def run_analysis(args) -> list[Path]:
    if args.chunk_size < 1 or args.checkpoint_every < 1:
        raise ValueError("chunk-size and checkpoint-every must be positive")
    if args.layers is not None and any(layer < 1 for layer in args.layers):
        raise ValueError("layers must be positive")
    source = history_path(args.family, args.h_param)
    source_hash = sha256_file(source)
    output = args.output_dir or (source.parents[1] / args.metric / "optimization_path")
    paths = []
    from common.runtime.dpqc_backend import configure_jax_backend, initialize_jax_backend
    configure_jax_backend(args.device)
    os.environ["JAX_ENABLE_X64"] = "1"
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    initialize_jax_backend()
    with np.load(source, allow_pickle=False) as data:
        saved = validate_history(data, family=args.family, h_param=args.h_param, source_path=source)
        layers = tuple(int(layer) for layer in (saved["layers"] if args.layers is None else args.layers))
        runs = tuple(range(saved["num_runs"])) if args.run_indices is None else args.run_indices
        if set(layers) - set(saved["layers"]):
            raise ValueError("Requested depths are not in the saved VQE archive")
        if any(run >= saved["num_runs"] for run in runs):
            raise ValueError("Requested run index exceeds the saved VQE trial count")
        for layer in layers:
            theta = validate_theta(data[f"L{layer}_theta_samples"], layer=layer,
                                   num_runs=saved["num_runs"], num_samples=saved["sample_iters"].size)
            metadata = dict(
                schema_version=np.int64(SCHEMA_VERSION), family=args.family,
                model_id=saved["model_id"], metric=args.metric, h_param=np.float64(args.h_param),
                layer=np.int64(layer), num_params_per_layer=np.int64(60),
                source_path=source.relative_to(PROJECT_ROOT).as_posix(), source_sha256=source_hash,
                source_theta_key=f"L{layer}_theta_samples", sample_iters=saved["sample_iters"],
                run_indices=np.arange(saved["num_runs"], dtype=np.int64),
                num_runs=np.int64(saved["num_runs"]), steps=np.int64(saved["steps"]),
                rank_threshold=np.float64(RANK_THRESHOLD),
                rank_rule="lambda >= threshold" if args.metric == "qfim" else "abs(lambda) >= threshold",
                kept_wires=np.asarray((0, 1, 2, 3), dtype=np.int64),
                eigenvalue_sum_cutoff=np.float64(EIG_SUM_EPS),
                eigenvalue_order="descending_signed",
                precision="float64/complex128", device=args.device, chunk_size=np.int64(args.chunk_size),
                kernel="sld_linearize_lax_map" if args.metric == "qfim" else "chunked_forward_over_reverse_hvp_lax_map",
            )
            destination = output / f"{args.metric}_optimization_path_L{layer}.npz"
            payload = load_checkpoint(destination, metadata, theta.shape)
            requested = payload["completed"][list(runs)]
            if np.all(requested):
                print(f"{args.family} h={args.h_param:g} {args.metric} L={layer}: already complete", flush=True)
                paths.append(destination)
                continue
            function = make_spectrum_function(args.family, args.metric, layer, args.h_param, args.chunk_size)
            started = time.monotonic()
            previous_elapsed = float(payload["elapsed_seconds"])
            since_save = 0
            try:
                for run in runs:
                    for time_index, iteration in enumerate(saved["sample_iters"]):
                        if payload["completed"][run, time_index]:
                            continue
                        values = np.asarray(jax.device_get(function(jnp.asarray(theta[run, time_index], dtype=jnp.float64))), dtype=np.float64)
                        if values.shape != (60 * layer,):
                            raise ValueError("Unexpected eigenspectrum shape")
                        rank = ranks_from_eigenvalues(values, args.metric)
                        payload["eigenvalues"][run, time_index] = values
                        payload["rank"][run, time_index] = rank
                        payload["completed"][run, time_index] = True
                    since_save += 1
                    payload["elapsed_seconds"] = np.float64(previous_elapsed + time.monotonic() - started)
                    if since_save >= args.checkpoint_every:
                        atomic_save(destination, payload)
                        since_save = 0
                    print(f"{args.family} h={args.h_param:g} {args.metric} L={layer} run={run}: "
                          f"ranks={payload['rank'][run].tolist()}; elapsed={float(payload['elapsed_seconds']):.1f}s", flush=True)
            finally:
                payload["elapsed_seconds"] = np.float64(previous_elapsed + time.monotonic() - started)
                atomic_save(destination, payload)
            paths.append(destination)
            del function, theta, payload
            jax.clear_caches()
            gc.collect()
    return paths


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    src_dir = str(SRC_DIR)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from common.runtime.dpqc_wsl import maybe_relaunch_in_wsl
    status = maybe_relaunch_in_wsl(__file__, sys.argv[1:] if argv is None else argv, args.device)
    if status is not None:
        return status
    for path in run_analysis(args):
        print(f"Saved: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
