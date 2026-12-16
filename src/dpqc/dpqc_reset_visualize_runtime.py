#!/usr/bin/env python
# coding: utf-8
"""Saved-result plotting runtime for the fixed-Rx(pi) reset-DPQC model.

The public entry point is DPQC_overparam_reset_visualize.py. This module owns
its plotting implementation so visualization does not depend on the original
DPQC scripts. Ordinary plots also include keep0123 purity, evaluating states
with JAX only when matching saved purities are unavailable. Fresh Hessian
analysis remains opt-in and runs through the reset Hessian entry point.
"""


import argparse
import math
import os
import sys
import subprocess
import warnings
from pathlib import Path
from typing import Optional, Tuple


# Support direct execution from any working directory.  Shared configuration,
# plotting helpers, and numerical utilities live in ``src/common`` rather than
# beside this visualization entry point.
_MODULE_DIR = Path(__file__).resolve().parent
_SRC_DIR = _MODULE_DIR.parent
for _path in (_MODULE_DIR, _SRC_DIR):
    _path_string = str(_path)
    if _path_string not in sys.path:
        sys.path.insert(0, _path_string)


from common import config_overparam as cfg


# Both DPQC entry points use the same eight cutoffs for raw and gap-normalized
# success figures. Keep this lightweight definition available to --gap-normalized-only.
SUCCESS_PROBABILITY_FIGURE_THRESHOLDS = (
    1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
)


def _finite_float(value: str) -> float:
    """Parse one finite floating-point command-line value."""
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError("value must be a finite number") from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be a finite number")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a nonnegative integer")
    return parsed


def _comma_separated_ints(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "value must be a comma-separated integer list"
        ) from exc
    if not parsed or any(not item.strip() for item in value.split(",")):
        raise argparse.ArgumentTypeError(
            "value must be a non-empty comma-separated integer list"
        )
    if any(layer <= 0 for layer in parsed):
        raise argparse.ArgumentTypeError("layers must be positive integers")
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("layers must not be duplicated")
    return parsed


def _parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Visualize the VQE/QFIM/Hessian results saved by "
            "DPQC_overparam_reset_compute.py for one Hamiltonian parameter h. "
            "Run from the same project directory with the same --h-param. "
            "Saved random-point Hessians are optional and reused when present."
        )
    )
    parser.add_argument(
        "--h-param",
        type=_finite_float,
        default=float(cfg.H_PARAM),
        help=(
            "Hamiltonian parameter h whose saved results are loaded and "
            "visualized (default: H_PARAM from config_overparam.py)."
        ),
    )
    parser.add_argument(
        "--convergence-tolerance",
        dest="convergence_tolerances",
        action="append",
        type=_positive_float,
        default=None,
        metavar="DELTA",
        help=(
            "Positive absolute-energy tolerance used for first-passage "
            "convergence figures. Repeat the option for multiple values "
            "(default: 1e-2, 1e-4, 1e-6)."
        ),
    )
    parser.add_argument(
        "--output-family",
        choices=("dpqc_reset",),
        default="dpqc_reset",
        help=(
            "Result family below ./figs to load and visualize "
            "(fixed to dpqc_reset for the fixed-Rx(pi) reset model)."
        ),
    )
    parser.add_argument(
        "--skip-optimization-path-qfim",
        action="store_true",
        help=(
            "Do not load or render QFIM diagnostics evaluated along the VQE "
            "optimization path. Random-point QFIM figures are still rendered."
        ),
    )
    parser.add_argument(
        "--skip-qfim-eigs-by-index-layers",
        action="store_true",
        help=(
            "Do not render the QFIM eigenvalue-by-index figures that overlay "
            "all layer counts. Per-layer eigenvalue figures are still rendered."
        ),
    )
    parser.add_argument(
        "--skip-qfim-trace-figures",
        action="store_true",
        help="Do not render any QFIM trace figures.",
    )
    hessian_mode = parser.add_mutually_exclusive_group()
    hessian_mode.add_argument(
        "--loss-heatmap-only", action="store_true",
        help=(
            "Render step-versus-layer heatmaps of trial-mean energy and "
            "absolute energy error from saved VQE histories only; no "
            "quantum runtime or numerical recalculation is needed."
        ),
    )
    hessian_mode.add_argument(
        "--convergence-only", action="store_true",
        help="Render first-passage figures from saved VQE histories only.",
    )
    hessian_mode.add_argument(
        "--qfim-logdet-only",
        action="store_true",
        help=(
            "Plot mean log det(I + kappa F) versus layers using saved random-point "
            "QFIM spectra only; no VQE, Hessian, or quantum runtime is needed."
        ),
    )
    hessian_mode.add_argument(
        "--gap-normalized-only",
        action="store_true",
        help=(
            "Plot final (E-E0)/gap and strict success probabilities at "
            "1e-3 through 1e-10 from saved VQE histories only; "
            "no training, QFIM, Hessian, or quantum runtime is needed."
        ),
    )
    hessian_mode.add_argument(
        "--hessian-only",
        action="store_true",
        help=(
            "Compute/load random-point Hessians and render only their QFIM-style "
            "statistics, spectra, and normalized curvature figures. "
            "This path does not require TensorCircuit."
        ),
    )
    hessian_mode.add_argument(
        "--with-hessian",
        action="store_true",
        help="Run the Hessian workflow after the existing energy/QFIM figures.",
    )
    parser.add_argument(
        "--qfim-logdet-kappa",
        type=_positive_float,
        default=1.0,
        metavar="KAPPA",
        help="Positive kappa for the saved-QFIM log-determinant metric (default: 1).",
    )
    parser.add_argument(
        "--reuse-hessian-results",
        action="store_true",
        help="Render the existing random-point Hessian result without recomputing.",
    )
    parser.add_argument(
        "--hessian-results-dir",
        type=Path,
        default=None,
        help="Optional Hessian numerical-results directory.",
    )
    parser.add_argument(
        "--hessian-figures-dir",
        type=Path,
        default=None,
        help="Optional Hessian figure output directory.",
    )
    parser.add_argument(
        "--hessian-layers",
        type=_comma_separated_ints,
        default=None,
        help="Comma-separated layers to analyze (default: QFIM layer schedule).",
    )
    parser.add_argument(
        "--hessian-rank-threshold",
        type=_positive_float,
        default=float(cfg.QFIM_EFFECTIVE_RANK_THRESHOLD),
        help=(
            "Positive absolute-eigenvalue threshold for Hessian rank, condition "
            "number, participation rank, absolute trace, and entropy, "
            "applied to saved matrices at plot time "
            "(default: QFIM_EFFECTIVE_RANK_THRESHOLD)."
        ),
    )
    parser.add_argument(
        "--hessian-num-samples",
        type=_positive_int,
        default=int(cfg.NUM_QFIM_SAMPLES),
        help=(
            "Number of random parameter points per layer "
            f"(default: {int(cfg.NUM_QFIM_SAMPLES)})."
        ),
    )
    parser.add_argument(
        "--hessian-seed-base",
        type=_nonnegative_int,
        default=int(cfg.PARAMETER_SEED),
        help="Shared parameter-bank seed for explicit Hessian computation.",
    )
    parser.add_argument(
        "--hessian-hvp-chunk-size",
        type=_positive_int,
        default=8,
        help="Number of Hessian-vector products per compiled batch (default: 8).",
    )
    hessian_mode.add_argument("--qfim-spectrum-only", action="store_true")
    hessian_mode.add_argument("--hessian-spectrum-only", action="store_true")
    hessian_mode.add_argument("--optimization-path-rank-only", action="store_true")
    parser.add_argument("--skip-optimization-path-rank", action="store_true")
    parser.add_argument("--qfim-spectrum-layers", type=_comma_separated_ints)
    parser.add_argument("--qfim-spectrum-bins", type=_positive_int, default=50)
    parser.add_argument("--qfim-spectrum-results-dir", type=Path)
    parser.add_argument("--qfim-spectrum-figures-dir", type=Path)
    parser.add_argument("--hessian-spectrum-layers", type=_comma_separated_ints)
    parser.add_argument("--hessian-spectrum-bins", type=_positive_int, default=50)
    parser.add_argument("--parameter-bank-dir", type=Path)
    args = parser.parse_args(argv)
    if not args.qfim_spectrum_only and (
        args.qfim_spectrum_results_dir is not None
        or args.qfim_spectrum_figures_dir is not None
    ):
        parser.error("QFIM spectrum directory overrides require --qfim-spectrum-only.")
    if args.optimization_path_rank_only and args.skip_optimization_path_rank:
        parser.error("--optimization-path-rank-only cannot be used with --skip-optimization-path-rank.")
    return args


# ============================================================
# Random-parameter Hessian rank and condition-number analysis
# ============================================================

_HESSIAN_RANK_THRESHOLD = float(cfg.QFIM_EFFECTIVE_RANK_THRESHOLD)


def _hessian_h_tag(value: float) -> str:
    return f"{float(value):.12g}"


def _resolve_hessian_paths(args):
    """Resolve the random-point Hessian results and figure output dirs."""
    from dpqc_reset_model import reset_output_dir

    h_root = reset_output_dir(args.h_param)
    results_dir = (
        h_root / "numerical_results" / "hessian"
        if args.hessian_results_dir is None
        else Path(args.hessian_results_dir).expanduser().resolve()
    )
    figures_dir = (
        h_root / "figures" / "hessian"
        if args.hessian_figures_dir is None
        else Path(args.hessian_figures_dir).expanduser().resolve()
    )
    return results_dir, figures_dir


def _load_random_hessian_result(
    results_dir: Path,
    *,
    expected_h_param: float,
    requested_layers=None,
    expected_output_family: str = "dpqc_reset",
    rank_threshold: float | None = None,
):
    """Derive plotting quantities from saved matrices, or load legacy summaries."""
    from common.analysis.hessian.hessian_results import load_random_hessian_result

    return load_random_hessian_result(
        results_dir,
        expected_h_param=expected_h_param,
        requested_layers=requested_layers,
        expected_output_family=expected_output_family,
        rank_threshold=(
            _HESSIAN_RANK_THRESHOLD if rank_threshold is None else rank_threshold
        ),
    )


def _hessian_threshold_tex(threshold: float) -> str:
    exponent = int(math.floor(math.log10(float(threshold))))
    mantissa = float(threshold) / (10.0**exponent)
    if math.isclose(mantissa, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return rf"10^{{{exponent}}}"
    return rf"{mantissa:g}\times 10^{{{exponent}}}"


def _plot_random_hessian_summary(
    values_by_layer: dict,
    layers,
    *,
    ylabel: str,
    title: str,
    outpath: Path,
    lower_bound_zero: bool,
    empty_message: str | None = None,
) -> Path:
    """Plot random-point summaries using the shared QFIM figure style."""
    from common.analysis.hessian.hessian_plot import plot_hessian_summary

    return plot_hessian_summary(
        values_by_layer, layers, ylabel=ylabel, title=title, outpath=outpath,
        lower_bound_zero=lower_bound_zero, integer_ticks=lower_bound_zero,
        empty_message=empty_message,
    )


def visualize_hessian_results(
    results_dir: Path,
    figures_dir: Path,
    *,
    expected_h_param: float,
    layers=None,
    expected_output_family: str = "dpqc_reset",
    rank_threshold: float | None = None,
    spectrum_layers=None,
    spectrum_bins=50,
):
    """Render QFIM-style Hessian statistics and normalized curvature figures."""
    result = _load_random_hessian_result(
        results_dir,
        expected_h_param=expected_h_param,
        requested_layers=layers,
        expected_output_family=expected_output_family,
        rank_threshold=rank_threshold,
    )
    threshold_tex = _hessian_threshold_tex(result["threshold"])
    figures_dir = Path(figures_dir)
    rank_path = _plot_random_hessian_summary(
        result["rank_by_layer"],
        result["layers"],
        ylabel=rf"Hessian rank ($|\lambda_i| \geq {threshold_tex}$)",
        title=(
            f"Hessian rank at {result['num_samples']} random parameter points"
        ),
        outpath=figures_dir / "hessian_rank_random_points.pdf",
        lower_bound_zero=True,
    )
    condition_path = _plot_random_hessian_summary(
        result["condition_by_layer"],
        result["layers"],
        ylabel=(
            "Hessian condition number\n"
            rf"($|\lambda_i| \geq {threshold_tex}$)"
        ),
        title=(
            "Hessian condition number at "
            f"{result['num_samples']} random parameter points"
        ),
        outpath=figures_dir / "hessian_condition_number_random_points.pdf",
        lower_bound_zero=False,
        empty_message="Condition number undefined\n(no active Hessian eigenvalues)",
    )
    if result["hessian_by_layer"]:
        from common.analysis.hessian.hessian_curvature import save_hessian_curvature_figures
        from common.analysis.hessian.hessian_plot import save_hessian_statistic_figures

        save_hessian_statistic_figures(
            result,
            figures_dir=figures_dir,
            count_thresholds=cfg.QFIM_PATH_EIGCOUNT_THRESHOLDS,
            h_param=expected_h_param,
        )
        save_hessian_curvature_figures(
            result["hessian_by_layer"],
            h_param=expected_h_param,
            figures_dir=figures_dir,
            eigenvalues_by_layer=result["eigenvalues_by_layer"],
        )
        _save_hessian_spectrum(
            result, figures_dir=figures_dir,
            histogram_layers=spectrum_layers, bins=spectrum_bins,
        )
    else:
        print(
            "Skipping spectrum-dependent Hessian statistics and curvature figures: "
            f"{result['path']} contains only legacy rank/condition summaries. "
            "Re-run the Hessian compute stage to save full matrices; "
            "these quantities cannot be recovered from rank/condition summaries.",
            flush=True,
        )
    print(
        "Hessian visualization: saved available statistical figures to "
        f"{figures_dir}",
        flush=True,
    )
    return rank_path, condition_path


def run_hessian_workflow(args):
    """Compute/reuse Hessian matrices and derive the summary plots."""
    results_dir, figures_dir = _resolve_hessian_paths(args)
    if not args.reuse_hessian_results:
        command = [
            sys.executable, str(_MODULE_DIR / "DPQC_overparam_reset_hessian.py"),
            "--h-param", repr(float(args.h_param)),
            "--output-dir", str(results_dir),
            "--num-samples", str(int(args.hessian_num_samples)),
            "--parameter-seed", str(int(args.hessian_seed_base)),
            "--hvp-chunk-size", str(int(args.hessian_hvp_chunk_size)),
        ]
        if args.hessian_layers is not None:
            command.extend(("--layers", ",".join(map(str, args.hessian_layers))))
        if getattr(args, "parameter_bank_dir", None) is not None:
            command.extend(("--parameter-bank-dir", str(args.parameter_bank_dir)))
        subprocess.run(command, check=True, shell=False)
    return visualize_hessian_results(
        results_dir,
        figures_dir,
        expected_h_param=float(args.h_param),
        layers=args.hessian_layers,
        expected_output_family=str(args.output_family),
        rank_threshold=getattr(args, "hessian_rank_threshold", None),
        spectrum_layers=getattr(args, "hessian_spectrum_layers", None),
        spectrum_bins=getattr(args, "hessian_spectrum_bins", 50),
    )


def _load_gap_normalized_vqe_archive(archive_path, *, expected_h_param):
    """Read only energy history fields, without loading saved parameter arrays."""
    import numpy as np

    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Saved VQE energy histories were not found: {archive_path}")

    def scalar(archive, key, *, integer=False):
        value = np.asarray(archive[key])
        if (
            value.shape != () or not np.issubdtype(value.dtype, np.number)
            or np.iscomplexobj(value) or not np.isfinite(value)
        ):
            raise ValueError(f"VQE {key} must be one finite real scalar.")
        if integer and (not np.issubdtype(value.dtype, np.integer) or value <= 0):
            raise ValueError(f"VQE {key} must be a positive integer.")
        return value.item()

    with np.load(archive_path, allow_pickle=False) as archive:
        archived_h = scalar(archive, "h_param")
        if archived_h != float(expected_h_param):
            raise ValueError(f"VQE h_param mismatch: {archived_h} != {expected_h_param}.")
        saved_ground = scalar(archive, "smallest_eigval")
        runs, steps = scalar(archive, "num_runs", integer=True), scalar(archive, "steps", integer=True)
        layers = np.asarray(archive["vqe_layers"])
        if (
            layers.ndim != 1 or layers.size == 0
            or not np.issubdtype(layers.dtype, np.integer)
            or np.any(layers <= 0) or np.unique(layers).size != layers.size
        ):
            raise ValueError("VQE vqe_layers must contain unique positive integers.")
        final_energies = {}
        history_length = None
        for layer in layers:
            key = f"L{int(layer)}_energy_traces"
            values = np.asarray(archive[key])
            if (
                values.ndim != 2 or values.shape[0] != runs
                or values.shape[1] not in (steps, steps + 1)
                or not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
            ):
                raise ValueError(
                    f"VQE {key} must be a real array with {runs} runs and "
                    f"{steps} or {steps + 1} stored energies per run."
                )
            if history_length is not None and values.shape[1] != history_length:
                raise ValueError("VQE energy history lengths must match across layers.")
            history_length = values.shape[1]
            final_energies[int(layer)] = np.array(values[:, -1], dtype=np.float64)
        optimizer = np.asarray(archive["optimizer_name"]) if "optimizer_name" in archive else np.asarray("adam")
        if optimizer.shape != () or optimizer.dtype.kind not in "US":
            raise ValueError("VQE optimizer_name must be a scalar string.")
    return final_energies, saved_ground, {
        "source_archive": str(archive_path.resolve()),
        "source_energy_definition": "last saved energy-trace sample per run",
        "optimizer_name": str(optimizer.item()),
        "optimizer_steps": steps,
        "num_stored_energy_samples": history_length,
    }


def run_qfim_logdet_workflow(args):
    """Average pointwise log determinants from saved random-point spectra only."""
    import numpy as np
    from common.analysis.qfim.qfim_logdet import (
        compute_qfim_logdet,
        load_random_qfim_spectra,
        save_qfim_logdet_outputs,
    )

    selected_h = float(args.h_param)
    family = "dpqc_reset"
    from dpqc_reset_model import (
        UNITARY_PARAMS_PER_LAYER, _validate_model_metadata, reset_output_dir,
    )

    h_root = reset_output_dir(selected_h)
    _validate_model_metadata(h_root, selected_h, require_vqe_archive=False)
    parameters_per_layer = UNITARY_PARAMS_PER_LAYER

    results_dir = h_root / "numerical_results" / "qfim"
    figures_dir = h_root / "figures" / "qfim" / "logdet"
    prepared = {}
    # Validate both saved subsystems before creating either output.
    for keep_key, keep_wires in (("keep0123", (0, 1, 2, 3)), ("keep01234", (0, 1, 2, 3, 4))):
        loaded = load_random_qfim_spectra(
            results_dir / f"qfim_random_points_{keep_key}.npz",
            expected_h_param=selected_h,
            parameters_per_layer=parameters_per_layer,
        )
        metadata = dict(loaded["metadata"])
        if "keep_key" in metadata and str(metadata["keep_key"]) != keep_key:
            raise ValueError(f"Saved QFIM keep_key does not match {keep_key}.")
        if "keep_wires" in metadata and not np.array_equal(metadata["keep_wires"], keep_wires):
            raise ValueError(f"Saved QFIM keep_wires does not match {keep_wires}.")
        metadata.update(
            output_family=family,
            keep_key=keep_key,
            keep_wires=np.asarray(keep_wires, dtype=np.int64),
        )
        if "sampling_distribution" not in metadata:
            metadata.update(
                sampling_distribution="independent_uniform[-pi,pi)",
                sampling_distribution_source="DPQC_overparam_reset_qfim.py random-point sampler",
            )
        prepared[keep_key] = (
            compute_qfim_logdet(
                loaded["eigenvalues_by_layer"],
                kappa=getattr(args, "qfim_logdet_kappa", 1.0),
            ),
            loaded["source_path"],
            metadata,
        )

    outputs = {}
    for keep_key, (result, source_path, metadata) in prepared.items():
        outputs[keep_key] = save_qfim_logdet_outputs(
            result,
            figures_dir,
            keep_key=keep_key,
            title=f"Reset DPQC: {keep_key}",
            source_path=source_path,
            metadata=metadata,
        )
    print(f"Saved random-point QFIM log-determinant figures to: {figures_dir}")
    return outputs


def run_gap_normalized_energy_workflow(args):
    """Generate new optimization diagnostics using saved VQE energies only."""
    import numpy as np
    from common.analysis.energy.gap_normalized_energy import (
        save_gap_normalized_energy_outputs,
        spectral_gap_from_hamiltonian,
    )
    from common.analysis.hessian.hessian_curvature import hamiltonian_matrix_numpy

    selected_h = float(args.h_param)
    family = "dpqc_reset"
    from dpqc_reset_model import reset_output_dir, _validate_model_metadata

    h_root = reset_output_dir(selected_h)
    _validate_model_metadata(h_root, selected_h, require_vqe_archive=True)
    energy_dir = h_root / "numerical_results" / "energy"
    archive_path = energy_dir / "vqe_optimization_histories.npz"
    energies, saved_ground, metadata = _load_gap_normalized_vqe_archive(
        archive_path, expected_h_param=selected_h,
    )
    matrix = hamiltonian_matrix_numpy(selected_h)
    spectrum = spectral_gap_from_hamiltonian(matrix)
    ground_tolerance = 128 * np.finfo(np.float64).eps * max(1.0, np.linalg.norm(matrix, ord=2))
    if abs(saved_ground - spectrum["ground_energy"]) > ground_tolerance:
        raise ValueError("Saved VQE ground energy does not match the selected Hamiltonian.")
    metadata.update(output_family=family, saved_ground_energy=saved_ground)
    result = save_gap_normalized_energy_outputs(
        energies,
        h_param=selected_h,
        hamiltonian_matrix=matrix,
        figures_dir=h_root / "figures" / "energy",
        statistics_outpath=energy_dir / "gap_normalized_energy_statistics.npz",
        thresholds=SUCCESS_PROBABILITY_FIGURE_THRESHOLDS,
        metadata=metadata,
    )
    print(f"Spectral gap above the ground subspace: {result['spectral_gap']:.12g}")
    print(f"Saved gap-normalized energy figures to: {h_root / 'figures' / 'energy'}")
    return result


def _validate_qfim_metadata_ancestor(results_dir, h_param):
    """Require current reset model identity beside or above copied spectra."""
    from dpqc_reset_model import _validate_model_metadata

    directory = Path(results_dir).expanduser().resolve()
    for ancestor in (directory, *directory.parents):
        if (ancestor / "reset_model_metadata.json").is_file():
            _validate_model_metadata(ancestor, h_param, require_vqe_archive=False)
            return ancestor
    raise FileNotFoundError(
        "Reset-DPQC model metadata was not found in the QFIM input directory "
        f"or any ancestor: {directory}. Restore the matching reset_model_metadata.json."
    )


def run_qfim_spectrum_workflow(args):
    """Plot trial-averaged log10 probability densities for both saved subsystems.

    Each nonempty trial has unit area; all saved trials have equal weight
    (R=100 by default). The mean-density plot uses no peak division.
    """
    import numpy as np
    from dpqc_reset_model import reset_output_dir, UNITARY_PARAMS_PER_LAYER
    from common.analysis.qfim.qfim_logdet import load_random_qfim_spectra
    from common.analysis.qfim.qfim_spectrum import compute_qfim_spectrum_statistics, save_qfim_spectrum_outputs

    selected_h = float(args.h_param)
    h_root = reset_output_dir(selected_h)
    results_dir = getattr(args, "qfim_spectrum_results_dir", None)
    results_dir = (h_root / "numerical_results" / "qfim" if results_dir is None
                   else Path(results_dir).expanduser().resolve())
    figures_dir = getattr(args, "qfim_spectrum_figures_dir", None)
    figures_dir = (h_root / "figures" / "qfim" / "spectrum" if figures_dir is None
                   else Path(figures_dir).expanduser().resolve())
    _validate_qfim_metadata_ancestor(results_dir, selected_h)
    prepared = {}
    for keep_key, keep_wires in (("keep0123", (0, 1, 2, 3)), ("keep01234", (0, 1, 2, 3, 4))):
        loaded = load_random_qfim_spectra(
            results_dir / f"qfim_random_points_{keep_key}.npz",
            expected_h_param=selected_h, parameters_per_layer=UNITARY_PARAMS_PER_LAYER,
        )
        metadata = dict(loaded["metadata"])
        if "keep_key" in metadata and str(metadata["keep_key"]) != keep_key:
            raise ValueError(f"Saved QFIM keep_key does not match {keep_key}.")
        if "keep_wires" in metadata and not np.array_equal(metadata["keep_wires"], keep_wires):
            raise ValueError(f"Saved QFIM keep_wires does not match {keep_wires}.")
        metadata.update(output_family="dpqc_reset", keep_key=keep_key,
                        keep_wires=np.asarray(keep_wires, dtype=np.int64))
        statistics = compute_qfim_spectrum_statistics(
            loaded["eigenvalues_by_layer"], threshold=float(cfg.QFIM_EFFECTIVE_RANK_THRESHOLD),
            histogram_layers=getattr(args, "qfim_spectrum_layers", None),
            bins=getattr(args, "qfim_spectrum_bins", 50),
        )
        prepared[keep_key] = statistics, loaded["source_path"], metadata
    outputs = {}
    for keep_key, (statistics, source_path, metadata) in prepared.items():
        outputs[keep_key] = save_qfim_spectrum_outputs(
            statistics, figures_dir, keep_key=keep_key,
            title=f"Reset DPQC: {keep_key}, h={selected_h:g}",
            source_path=source_path, metadata=metadata,
        )
    print(f"Saved random-point QFIM spectrum figures to: {figures_dir}")
    return outputs


def _save_hessian_spectrum(result, *, figures_dir, histogram_layers=None, bins=50):
    from common.analysis.hessian.hessian_spectrum import compute_hessian_spectrum_statistics, save_hessian_spectrum_outputs

    statistics = compute_hessian_spectrum_statistics(
        result["eigenvalues_by_layer"], threshold=result["threshold"],
        histogram_layers=histogram_layers, bins=bins,
    )
    return save_hessian_spectrum_outputs(
        statistics, output_dir=Path(figures_dir) / "spectrum",
        metadata={"path": str(result["path"].resolve()), "output_family": "dpqc_reset"},
    )


def run_hessian_spectrum_workflow(args):
    """Derive magnitude spectra from saved matrices without Hessian computation."""
    results_dir, figures_dir = _resolve_hessian_paths(args)
    result = _load_random_hessian_result(
        results_dir, expected_h_param=float(args.h_param),
        requested_layers=args.hessian_layers, expected_output_family="dpqc_reset",
        rank_threshold=args.hessian_rank_threshold,
    )
    return _save_hessian_spectrum(
        result, figures_dir=figures_dir,
        histogram_layers=args.hessian_spectrum_layers, bins=args.hessian_spectrum_bins,
    )


def run_optimization_path_rank_workflow(args, *, allow_missing=False, allow_stale=False):
    from common.optimization_path.plot_optimization_path_rank import render_optimization_path_ranks

    return render_optimization_path_ranks(
        family="dpqc_reset", h_param=float(args.h_param), allow_missing=allow_missing,
        allow_stale=allow_stale,
    )


def run_saved_visualization(args):
    """Render all ordinary figures from existing numerical archives."""
    h_param = float(args.h_param)
    output_family = "dpqc_reset"
    INCLUDE_OPTIMIZATION_PATH_QFIM = not args.skip_optimization_path_qfim
    INCLUDE_QFIM_EIGS_BY_INDEX_LAYERS = not args.skip_qfim_eigs_by_index_layers
    INCLUDE_QFIM_TRACE_FIGURES = not args.skip_qfim_trace_figures

    import matplotlib
    import matplotlib.ticker as mticker
    import numpy as np
    from matplotlib.patches import Patch
    from common.analysis.energy.convergence_time import generate_convergence_time_outputs
    from common.plot import (
        new_fig_ax,
        plot_energy_error_history_logstat,
        save_fig,
        style_axes_for_prx,
    )
    from tqdm.auto import tqdm

    NP_REAL_DTYPE = np.float64
    NP_COMPLEX_DTYPE = np.complex128
    NP_INT_DTYPE = np.int64


    def _thr_tag(thr):
        return f"{float(thr):.0e}".replace("+", "")


    def normalize_dpqc_vqe_optimizer_name(name):
        normalized = "_".join(str(name).strip().casefold().replace("-", " ").split())
        aliases = {
            "adam": "adam", "gd": "gradient_descent",
            "gradient_descent": "gradient_descent",
            "deterministic_gradient_descent": "gradient_descent",
        }
        if normalized not in aliases:
            raise ValueError(f"Unsupported saved DPQC optimizer: {name!r}.")
        return aliases[normalized]


    def dpqc_vqe_optimizer_display_name(name):
        return {
            "adam": "Adam", "gradient_descent": "Deterministic Gradient Descent",
        }[normalize_dpqc_vqe_optimizer_name(name)]


    def _load_npz_result_unchecked(path):
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}


    def _validate_result_h_param(
        result: dict,
        result_path,
        *,
        required: bool = False,
    ) -> None:
        """Ensure an archive belongs to the h value selected on the CLI."""
        if "h_param" not in result:
            if required:
                raise KeyError(
                    "The required DPQC archive does not contain h_param metadata: "
                    f"{Path(result_path).resolve()}"
                )
            return

        archived_value = np.asarray(result["h_param"])
        if (
            archived_value.size != 1
            or not np.issubdtype(archived_value.dtype, np.number)
            or np.iscomplexobj(archived_value)
        ):
            raise ValueError(
                "Saved h_param must be one real numeric scalar in archive: "
                f"{Path(result_path).resolve()}"
            )
        archived_h_param = float(archived_value.reshape(-1)[0])
        if not math.isfinite(archived_h_param):
            raise ValueError(
                "Saved h_param must be finite in archive: "
                f"{Path(result_path).resolve()}"
            )
        if NP_REAL_DTYPE(archived_h_param) != NP_REAL_DTYPE(h_param):
            raise ValueError(
                "Saved DPQC h_param does not match --h-param: "
                f"{archived_h_param} != {h_param} in "
                f"{Path(result_path).resolve()}"
            )


    def load_npz_result(result_path) -> dict:
        """Load one h-scoped archive and validate h metadata when available."""
        result = _load_npz_result_unchecked(str(result_path))
        _validate_result_h_param(result, result_path, required=False)
        return result

    # ============================================================
    # Shared constants / helpers
    # ============================================================
    num_system_qubits = 5
    tolerance = cfg.TOLERANCE
    steps = cfg.STEPS
    num_runs = int(cfg.NUM_RUNS)
    if num_runs <= 0:
        raise ValueError("cfg.NUM_RUNS must be a positive integer.")
    lr = cfg.LEARNING_RATE

    # Optimization-history sampling cadence used by history plots.
    eps = 1e-12
    sample_every = cfg.SAMPLE_EVERY

    # Optimization-history sampling points used for history plots.  Iteration 1
    # is used instead of iteration 0 so the optimized-path parameters are sampled at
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

    import dpqc_reset_model as reset_model

    NUM_BLOCKS = reset_model.NUM_BLOCKS
    PARAMS_PER_BLOCK = reset_model.PARAMS_PER_BLOCK
    EXTRA_PARAMS_PER_LAYER = reset_model.NUM_TRAINABLE_FEED_FORWARD_PARAMS
    n_param_per_layer = NUM_BLOCKS * PARAMS_PER_BLOCK + EXTRA_PARAMS_PER_LAYER

    TOP, LEFT, RIGHT, BOTTOM, ANC_CENTER, FRESH_ANCILLA = 0, 1, 2, 3, 4, 5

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


    def make_layer_legend_handles(layer_list, cmap, *, alpha=0.25):
        n = max(len(layer_list), 1)

        return [
            Patch(
                facecolor=cmap(idx / n),
                edgecolor=cmap(idx / n),
                alpha=alpha,
                label=f"L{L}",
            )
            for idx, L in enumerate(layer_list)
        ]


    def violin_width_from_positions(positions, *, scale=0.60, default=0.75):
        positions = np.asarray(positions, dtype=NP_REAL_DTYPE)

        return (
            scale * np.min(np.diff(np.sort(positions)))
            if positions.size > 1
            else default
        )


    def style_violin(vp, color, *, alpha=0.20, lw=1.0, line_color=None):
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(alpha)
            body.set_linewidth(lw)

        line_color = color if line_color is None else line_color

        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            artist = vp.get(key)
            if artist is not None:
                artist.set_color(line_color)
                artist.set_linewidth(lw)


    def style_violin_bodies(vp, colors, *, alpha=0.20, lw=1.0, line_color=None):
        for body, color in zip(vp["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(alpha)
            body.set_linewidth(lw)

        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            artist = vp.get(key)
            if artist is not None:
                if line_color is not None:
                    artist.set_color(line_color)
                artist.set_linewidth(lw)


    def _beeswarm_offsets_1d(
        y_for_layout: np.ndarray,
        *,
        max_width: float = 0.32,
        nbins: Optional[int] = None,
    ) -> np.ndarray:
        y = np.asarray(y_for_layout, dtype=NP_REAL_DTYPE).reshape(-1)
        n = int(y.size)

        if n == 0:
            return np.asarray([], dtype=NP_REAL_DTYPE)

        if n == 1:
            return np.zeros(1, dtype=NP_REAL_DTYPE)

        if nbins is None:
            nbins = max(6, int(np.ceil(np.sqrt(n))))

        ymin = float(np.min(y))
        ymax = float(np.max(y))

        if np.isclose(ymin, ymax):
            bin_ids = np.zeros(n, dtype=NP_INT_DTYPE)
        else:
            edges = np.linspace(ymin, ymax, nbins + 1)
            bin_ids = np.digitize(y, edges[1:-1], right=False).astype(NP_INT_DTYPE)

        offsets = np.zeros(n, dtype=NP_REAL_DTYPE)

        for b in np.unique(bin_ids):
            inds = np.where(bin_ids == b)[0]
            m = int(inds.size)

            if m <= 1:
                offsets[inds] = 0.0
                continue

            inds = inds[np.argsort(y[inds])]

            order = np.zeros(m, dtype=NP_REAL_DTYPE)

            for k in range(1, m):
                amp = (k + 1) // 2
                sign = 1.0 if k % 2 == 1 else -1.0
                order[k] = sign * amp

            max_abs = np.max(np.abs(order))

            if max_abs > 0.0:
                order = order / max_abs * max_width

            offsets[inds] = order

        return offsets


    def plot_beeswarm_by_layer(
        datasets,
        layer_list,
        *,
        cmap,
        ylabel,
        title,
        outpath,
        point_size: float = 18.0,
        alpha: float = 0.65,
        edge_lw: float = 0.25,
        max_width: float = 0.32,
        log_scale: bool = False,
        eps: float = 1e-12,
    ):
        positions = np.asarray(layer_list, dtype=NP_REAL_DTYPE)

        fig, ax = new_fig_ax(outside_legend=False)

        for idx, (L, values) in enumerate(zip(layer_list, datasets)):
            color = cmap(idx / len(layer_list))

            y = np.asarray(values, dtype=NP_REAL_DTYPE).reshape(-1)

            # A thresholded detail view can legitimately leave a layer empty.
            # Skip non-finite/empty inputs before computing layout bins or a
            # median, while keeping every layer position on the x-axis.
            y = y[np.isfinite(y)]
            if y.size == 0:
                continue

            if log_scale:
                y_plot = np.maximum(y, eps)
                y_for_layout = np.log10(y_plot)
            else:
                y_plot = y
                y_for_layout = y

            offsets = _beeswarm_offsets_1d(
                y_for_layout,
                max_width=max_width,
            )

            x = np.asarray(L, dtype=NP_REAL_DTYPE) + offsets

            ax.scatter(
                x,
                y_plot,
                s=point_size,
                alpha=alpha,
                color=color,
                edgecolors="black",
                linewidths=edge_lw,
                zorder=3,
            )

            median_y = np.median(y_plot)

            ax.hlines(
                median_y,
                xmin=float(L) - max_width,
                xmax=float(L) + max_width,
                color="black",
                linewidth=1.0,
                zorder=4,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([str(L) for L in layer_list])
        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        if log_scale:
            ax.set_yscale("log")
            ax.grid(True, which="both", axis="y", alpha=0.3)
        else:
            ax.grid(True, axis="y", alpha=0.3)

        save_fig(fig, ax, outpath, outside_legend=False)


    def plot_history_violin(
        data_by_layer,
        layer_list,
        *,
        sample_iters,
        x_groups,
        offset_span,
        violin_width,
        cmap,
        ylabel,
        title,
        outpath,
        transform,
        log_scale: bool = True,
        xlabel="Iterations",
    ):
        fig, ax = new_fig_ax(outside_legend=True)
        n = len(layer_list)
        handles = []

        for idx, L in enumerate(layer_list):
            color = cmap(idx / n)
            handles.append(
                Patch(
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.25,
                    label=f"L{L}",
                )
            )

            offset = (idx - (n - 1) / 2) * (offset_span / n)
            positions = x_groups + offset

            runs = np.asarray(data_by_layer[L], dtype=NP_REAL_DTYPE)
            datasets = [transform(runs[:, t]) for t in sample_iters]

            vp = ax.violinplot(
                datasets,
                positions=positions,
                widths=violin_width,
                showmeans=False,
                showmedians=True,
                showextrema=True,
            )
            style_violin(vp, color, alpha=0.20, lw=1.0)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x_groups)
        ax.set_xticklabels([str(t) for t in sample_iters], rotation=45, ha="right")

        if log_scale:
            ax.set_yscale("log")

        ax.grid(True, which="both", alpha=0.3)
        ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc="upper left")

        save_fig(fig, ax, outpath, outside_legend=True)


    def plot_violin_by_layer(
        datasets,
        layer_list,
        *,
        cmap,
        ylabel,
        title,
        outpath,
        alpha=0.20,
        lw=1.0,
        line_color=None,
        show_legend: bool = True,
        log_scale: bool = False,
    ):
        positions = np.asarray(layer_list, dtype=NP_REAL_DTYPE)
        colors = [cmap(idx / len(layer_list)) for idx in range(len(layer_list))]

        fig, ax = new_fig_ax(outside_legend=show_legend)

        vp = ax.violinplot(
            datasets,
            positions=positions,
            widths=violin_width_from_positions(positions),
            showmeans=False,
            showmedians=True,
            showextrema=True,
        )
        style_violin_bodies(vp, colors, alpha=alpha, lw=lw, line_color=line_color)

        ax.set_xticks(positions)
        ax.set_xticklabels([str(L) for L in layer_list])
        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        if log_scale:
            ax.set_yscale("log")
            ax.grid(True, which="both", axis="y", alpha=0.3)
        else:
            ax.grid(True, axis="y", alpha=0.3)

        if show_legend:
            ax.legend(
                handles=make_layer_legend_handles(layer_list, cmap),
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
            )

        save_fig(fig, ax, outpath, outside_legend=show_legend)


    def plot_single_line_by_layer(
        x,
        y,
        *,
        ylabel,
        title,
        outpath,
        label,
        ylim=None,
    ):
        fig, ax = new_fig_ax(outside_legend=False)

        ax.plot(x, y, marker="o", linestyle="-", label=label)
        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)

        if ylim is not None:
            ax.set_ylim(*ylim)

        ax.grid(True, alpha=0.3)

        save_fig(fig, ax, outpath, outside_legend=False)


    def _warn_skip_success_probability_figure(message: str) -> None:
        warnings.warn(
            "Skipping multiple-accuracy success-probability figure: "
            f"{message}",
            RuntimeWarning,
            stacklevel=2,
        )


    def _success_probability_result_for_figure(result: dict, *, thresholds=None) -> dict:
        """Recompute plot summaries at the figure-specific thresholds."""
        thresholds = np.asarray(
            SUCCESS_PROBABILITY_FIGURE_THRESHOLDS if thresholds is None else thresholds,
            dtype=NP_REAL_DTYPE,
        )
        if thresholds.ndim != 1 or thresholds.size == 0:
            raise ValueError(
                "SUCCESS_PROBABILITY_FIGURE_THRESHOLDS must be a non-empty "
                "one-dimensional sequence"
            )
        if not np.all(np.isfinite(thresholds)) or np.any(thresholds <= 0.0):
            raise ValueError(
                "SUCCESS_PROBABILITY_FIGURE_THRESHOLDS must contain only "
                "positive finite values"
            )
        if np.any(np.diff(thresholds) >= 0.0):
            raise ValueError(
                "SUCCESS_PROBABILITY_FIGURE_THRESHOLDS must be strictly decreasing"
            )

        if "layers" not in result or "num_trials" not in result:
            raise ValueError("archive is missing 'layers' or 'num_trials'")

        layers = np.asarray(result["layers"])
        if layers.ndim != 1 or layers.size == 0:
            raise ValueError("'layers' must be a non-empty one-dimensional array")

        try:
            num_trials_array = np.asarray(
                result["num_trials"],
                dtype=NP_REAL_DTYPE,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("'num_trials' must be a numeric scalar") from exc
        if (
            num_trials_array.size != 1
            or not np.isfinite(num_trials_array.reshape(-1)[0])
            or num_trials_array.reshape(-1)[0]
            != np.rint(num_trials_array.reshape(-1)[0])
        ):
            raise ValueError("'num_trials' must be one finite integer scalar")
        num_trials = int(num_trials_array.reshape(-1)[0])
        if num_trials <= 0:
            raise ValueError("'num_trials' must be positive")

        if "final_energy_errors" in result:
            try:
                final_energy_errors = np.asarray(
                    result["final_energy_errors"],
                    dtype=NP_REAL_DTYPE,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "'final_energy_errors' must be a numeric array"
                ) from exc
        else:
            if "final_energies" not in result:
                raise ValueError(
                    "archive is missing both 'final_energy_errors' and "
                    "'final_energies'"
                )
            ground_energy_key = (
                "ground_energy"
                if "ground_energy" in result
                else "smallest_eigval"
            )
            if ground_energy_key not in result:
                raise ValueError(
                    "archive with 'final_energies' is missing 'ground_energy' "
                    "and 'smallest_eigval'"
                )
            try:
                final_energies = np.asarray(
                    result["final_energies"],
                    dtype=NP_REAL_DTYPE,
                )
                ground_energy_array = np.asarray(
                    result[ground_energy_key],
                    dtype=NP_REAL_DTYPE,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "'final_energies' and the ground energy must be numeric"
                ) from exc
            if ground_energy_array.size != 1 or not np.isfinite(
                ground_energy_array.reshape(-1)[0]
            ):
                raise ValueError("ground energy must be one finite scalar")
            final_energy_errors = np.maximum(
                final_energies - ground_energy_array.reshape(-1)[0],
                0.0,
            )

        expected_error_shape = (layers.size, num_trials)
        if final_energy_errors.shape != expected_error_shape:
            raise ValueError(
                f"'final_energy_errors' has shape {final_energy_errors.shape}; "
                f"expected {expected_error_shape}"
            )
        if not np.all(np.isfinite(final_energy_errors)):
            raise ValueError("'final_energy_errors' contains a non-finite value")
        if np.any(final_energy_errors < 0.0):
            raise ValueError("'final_energy_errors' contains a negative value")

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

        figure_result = dict(result)
        figure_result.update(
            thresholds=thresholds,
            tolerances=thresholds,
            success_indicators=success_indicators,
            success_counts=success_counts,
            success_probabilities=success_probabilities,
        )
        return figure_result


    def _validated_success_probability_data(result: dict, *, expected_thresholds=None):
        """Validate and normalize the dedicated multiple-accuracy archive."""
        expected_thresholds = np.asarray(
            SUCCESS_PROBABILITY_FIGURE_THRESHOLDS
            if expected_thresholds is None else expected_thresholds,
            dtype=NP_REAL_DTYPE,
        )
        required_keys = {
            "layers",
            "num_trials",
            "success_counts",
            "success_probabilities",
        }
        missing_keys = sorted(required_keys.difference(result))
        if missing_keys:
            raise ValueError(
                "archive is missing required key(s): "
                + ", ".join(repr(key) for key in missing_keys)
            )

        if "thresholds" not in result and "tolerances" not in result:
            raise ValueError(
                "archive is missing both 'thresholds' and 'tolerances'"
            )

        try:
            layers_float = np.asarray(
                result["layers"],
                dtype=NP_REAL_DTYPE,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("'layers' must be a numeric one-dimensional array") from exc

        if layers_float.ndim != 1 or layers_float.size == 0:
            raise ValueError("'layers' must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(layers_float)):
            raise ValueError("'layers' contains a non-finite value")
        if not np.all(layers_float == np.rint(layers_float)):
            raise ValueError("'layers' must contain only integer values")

        try:
            layers = layers_float.astype(NP_INT_DTYPE)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("'layers' contains a value outside the integer range") from exc

        if np.any(layers <= 0):
            raise ValueError("'layers' must contain only positive integers")
        if np.unique(layers).size != layers.size:
            raise ValueError("'layers' contains duplicate entries")

        threshold_key = "thresholds" if "thresholds" in result else "tolerances"
        try:
            thresholds = np.asarray(
                result[threshold_key],
                dtype=NP_REAL_DTYPE,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"'{threshold_key}' must be a numeric one-dimensional array"
            ) from exc

        if thresholds.ndim != 1:
            raise ValueError(f"'{threshold_key}' must be one-dimensional")
        if (
            thresholds.size != expected_thresholds.size
            or not np.all(np.isfinite(thresholds))
            or np.any(thresholds <= 0.0)
        ):
            raise ValueError(
                f"'{threshold_key}' must contain the "
                f"{expected_thresholds.size} configured positive "
                "finite accuracy levels"
            )

        if "thresholds" in result and "tolerances" in result:
            try:
                tolerance_alias = np.asarray(
                    result["tolerances"],
                    dtype=NP_REAL_DTYPE,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "'tolerances' must be a numeric one-dimensional array"
                ) from exc

            if (
                tolerance_alias.shape != np.asarray(result["thresholds"]).shape
                or not np.allclose(
                    tolerance_alias,
                    np.asarray(result["thresholds"], dtype=NP_REAL_DTYPE),
                    rtol=1e-12,
                    atol=0.0,
                )
            ):
                raise ValueError(
                    "'thresholds' and its 'tolerances' alias are inconsistent"
                )

        threshold_order = []
        for expected_threshold in expected_thresholds:
            matching = np.flatnonzero(
                np.isclose(
                    thresholds,
                    expected_threshold,
                    rtol=1e-12,
                    atol=0.0,
                )
            )
            if matching.size != 1:
                raise ValueError(
                    f"'{threshold_key}' must contain exactly one "
                    f"{expected_threshold:.8g} entry"
                )
            threshold_order.append(int(matching[0]))

        try:
            num_trials_array = np.asarray(
                result["num_trials"],
                dtype=NP_REAL_DTYPE,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("'num_trials' must be a numeric scalar") from exc

        if (
            num_trials_array.size != 1
            or not np.isfinite(num_trials_array.reshape(-1)[0])
            or num_trials_array.reshape(-1)[0]
            != np.rint(num_trials_array.reshape(-1)[0])
        ):
            raise ValueError("'num_trials' must be one finite integer scalar")
        num_trials = int(num_trials_array.reshape(-1)[0])

        expected_shape = (layers.size, thresholds.size)
        try:
            success_probabilities = np.asarray(
                result["success_probabilities"],
                dtype=NP_REAL_DTYPE,
            )
            success_counts_float = np.asarray(
                result["success_counts"],
                dtype=NP_REAL_DTYPE,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "'success_probabilities' and 'success_counts' must be numeric arrays"
            ) from exc

        if success_probabilities.shape != expected_shape:
            raise ValueError(
                "'success_probabilities' has shape "
                f"{success_probabilities.shape}; expected {expected_shape}"
            )
        if success_counts_float.shape != expected_shape:
            raise ValueError(
                f"'success_counts' has shape {success_counts_float.shape}; "
                f"expected {expected_shape}"
            )
        if not np.all(np.isfinite(success_probabilities)):
            raise ValueError("'success_probabilities' contains a non-finite value")

        probability_slack = 1e-12
        if np.any(success_probabilities < -probability_slack) or np.any(
            success_probabilities > 1.0 + probability_slack
        ):
            raise ValueError(
                "'success_probabilities' contains a value outside [0, 1]"
            )
        success_probabilities = np.clip(success_probabilities, 0.0, 1.0)

        if (
            not np.all(np.isfinite(success_counts_float))
            or not np.all(success_counts_float == np.rint(success_counts_float))
        ):
            raise ValueError("'success_counts' must contain only finite integers")
        if np.any(success_counts_float < 0) or np.any(
            success_counts_float > num_trials
        ):
            raise ValueError(
                "'success_counts' contains a value outside [0, num_trials]"
            )
        success_counts = success_counts_float.astype(NP_INT_DTYPE)

        if not np.allclose(
            success_probabilities,
            success_counts.astype(NP_REAL_DTYPE) / num_trials,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "'success_probabilities' is inconsistent with "
                "'success_counts / num_trials'"
            )

        threshold_order = np.asarray(threshold_order, dtype=NP_INT_DTYPE)
        thresholds = thresholds[threshold_order]
        success_probabilities = success_probabilities[:, threshold_order]
        success_counts = success_counts[:, threshold_order]

        # A smaller tolerance cannot have more successes than a larger one.
        if np.any(np.diff(success_counts, axis=1) > 0):
            raise ValueError(
                "'success_counts' is not monotone across decreasing tolerances"
            )

        layer_order = np.argsort(layers, kind="stable")
        return (
            layers[layer_order],
            thresholds,
            success_probabilities[layer_order],
            success_counts[layer_order],
            num_trials,
        )


    def _success_probability_threshold_label(threshold: float) -> str:
        """Format the requested decade-spanning tolerances exactly."""
        threshold = float(threshold)
        if np.isclose(threshold, 1.0, rtol=1e-12, atol=0.0):
            return r"$\delta=1.0$"

        hundredths = int(np.rint(100.0 * threshold))
        if 1 <= hundredths <= 10 and np.isclose(
            threshold,
            hundredths * 1e-2,
            rtol=1e-12,
            atol=0.0,
        ):
            if hundredths == 1:
                return r"$\delta=10^{-2}$"
            if hundredths == 10:
                return r"$\delta=10^{-1}$"
            return rf"$\delta={hundredths}\times 10^{{-2}}$"

        exponent = int(np.floor(np.log10(threshold)))
        mantissa = threshold / (10.0 ** exponent)
        if np.isclose(mantissa, 1.0, rtol=1e-12, atol=0.0):
            return rf"$\delta=10^{{{exponent}}}$"
        return rf"$\delta={mantissa:.3g}\times 10^{{{exponent}}}$"


    def plot_success_probability_multiple_tolerances(
        layers,
        thresholds,
        success_probabilities,
        *,
        num_trials: int,
        outpath: str,
        only_threshold: Optional[float] = None,
    ) -> None:
        """Plot one empirical VQE success-probability curve per tolerance."""
        layers = np.asarray(layers, dtype=NP_INT_DTYPE)
        thresholds = np.asarray(thresholds, dtype=NP_REAL_DTYPE)
        success_probabilities = np.asarray(
            success_probabilities,
            dtype=NP_REAL_DTYPE,
        )
        expected_shape = (layers.size, thresholds.size)
        if success_probabilities.shape != expected_shape:
            raise ValueError(
                "Success-probability array has shape "
                f"{success_probabilities.shape}; expected {expected_shape}."
            )

        if only_threshold is not None:
            requested_threshold = float(only_threshold)
            matching = np.flatnonzero(
                np.isclose(
                    thresholds,
                    requested_threshold,
                    rtol=1e-12,
                    atol=0.0,
                )
            )
            if matching.size != 1:
                raise ValueError(
                    "Expected exactly one success-probability threshold matching "
                    f"{requested_threshold:g}; found {matching.size}."
                )
            thresholds = thresholds[matching]
            success_probabilities = success_probabilities[:, matching]

        colors = matplotlib.colormaps.get_cmap("viridis")(
            np.linspace(0.08, 0.92, thresholds.size)
        )
        markers = ("o", "s", "^", "D", "P", "v", "X")
        linestyles = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)))

        fig, ax = new_fig_ax(outside_legend=True)

        threshold_plot_order = np.argsort(thresholds, kind="stable")
        for plot_index, threshold_index in enumerate(threshold_plot_order):
            threshold = thresholds[threshold_index]
            ax.plot(
                layers,
                success_probabilities[:, threshold_index],
                color=colors[plot_index],
                marker=markers[plot_index % len(markers)],
                linestyle=linestyles[plot_index % len(linestyles)],
                linewidth=1.35,
                markersize=4.5,
                label=_success_probability_threshold_label(threshold),
                zorder=3,
            )

        ax.set_xlabel(r"Number of Layers $L$")
        ax.set_ylabel(
            r"Empirical success probability $\widehat{S}_L(\delta)$"
        )
        if thresholds.size == 1:
            title = (
                "Success probability at "
                f"{_success_probability_threshold_label(thresholds[0])} "
                f"({num_trials} independent trials)"
            )
        else:
            title = (
                "Success probability at multiple accuracy levels "
                f"({num_trials} independent trials)"
            )
        ax.set_title(title)
        ax.set_xticks(layers)
        ax.set_xticklabels([str(int(layer)) for layer in layers])
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(
            title=rf"$R={int(num_trials)}$ independent trials",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
        )

        save_fig(fig, ax, outpath, outside_legend=True)


    def render_success_probability_multiple_tolerances_figure(
        *,
        result_path: str,
        outpath: str,
        delta_one_outpath: Optional[str] = None,
    ) -> bool:
        """Load, validate, and render the optional success-probability figures."""
        if not os.path.exists(result_path):
            _warn_skip_success_probability_figure(
                f"result file was not found: {result_path}"
            )
            return False

        try:
            result = load_npz_result(result_path)
        except (OSError, ValueError, KeyError) as exc:
            _warn_skip_success_probability_figure(
                f"could not load result file {result_path}: {exc}"
            )
            return False

        recompute_error = None
        try:
            result_for_figure = _success_probability_result_for_figure(result)
        except (TypeError, ValueError, OverflowError) as exc:
            # Backward compatibility for summary-only archives that already use
            # the configured figure thresholds.
            recompute_error = exc
            result_for_figure = result

        try:
            (
                layers,
                thresholds,
                success_probabilities,
                _success_counts,
                num_trials,
            ) = _validated_success_probability_data(result_for_figure)
        except (TypeError, ValueError, OverflowError) as exc:
            recompute_detail = (
                ""
                if recompute_error is None
                else f"; could not recompute from final energies: {recompute_error}"
            )
            _warn_skip_success_probability_figure(
                f"invalid archive {result_path}: {exc}{recompute_detail}"
            )
            return False

        plot_success_probability_multiple_tolerances(
            layers,
            thresholds,
            success_probabilities,
            num_trials=num_trials,
            outpath=outpath,
        )
        if delta_one_outpath is not None:
            # The separate delta=1 figure keeps its original meaning even though
            # delta=1 is separate from the multiple-tolerance curves.
            try:
                delta_one_result = _success_probability_result_for_figure(
                    result, thresholds=(1.0,),
                )
                (
                    delta_layers, delta_thresholds, delta_probabilities,
                    _delta_counts, delta_num_trials,
                ) = _validated_success_probability_data(
                    delta_one_result, expected_thresholds=(1.0,),
                )
            except (TypeError, ValueError, OverflowError) as exc:
                warnings.warn(
                    "Skipping the separate delta=1 success-probability figure: "
                    f"saved final energies are unavailable or invalid: {exc}",
                    RuntimeWarning, stacklevel=2,
                )
                return True
            plot_success_probability_multiple_tolerances(
                delta_layers,
                delta_thresholds,
                delta_probabilities,
                num_trials=delta_num_trials,
                outpath=delta_one_outpath,
                only_threshold=1.0,
            )
        return True


    save_dir = str(reset_model.reset_output_dir(h_param))
    reset_model._validate_model_metadata(Path(save_dir), h_param, require_vqe_archive=True)

    energy_fig_dir = os.path.join(save_dir, "figures", "energy")
    qfim_fig_dir = os.path.join(save_dir, "figures", "qfim")
    qfim_abs_entry_sum_dir = os.path.join(qfim_fig_dir, "abs_entry_sum")
    qfim_trace_dir = os.path.join(qfim_fig_dir, "qfim_trace")
    qfim_eigs_dir = os.path.join(qfim_fig_dir, "qfim_eigs")
    qfim_eigs_dir_red4 = os.path.join(qfim_eigs_dir, "reduced_keep_0123")
    qfim_eigs_dir_red5 = os.path.join(qfim_eigs_dir, "reduced_keep_01234")
    qfim_eigcount_dir = os.path.join(qfim_fig_dir, "qfim_eigcount")
    qfim_eigcount_random_dir = os.path.join(qfim_eigcount_dir, "random_points")
    qfim_eigcount_optimization_path_dir = os.path.join(
        qfim_eigcount_dir,
        "optimization_path",
    )
    qfim_eigcount_optimization_path_mean_dir = os.path.join(
        qfim_eigcount_optimization_path_dir,
        "mean",
    )
    qfim_eigcount_optimization_path_min_dir = os.path.join(
        qfim_eigcount_optimization_path_dir,
        "min",
    )
    qfim_rank_dir = os.path.join(qfim_fig_dir, "rank")
    qfim_rank_random_dir = os.path.join(qfim_rank_dir, "random_points")
    qfim_shannon_entropy_dir = os.path.join(qfim_fig_dir, "shannon_entropy")
    circuit_dir = os.path.join(save_dir, "optimized_circuits")
    numerical_results_dir = os.path.join(save_dir, "numerical_results")
    energy_results_dir = os.path.join(numerical_results_dir, "energy")
    qfim_results_dir = os.path.join(numerical_results_dir, "qfim")

    def _load_layer_arrays_from_npz(
        result: dict,
        layers,
        suffix: Optional[str] = None,
        *,
        dtype=None,
    ) -> dict:
        arrays_by_layer = {}

        for L in layers:
            L_int = int(L)
            key = f"L{L_int}" if suffix is None else f"L{L_int}_{suffix}"

            if key not in result:
                continue

            arr = np.asarray(result[key])
            if dtype is not None:
                arr = arr.astype(dtype, copy=False)
            arrays_by_layer[L_int] = arr

        return arrays_by_layer


    cmap = matplotlib.colormaps.get_cmap("viridis")


    # ============================================================
    # Load VQE numerical results and generate energy figures
    # ============================================================
    vqe_optimization_result_path = os.path.join(
        energy_results_dir,
        "vqe_optimization_histories.npz",
    )

    vqe_optimization_results = load_npz_result(vqe_optimization_result_path)
    _validate_result_h_param(
        vqe_optimization_results,
        vqe_optimization_result_path,
        required=True,
    )

    if "optimizer_name" in vqe_optimization_results:
        archived_optimizer = np.asarray(
            vqe_optimization_results["optimizer_name"]
        )
        if archived_optimizer.shape != ():
            raise ValueError(
                "optimizer_name must be a scalar string in the VQE archive: "
                f"{vqe_optimization_result_path}"
            )
        archived_optimizer_value = archived_optimizer.item()
        if isinstance(archived_optimizer_value, bytes):
            archived_optimizer_value = archived_optimizer_value.decode("utf-8")
        vqe_optimizer_name = normalize_dpqc_vqe_optimizer_name(
            archived_optimizer_value
        )
    else:
        # Every archive produced before optimizer provenance was added used Adam.
        vqe_optimizer_name = "adam"

    vqe_optimizer_label = dpqc_vqe_optimizer_display_name(vqe_optimizer_name)
    vqe_optimizer_title_suffix = f" ({vqe_optimizer_label})"
    print(f"Loaded {output_family} numerical results from: {Path(numerical_results_dir).resolve()}")
    print(f"Loaded VQE optimizer: {vqe_optimizer_label}")

    # Create output directories only after confirming that the selected h has a
    # valid VQE archive.  Raw numerical archives are treated as inputs; the only
    # numerical files written below contain derived plotting statistics only.
    _output_dirs = (
        save_dir,
        energy_fig_dir,
        qfim_fig_dir,
        qfim_abs_entry_sum_dir,
        qfim_eigs_dir,
        qfim_eigs_dir_red4,
        qfim_eigs_dir_red5,
        qfim_eigcount_dir,
        qfim_eigcount_random_dir,
        qfim_rank_dir,
        qfim_rank_random_dir,
        qfim_shannon_entropy_dir,
        circuit_dir,
    )
    if INCLUDE_QFIM_TRACE_FIGURES:
        _output_dirs += (qfim_trace_dir,)
    if INCLUDE_OPTIMIZATION_PATH_QFIM:
        _output_dirs += (
            qfim_eigcount_optimization_path_dir,
            qfim_eigcount_optimization_path_mean_dir,
            qfim_eigcount_optimization_path_min_dir,
        )
    for _output_dir in _output_dirs:
        os.makedirs(_output_dir, exist_ok=True)

    vqe_layer_list = [
        int(L)
        for L in np.asarray(vqe_optimization_results["vqe_layers"], dtype=NP_INT_DTYPE)
    ]
    qfim_layer_list = [
        int(L)
        for L in np.asarray(vqe_optimization_results["qfim_layers"], dtype=NP_INT_DTYPE)
    ]
    sample_iters = np.asarray(vqe_optimization_results["sample_iters"], dtype=NP_INT_DTYPE)
    steps = int(np.asarray(vqe_optimization_results["steps"]).item())
    num_runs = int(np.asarray(vqe_optimization_results["num_runs"]).item())
    tolerance = NP_REAL_DTYPE(
        np.asarray(vqe_optimization_results.get("tolerance", tolerance)).item()
    )
    smallest_eigval = NP_REAL_DTYPE(
        np.asarray(vqe_optimization_results["smallest_eigval"]).item()
    )

    energy_traces_by_layer = _load_layer_arrays_from_npz(
        vqe_optimization_results,
        vqe_layer_list,
        "energy_traces",
        dtype=NP_REAL_DTYPE,
    )
    grad_norm_traces_by_layer = _load_layer_arrays_from_npz(
        vqe_optimization_results,
        vqe_layer_list,
        "grad_norm_traces",
        dtype=NP_REAL_DTYPE,
    )
    from common.analysis.energy.vqe_stopping_results import (
        history_xlabel, load_stopping_metadata, write_stopping_outputs,
    )
    stopping_metadata = load_stopping_metadata(
        vqe_optimization_results, vqe_layer_list,
        num_runs=num_runs, optimizer_steps=steps,
    )
    from common.analysis.energy.optimization_trajectory_heatmaps import save_vqe_trajectory_heatmaps
    from common.analysis.energy.vqe_loss_heatmap import run_saved_loss_heatmap_visualization

    save_vqe_trajectory_heatmaps(
        vqe_optimization_results, family="dpqc_reset", save_dir=save_dir,
        energy_traces_by_layer=energy_traces_by_layer,
    )
    run_saved_loss_heatmap_visualization(family="dpqc_reset", h_param=args.h_param)
    stopping_outputs = write_stopping_outputs(
        stopping_metadata, energy_fig_dir,
        source_archive=vqe_optimization_result_path,
    )
    theta_history = _load_layer_arrays_from_npz(
        vqe_optimization_results,
        vqe_layer_list,
        "theta_final",
        dtype=NP_REAL_DTYPE,
    )
    success_rates_history = _load_layer_arrays_from_npz(
        vqe_optimization_results,
        vqe_layer_list,
        "success_rates",
        dtype=NP_REAL_DTYPE,
    )
    final_theta_periodic_only_rmsdist_by_layer = _load_layer_arrays_from_npz(
        vqe_optimization_results,
        vqe_layer_list,
        "theta_rmsdist",
        dtype=NP_REAL_DTYPE,
    )
    final_stats = {
        "layer": np.asarray(vqe_optimization_results["final_stats_layer"], dtype=NP_INT_DTYPE),
        "success_rate": np.asarray(vqe_optimization_results["final_stats_success_rate"], dtype=NP_REAL_DTYPE),
        "mean_energy": np.asarray(vqe_optimization_results["final_stats_mean_energy"], dtype=NP_REAL_DTYPE),
        "std_energy": np.asarray(vqe_optimization_results["final_stats_std_energy"], dtype=NP_REAL_DTYPE),
    }

    from common.analysis.energy.best_energy import write_best_energy_outputs

    best_energy_statistics = write_best_energy_outputs(
        energy_traces_by_layer, vqe_layer_list, smallest_eigval, energy_fig_dir,
        source_archive=vqe_optimization_result_path, family="dpqc_reset", h_param=h_param,
    )
    gap_normalized_energy_statistics = run_gap_normalized_energy_workflow(args)

    convergence_time_statistics = generate_convergence_time_outputs(
        energy_traces_by_layer,
        vqe_layer_list,
        ground_energy=smallest_eigval,
        tolerances=getattr(args, "convergence_tolerances", None),
        num_runs=num_runs,
        optimizer_steps=steps,
        stop_steps_by_layer=stopping_metadata["stop_steps_by_layer"],
        figure_dir=energy_fig_dir,
        statistics_outpath=os.path.join(
            energy_results_dir,
            "vqe_convergence_time_statistics.npz",
        ),
        metadata={
            "h_param": h_param,
            "architecture": output_family,
            "optimizer_name": vqe_optimizer_name,
            "source_archive": os.path.basename(vqe_optimization_result_path),
        },
    )


    # ==============================
    # Plotting & saving figures
    # ==============================
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(energy_fig_dir, exist_ok=True)
    os.makedirs(qfim_fig_dir, exist_ok=True)

    x_groups = np.arange(len(sample_iters), dtype=NP_REAL_DTYPE)
    num_vqe_layers = len(vqe_layer_list)
    offset_span = 0.75
    box_width = 0.85 * (offset_span / num_vqe_layers)

    plot_history_violin(
        energy_traces_by_layer,
        vqe_layer_list,
        sample_iters=sample_iters,
        x_groups=x_groups,
        offset_span=offset_span,
        violin_width=box_width,
        cmap=cmap,
        ylabel="Absolute energy error",
        title=f"Loss history over {num_runs} runs{vqe_optimizer_title_suffix}",
        outpath=os.path.join(energy_fig_dir, "loss_history.pdf"),
        xlabel=history_xlabel(stopping_metadata),
        transform=lambda x: np.abs(x - smallest_eigval) + eps,
    )

    plot_history_violin(
        grad_norm_traces_by_layer,
        vqe_layer_list,
        sample_iters=sample_iters,
        x_groups=x_groups,
        offset_span=offset_span,
        violin_width=box_width,
        cmap=cmap,
        ylabel="Gradient norm",
        title=(
            f"Gradient-norm history over {num_runs} runs"
            f"{vqe_optimizer_title_suffix}"
        ),
        outpath=os.path.join(energy_fig_dir, "grad_norm_history.pdf"),
        xlabel=history_xlabel(stopping_metadata),
        transform=lambda x: x + eps,
    )

    plot_energy_error_history_logstat(
        energy_traces_by_layer,
        vqe_layer_list,
        ground_energy=smallest_eigval,
        cmap=cmap,
        title=(
            rf"Error (log-mean $\pm$ log-std over {num_runs} runs)"
            f"{vqe_optimizer_title_suffix}"
        ),
        outpath=os.path.join(energy_fig_dir, "energy_error_history_logstat.pdf"),
        xlabel=history_xlabel(stopping_metadata),
    )

    final_energy_error_by_layer = [
        np.abs(
            np.asarray(
                energy_traces_by_layer[L][:, -1],
                dtype=NP_REAL_DTYPE,
            )
            - smallest_eigval
        )
        for L in vqe_layer_list
    ]

    plot_violin_by_layer(
        final_energy_error_by_layer,
        vqe_layer_list,
        cmap=cmap,
        ylabel="Final energy error",
        title=f"Final energy-error distributions{vqe_optimizer_title_suffix}",
        outpath=os.path.join(energy_fig_dir, "final_energy_error.pdf"),
        show_legend=False,
        log_scale=False,
    )

    plot_beeswarm_by_layer(
        final_energy_error_by_layer,
        vqe_layer_list,
        cmap=cmap,
        ylabel="Final energy error",
        title=f"Final energy-error distributions{vqe_optimizer_title_suffix}",
        outpath=os.path.join(energy_fig_dir, "final_energy_error_beeswarm.pdf"),
        point_size=18.0,
        alpha=0.65,
        max_width=0.32,
        log_scale=False,
    )

    plot_beeswarm_by_layer(
        [
            np.maximum(err, eps)
            for err in final_energy_error_by_layer
        ],
        vqe_layer_list,
        cmap=cmap,
        ylabel="Final energy error",
        title=f"Final energy-error distributions{vqe_optimizer_title_suffix}",
        outpath=os.path.join(energy_fig_dir, "final_energy_error_beeswarm_logscale.pdf"),
        point_size=18.0,
        alpha=0.65,
        max_width=0.32,
        log_scale=True,
        eps=eps,
    )

    plot_single_line_by_layer(
        np.array(final_stats["layer"], dtype=NP_REAL_DTYPE),
        np.array(final_stats["success_rate"], dtype=NP_REAL_DTYPE),
        ylabel="Success Rate",
        title=(
            f"Success Rate over {num_runs} runs (Tol={tolerance})"
            f"{vqe_optimizer_title_suffix}"
        ),
        outpath=os.path.join(energy_fig_dir, "success_rate.pdf"),
        label="Success Rate",
        ylim=(-0.02, 1.02),
    )

    render_success_probability_multiple_tolerances_figure(
        result_path=os.path.join(
            energy_results_dir,
            "vqe_success_probability_multiple_tolerances.npz",
        ),
        outpath=os.path.join(
            energy_fig_dir,
            "success_probability_multiple_tolerances.pdf",
        ),
    )

    # ============================================================
    # Load random-parameter QFIM results and generate QFIM figures
    # ============================================================
    # QFIM eigenvalue, rank, trace, and eigenvalue-count plots for both retained
    # subsystems.
    # ============================================================
    QFIM_EIG_PLOT_EPS = cfg.QFIM_EIG_PLOT_EPS
    NUM_QFIM_SAMPLES = cfg.NUM_QFIM_SAMPLES
    QFIM_RANK_EIGENVALUE_THRESHOLD = NP_REAL_DTYPE(
        cfg.QFIM_EFFECTIVE_RANK_THRESHOLD
    )
    QFIM_TRACE_EIGENVALUE_THRESHOLD = QFIM_RANK_EIGENVALUE_THRESHOLD

    QFIM_PATH_EIGCOUNT_THRESHOLDS = tuple(
        float(t) for t in cfg.QFIM_PATH_EIGCOUNT_THRESHOLDS
    )


    def qfim_rank_at_or_above_threshold(eigenvalues: np.ndarray) -> np.ndarray:
        """Count finite-spectrum eigenvalues at/above the QFIM rank cutoff."""
        eigs = np.asarray(eigenvalues, dtype=NP_REAL_DTYPE)
        if eigs.ndim == 0:
            raise ValueError("QFIM eigenvalues must have an eigenvalue axis.")

        rank = np.sum(
            eigs >= QFIM_RANK_EIGENVALUE_THRESHOLD,
            axis=-1,
        ).astype(NP_REAL_DTYPE)
        finite_spectrum = np.all(np.isfinite(eigs), axis=-1)
        return np.where(finite_spectrum, rank, NP_REAL_DTYPE(np.nan))


    def qfim_trace_at_or_above_rank_threshold(eigenvalues: np.ndarray) -> np.ndarray:
        """Sum eigenvalues at/above the cutoff; preserve invalid spectra as NaN."""
        eigs = np.asarray(eigenvalues, dtype=NP_REAL_DTYPE)
        if eigs.ndim == 0:
            raise ValueError("QFIM eigenvalues must have an eigenvalue axis.")

        trace = np.sum(
            np.where(
                eigs >= QFIM_TRACE_EIGENVALUE_THRESHOLD,
                eigs,
                NP_REAL_DTYPE(0.0),
            ),
            axis=-1,
            dtype=NP_REAL_DTYPE,
        )
        finite_spectrum = np.all(np.isfinite(eigs), axis=-1)
        return np.where(finite_spectrum, trace, NP_REAL_DTYPE(np.nan))


    def qfim_spectral_shannon_entropy(eigenvalues: np.ndarray) -> np.ndarray:
        """Return ``-sum(p log(p))`` in nats for each saved QFIM spectrum.

        Only eigenvalues at or above ``QFIM_TRACE_EIGENVALUE_THRESHOLD`` belong
        to the active spectrum, matching the existing thresholded Trace and rank
        diagnostics.  A finite spectrum with zero active trace has entropy zero;
        a spectrum containing any non-finite value produces NaN.
        """
        eigs = np.asarray(eigenvalues, dtype=NP_REAL_DTYPE)
        if eigs.ndim == 0:
            raise ValueError("QFIM eigenvalues must have an eigenvalue axis.")

        finite_spectrum = np.all(np.isfinite(eigs), axis=-1)
        active_eigs = np.where(
            np.isfinite(eigs) & (eigs >= QFIM_TRACE_EIGENVALUE_THRESHOLD),
            eigs,
            NP_REAL_DTYPE(0.0),
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            active_trace = np.sum(active_eigs, axis=-1, dtype=NP_REAL_DTYPE)
            positive_trace = np.isfinite(active_trace) & (active_trace > 0.0)
            probabilities = np.divide(
                active_eigs,
                active_trace[..., None],
                out=np.zeros_like(active_eigs, dtype=NP_REAL_DTYPE),
                where=positive_trace[..., None],
            )
            log_probabilities = np.zeros_like(probabilities, dtype=NP_REAL_DTYPE)
            np.log(
                probabilities,
                out=log_probabilities,
                where=probabilities > 0.0,
            )
            entropy = -np.sum(
                probabilities * log_probabilities,
                axis=-1,
                dtype=NP_REAL_DTYPE,
            )
        finite_spectrum = finite_spectrum & np.isfinite(active_trace)
        entropy = np.maximum(entropy, NP_REAL_DTYPE(0.0))
        entropy = np.where(positive_trace, entropy, NP_REAL_DTYPE(0.0))
        return np.where(finite_spectrum, entropy, NP_REAL_DTYPE(np.nan))


    def eigenvalue_index_ticks(n_params: int, *, max_ticks: int = 11) -> np.ndarray:
        n_params = int(n_params)

        if n_params <= 0:
            return np.asarray([], dtype=NP_INT_DTYPE)

        max_ticks = max(2, int(max_ticks))

        if n_params <= max_ticks:
            return np.arange(1, n_params + 1, dtype=NP_INT_DTYPE)

        ticks = np.rint(
            np.linspace(1, n_params, num=max_ticks)
        ).astype(NP_INT_DTYPE)

        ticks = np.unique(ticks)
        ticks[0] = 1
        ticks[-1] = n_params

        if ticks.size >= 3:
            gaps = np.diff(ticks).astype(NP_REAL_DTYPE)
            typical_gap = float(np.median(gaps))

            if typical_gap > 0.0 and float(gaps[-1]) < 0.60 * typical_gap:
                ticks = np.delete(ticks, -2)

        return ticks


    def save_qfim_eigs_by_index(
        eigs_sorted_desc: np.ndarray,
        *,
        title: str,
        outpath: str,
        eps: float = QFIM_EIG_PLOT_EPS,
        point_size: float = 14.0,
        alpha: float = 0.55,
    ) -> None:
        eigs_raw = np.asarray(eigs_sorted_desc, dtype=NP_REAL_DTYPE)

        if eigs_raw.ndim == 1:
            eigs_raw = eigs_raw[None, :]

        from common.plot import (
            mask_qfim_eigenvalues_for_display, set_qfim_eigenvalue_display_limits,
        )
        eigs_plot = mask_qfim_eigenvalues_for_display(eigs_raw)

        n_params = int(eigs_plot.shape[1])

        fig, ax = new_fig_ax(outside_legend=False)

        positions = np.arange(1, n_params + 1, dtype=NP_REAL_DTYPE)

        for i, x0 in enumerate(positions):
            y_plot = eigs_plot[:, i]
            ax.scatter(
                np.full_like(y_plot, x0, dtype=NP_REAL_DTYPE),
                y_plot,
                s=point_size,
                color="C0",
                alpha=alpha,
                edgecolors="black",
                linewidths=0.20,
                rasterized=True,
            )

        ticks = eigenvalue_index_ticks(n_params, max_ticks=11)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlim(0.5, n_params + 0.5)
        ax.set_yscale("log")

        set_qfim_eigenvalue_display_limits(ax, eigs_plot)

        ax.set_xlabel("Eigenvalue index")
        ax.set_ylabel("QFIM eigenvalue")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)

        save_fig(fig, ax, outpath, outside_legend=False)


    def save_qfim_eigs_by_index_colored_by_layer(
        eigs_sorted_desc_by_layer: dict,
        layer_list,
        *,
        title: str,
        outpath: str,
        eps: float = QFIM_EIG_PLOT_EPS,
        cmap=None,
        alpha: float = 0.50,
        point_size: float = 10.0,
    ) -> None:
        from common.plot import (
            mask_qfim_eigenvalues_for_display, set_qfim_eigenvalue_display_limits,
        )
        cmap = matplotlib.colormaps.get_cmap("viridis") if cmap is None else cmap

        layers = [
            int(L)
            for L in layer_list
            if eigs_sorted_desc_by_layer.get(L) is not None
        ]

        if not layers:
            return

        max_n_params = max(
            int(
                np.asarray(
                    eigs_sorted_desc_by_layer[L],
                    dtype=NP_REAL_DTYPE,
                ).shape[1]
            )
            for L in layers
        )

        fig, ax = new_fig_ax(outside_legend=True)

        handles = []

        for idx, L in enumerate(layers):
            color = cmap(idx / len(layers))

            handles.append(
                Patch(
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.25,
                    label=f"L{L}",
                )
            )

            eigs = np.asarray(
                eigs_sorted_desc_by_layer[L],
                dtype=NP_REAL_DTYPE,
            )

            for i in range(max_n_params):
                if i < eigs.shape[1]:
                    v = mask_qfim_eigenvalues_for_display(eigs[:, i])
                    x = np.full_like(v, i + 1, dtype=NP_REAL_DTYPE)
                    ax.scatter(
                        x,
                        v,
                        s=point_size,
                        color=color,
                        alpha=alpha,
                        edgecolors="black",
                        linewidths=0.15,
                        rasterized=True,
                    )

        ticks = eigenvalue_index_ticks(max_n_params, max_ticks=11)

        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlim(0.5, max_n_params + 0.5)
        ax.set_yscale("log")
        set_qfim_eigenvalue_display_limits(
            ax, np.concatenate([np.asarray(eigs_sorted_desc_by_layer[L]).ravel() for L in layers]),
        )
        ax.set_xlabel("Eigenvalue index")
        ax.set_ylabel("QFIM eigenvalue")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.00),
            borderaxespad=0.0,
            frameon=True,
            framealpha=0.85,
        )

        save_fig(fig, ax, outpath, outside_legend=True)


    qfim_logdet_outputs = run_qfim_logdet_workflow(args)

    qfim_random_points_result_path = os.path.join(
        qfim_results_dir,
        f"qfim_random_points_{keep_key}.npz",
    )

    qfim_random_points_results = load_npz_result(qfim_random_points_result_path)
    from common.tools.plot_random_point_purity import analyze_archive as plot_random_point_purity
    plot_random_point_purity(qfim_random_points_result_path, output_family, h_param, keep_key, reuse_saved=True)
    qfim_num_random_samples = int(
        np.asarray(
            qfim_random_points_results.get(
                "num_qfim_samples",
                NUM_QFIM_SAMPLES,
            ),
            dtype=NP_INT_DTYPE,
        ).reshape(-1)[0]
    )
    qfim_layer_list = [
        int(L)
        for L in np.asarray(qfim_random_points_results["layers"], dtype=NP_INT_DTYPE)
    ]
    qfim_eigs_reduced_0123_by_layer = _load_layer_arrays_from_npz(
        qfim_random_points_results,
        qfim_layer_list,
        "eigs_desc",
        dtype=NP_REAL_DTYPE,
    )
    qfim_rank_reduced_0123_by_layer = {
        int(L): qfim_rank_at_or_above_threshold(eigs)
        for L, eigs in qfim_eigs_reduced_0123_by_layer.items()
    }
    qfim_thresholded_trace_reduced_0123_by_layer = {
        int(L): qfim_trace_at_or_above_rank_threshold(eigs)
        for L, eigs in qfim_eigs_reduced_0123_by_layer.items()
    }
    qfim_shannon_entropy_reduced_0123_by_layer = {
        int(L): qfim_spectral_shannon_entropy(eigs)
        for L, eigs in qfim_eigs_reduced_0123_by_layer.items()
    }
    qfim_abs_entry_sum_reduced_0123_by_layer = _load_layer_arrays_from_npz(
        qfim_random_points_results,
        qfim_layer_list,
        "abs_entry_sum",
        dtype=NP_REAL_DTYPE,
    )

    for L in qfim_layer_list:
        save_qfim_eigs_by_index(
            qfim_eigs_reduced_0123_by_layer[L],
            title=rf"QFIM eigenvalues at {qfim_num_random_samples} random points (L={L})",
            outpath=os.path.join(qfim_eigs_dir_red4, f"L{L}_reduced_0123.pdf"),
        )


    if INCLUDE_QFIM_EIGS_BY_INDEX_LAYERS:
        save_qfim_eigs_by_index_colored_by_layer(
            qfim_eigs_reduced_0123_by_layer,
            qfim_layer_list,
            title=rf"QFIM eigenvalues at {qfim_num_random_samples} random points",
            outpath=os.path.join(
                qfim_eigs_dir,
                "qfim_eigs_by_index_layers_reduced_keep_0123.pdf",
            ),
            cmap=cmap,
        )


    def _qfim_threshold_tex_for_label(threshold: float) -> str:
        threshold = float(threshold)

        if threshold <= 0.0:
            return f"{threshold:g}"

        exp = int(np.floor(np.log10(threshold)))
        mant = threshold / (10.0 ** exp)

        if np.isclose(mant, 1.0):
            return rf"10^{{{exp}}}"

        return rf"{mant:g}\times 10^{{{exp}}}"


    QFIM_TRACE_THRESHOLD_TEX = _qfim_threshold_tex_for_label(
        QFIM_RANK_EIGENVALUE_THRESHOLD
    )
    QFIM_RANK_THRESHOLD_TAG = (
        f"ge_{_thr_tag(QFIM_RANK_EIGENVALUE_THRESHOLD)}"
    )
    QFIM_RANK_YLABEL = (
        rf"QFIM rank ($\lambda_i \geq {QFIM_TRACE_THRESHOLD_TEX}$)"
    )
    QFIM_TRACE_YLABEL = (
        rf"QFIM trace ($\lambda_i \geq {QFIM_TRACE_THRESHOLD_TEX}$)"
    )
    QFIM_TRACE_MEAN_YLABEL = (
        rf"Mean QFIM trace ($\lambda_i \geq {QFIM_TRACE_THRESHOLD_TEX}$)"
    )
    QFIM_TRACE_SUM_LABEL = (
        rf"$\sum_{{\lambda_k \geq {QFIM_TRACE_THRESHOLD_TEX}}}\lambda_k(F)$"
    )
    QFIM_SHANNON_ENTROPY_YLABEL = (
        rf"QFIM spectral Shannon entropy (nats, "
        rf"$\lambda_i \geq {QFIM_TRACE_THRESHOLD_TEX}$)"
    )
    QFIM_SHANNON_ENTROPY_LABEL = (
        rf"$H_{{\mathrm{{Sh}}}}(F)=-\sum_i p_i\ln p_i$"
    )
    QFIM_SHANNON_ENTROPY_THRESHOLD_TAG = (
        QFIM_RANK_THRESHOLD_TAG
    )


    def qfim_random_eigcount_by_threshold_by_layer(
        eigs_by_layer: dict,
        layers,
        thresholds,
    ) -> dict:
        eigcount_by_threshold = {}

        for threshold in thresholds:
            threshold = float(threshold)
            count_by_layer = {}

            for L in layers:
                L_int = int(L)
                if eigs_by_layer.get(L_int) is None:
                    continue

                eigs_L = np.asarray(eigs_by_layer[L_int], dtype=NP_REAL_DTYPE)

                if eigs_L.ndim != 2:
                    raise ValueError(
                        "Each random-point QFIM eigenvalue array must be 2D: "
                        "(num_samples, num_params)."
                    )

                count_by_layer[L_int] = np.sum(
                    eigs_L >= threshold,
                    axis=1,
                ).astype(NP_REAL_DTYPE)

            eigcount_by_threshold[threshold] = count_by_layer

        return eigcount_by_threshold


    def plot_qfim_random_eigcount_threshold_overlay(
        eigs_by_layer: dict,
        layers,
        thresholds,
        *,
        title: str,
        outpath: str,
        cmap=None,
    ):
        thresholds = tuple(float(thr) for thr in thresholds)

        if not thresholds:
            return

        eigcount_by_threshold = qfim_random_eigcount_by_threshold_by_layer(
            eigs_by_layer,
            layers,
            thresholds,
        )

        valid_layers = [
            int(L)
            for L in layers
            if any(
                eigcount_by_threshold[threshold].get(int(L)) is not None
                for threshold in thresholds
            )
        ]

        if not valid_layers:
            return

        x = np.asarray(valid_layers, dtype=NP_REAL_DTYPE)
        cmap = matplotlib.colormaps.get_cmap("viridis") if cmap is None else cmap

        fig, ax = new_fig_ax(outside_legend=True, legend_space_frac=0.24)
        n_thresholds = len(thresholds)

        for threshold_idx, threshold in enumerate(thresholds):
            means = []
            sems = []
            layers_for_threshold = []

            for L in valid_layers:
                counts = eigcount_by_threshold[threshold].get(L)

                if counts is None:
                    continue

                counts = np.asarray(counts, dtype=NP_REAL_DTYPE).reshape(-1)
                counts = counts[np.isfinite(counts)]

                if counts.size == 0:
                    continue

                layers_for_threshold.append(L)
                means.append(NP_REAL_DTYPE(np.mean(counts)))
                sems.append(
                    NP_REAL_DTYPE(0.0)
                    if counts.size <= 1
                    else NP_REAL_DTYPE(np.std(counts, ddof=1) / np.sqrt(counts.size))
                )

            if not layers_for_threshold:
                continue

            x_thr = np.asarray(layers_for_threshold, dtype=NP_REAL_DTYPE)
            color = cmap(threshold_idx / max(n_thresholds - 1, 1))
            label = rf"$\lambda_i \geq {_qfim_threshold_tex_for_label(threshold)}$"

            ax.errorbar(
                x_thr,
                np.asarray(means, dtype=NP_REAL_DTYPE),
                yerr=np.asarray(sems, dtype=NP_REAL_DTYPE),
                marker="o",
                linestyle="-",
                linewidth=1.2,
                markersize=4.8,
                capsize=3.0,
                elinewidth=0.8,
                color=color,
                label=label,
            )

        ax.set_xlabel("Number of Layers")
        ax.set_ylabel("Mean QFIM eigenvalue count")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(L) for L in valid_layers])
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.00),
            borderaxespad=0.0,
            frameon=True,
            framealpha=0.9,
        )

        save_fig(
            fig,
            ax,
            outpath,
            outside_legend=True,
            legend_space_frac=0.24,
        )


    plot_qfim_random_eigcount_threshold_overlay(
        qfim_eigs_reduced_0123_by_layer,
        qfim_layer_list,
        QFIM_PATH_EIGCOUNT_THRESHOLDS,
        title=rf"QFIM eigenvalue count at random points by threshold ({keep_label})",
        outpath=os.path.join(
            qfim_eigcount_random_dir,
            f"qfim_eigcount_threshold_overlay_random_points_{keep_key}.pdf",
        ),
        cmap=cmap,
    )


    # ============================================================
    # QFIM trace mean ± SEM, minimum, and maximum by layer
    #   The plotted value is the sum of QFIM eigenvalues at or above the rank
    #   threshold at each random parameter point.
    #   reduced keep=(0,1,2,3) only
    # ============================================================
    def _qfim_metric_max_mean_sem_xy(metric_by_layer: dict, layers):
        valid_items = []

        for L in layers:
            values_L = metric_by_layer.get(L)

            if values_L is None:
                continue

            values_arr = np.asarray(values_L, dtype=NP_REAL_DTYPE).reshape(-1)
            values_arr = values_arr[np.isfinite(values_arr)]

            if values_arr.size == 0:
                continue

            valid_items.append((int(L), values_arr))

        if not valid_items:
            return (
                np.asarray([], dtype=NP_REAL_DTYPE),
                np.asarray([], dtype=NP_REAL_DTYPE),
                np.asarray([], dtype=NP_REAL_DTYPE),
                np.asarray([], dtype=NP_REAL_DTYPE),
                np.asarray([], dtype=NP_REAL_DTYPE),
                [],
            )

        valid_layers = [L for L, _ in valid_items]
        x = np.asarray(valid_layers, dtype=NP_REAL_DTYPE)

        max_values = np.asarray(
            [np.max(values_arr) for _, values_arr in valid_items],
            dtype=NP_REAL_DTYPE,
        )

        min_values = np.asarray(
            [np.min(values_arr) for _, values_arr in valid_items],
            dtype=NP_REAL_DTYPE,
        )

        mean_values = np.asarray(
            [np.mean(values_arr) for _, values_arr in valid_items],
            dtype=NP_REAL_DTYPE,
        )

        sem_values = np.asarray(
            [
                NP_REAL_DTYPE(0.0)
                if values_arr.size <= 1
                else NP_REAL_DTYPE(np.std(values_arr, ddof=1) / np.sqrt(values_arr.size))
                for _, values_arr in valid_items
            ],
            dtype=NP_REAL_DTYPE,
        )

        return x, max_values, mean_values, sem_values, min_values, valid_layers


    def plot_qfim_trace_max_mean_sem_by_layer(
        trace_by_layer: dict,
        layers,
        *,
        title: str,
        outpath: str,
        color_max="C3",
        color_mean="C0",
        color_min="C2",
        marker_max: str = "^",
        marker_mean: str = "o",
        marker_min: str = "v",
        lw: float = 1.4,
        log_scale: bool = False,
        ylabel: str = QFIM_TRACE_YLABEL,
        integer_y_ticks: bool = False,
    ):
        (
            x,
            max_values,
            mean_values,
            sem_values,
            min_values,
            valid_layers,
        ) = _qfim_metric_max_mean_sem_xy(trace_by_layer, layers)

        if x.size == 0:
            return

        fig, ax = new_fig_ax(outside_legend=False)

        ax.errorbar(
            x,
            mean_values,
            yerr=sem_values,
            marker=marker_mean,
            linestyle="-",
            linewidth=lw,
            markersize=5.5,
            capsize=3.0,
            elinewidth=0.9,
            color=color_mean,
            label=r"Mean $\pm$ SEM",
            zorder=3,
        )

        ax.plot(
            x,
            min_values,
            marker=marker_min,
            linestyle="--",
            linewidth=1.2,
            markersize=5.0,
            color=color_min,
            label="Minimum",
        )

        ax.plot(
            x,
            max_values,
            marker=marker_max,
            linestyle="--",
            linewidth=1.2,
            markersize=5.0,
            color=color_max,
            label="Maximum",
        )

        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(L) for L in valid_layers])

        if log_scale:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0.0)
        if integer_y_ticks:
            ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="best", frameon=True, framealpha=0.9)

        save_fig(fig, ax, outpath, outside_legend=False)


    def plot_qfim_rank_max_mean_sem_by_layer(
        rank_by_layer: dict,
        layers,
        *,
        title: str,
        outpath: str,
    ):
        """Plot random-point threshold-rank mean/SEM and extrema by layer."""
        plot_qfim_trace_max_mean_sem_by_layer(
            rank_by_layer,
            layers,
            title=title,
            outpath=outpath,
            color_max="C3",
            color_mean="C0",
            color_min="C2",
            marker_max="^",
            marker_mean="o",
            marker_min="v",
            lw=1.4,
            log_scale=False,
            ylabel=QFIM_RANK_YLABEL,
            integer_y_ticks=True,
        )


    plot_qfim_rank_max_mean_sem_by_layer(
        qfim_rank_reduced_0123_by_layer,
        qfim_layer_list,
        title=(
            rf"QFIM rank over {qfim_num_random_samples} random parameter points "
            rf"({keep_label})"
        ),
        outpath=os.path.join(
            qfim_rank_random_dir,
            (
                "qfim_rank_mean_sem_min_max_random_points_"
                f"{QFIM_RANK_THRESHOLD_TAG}_{keep_key}.pdf"
            ),
        ),
    )


    if INCLUDE_QFIM_TRACE_FIGURES:
        plot_qfim_trace_max_mean_sem_by_layer(
            qfim_thresholded_trace_reduced_0123_by_layer,
            qfim_layer_list,
            title=(
                rf"QFIM trace over {qfim_num_random_samples} random points"
            ),
            outpath=os.path.join(
                qfim_trace_dir,
                "qfim_trace_max_mean_sem_random_points_reduced_0123.pdf",
            ),
            color_max="C3",
            color_mean="C0",
            color_min="C2",
            marker_max="^",
            marker_mean="o",
            marker_min="v",
            lw=1.4,
            log_scale=False,
        )


    plot_qfim_trace_max_mean_sem_by_layer(
        qfim_shannon_entropy_reduced_0123_by_layer,
        qfim_layer_list,
        title=(
            rf"QFIM spectral Shannon entropy over {qfim_num_random_samples} random "
            rf"points ({keep_label})"
        ),
        outpath=os.path.join(
            qfim_shannon_entropy_dir,
            (
                "qfim_shannon_entropy_max_mean_sem_random_points_"
                f"{QFIM_SHANNON_ENTROPY_THRESHOLD_TAG}_{keep_key}.pdf"
            ),
        ),
        color_max="C3",
        color_mean="C0",
        color_min="C2",
        marker_max="^",
        marker_mean="o",
        marker_min="v",
        lw=1.4,
        log_scale=False,
        ylabel=QFIM_SHANNON_ENTROPY_YLABEL,
    )


    # ============================================================

    # ============================================================
    # Shared statistics for optimization-path traces
    # ============================================================
    def _finite_mean_sem_over_runs_by_time(values_2d: np.ndarray):
        values = np.asarray(values_2d, dtype=NP_REAL_DTYPE)

        if values.ndim == 1:
            values = values[None, :]

        valid = np.isfinite(values)
        counts = np.sum(valid, axis=0).astype(NP_REAL_DTYPE)
        sums = np.nansum(np.where(valid, values, 0.0), axis=0)

        means = np.divide(
            sums,
            counts,
            out=np.full(values.shape[1], np.nan, dtype=NP_REAL_DTYPE),
            where=counts > 0,
        )

        centered = np.where(valid, values - means[None, :], np.nan)
        sq = np.nansum(centered**2, axis=0)

        stds = np.sqrt(
            np.divide(
                sq,
                counts - 1.0,
                out=np.zeros_like(sq, dtype=NP_REAL_DTYPE),
                where=counts > 1,
            )
        )

        sems = np.divide(
            stds,
            np.sqrt(counts),
            out=np.zeros_like(stds, dtype=NP_REAL_DTYPE),
            where=counts > 1,
        )

        return means, sems, counts


    # ============================================================

    # ============================================================
    # Load optimization-path QFIM results and generate path figures
    # ============================================================
    def plot_qfim_trace_history_mean_by_layer(
        trace_history_by_layer: dict,
        layers,
        sample_iters,
        *,
        title: str,
        outpath: str,
        ylabel: str = QFIM_TRACE_MEAN_YLABEL,
        metric_name: str = "QFIM trace",
        cmap=None,
        log_scale: bool = False,
    ):
        valid_layers = [
            int(L)
            for L in layers
            if trace_history_by_layer.get(int(L)) is not None
        ]

        if not valid_layers:
            return

        x = np.asarray(sample_iters, dtype=NP_REAL_DTYPE)
        cmap = matplotlib.colormaps.get_cmap("viridis") if cmap is None else cmap

        fig, ax = new_fig_ax(outside_legend=True, legend_space_frac=0.22)
        n_layers = len(valid_layers)
        plotted = False

        for layer_idx, L in enumerate(valid_layers):
            traces = np.asarray(trace_history_by_layer[L], dtype=NP_REAL_DTYPE)

            if traces.ndim != 2:
                raise ValueError(
                    f"Each {metric_name} history array must be 2D: "
                    "(num_runs, num_sample_iters)."
                )

            if traces.shape[1] != x.size and traces.shape[0] == x.size:
                traces = traces.T

            if traces.shape[1] != x.size:
                raise ValueError(
                    f"Shape mismatch for L={L}: "
                    f"traces.shape={traces.shape}, len(sample_iters)={x.size}."
                )

            means, sems, counts = _finite_mean_sem_over_runs_by_time(traces)
            finite_mask = np.isfinite(means) & (counts > 0)

            if not np.any(finite_mask):
                continue

            color = cmap(layer_idx / max(n_layers - 1, 1))

            plotted = True
            ax.errorbar(
                x[finite_mask],
                means[finite_mask],
                yerr=sems[finite_mask],
                marker="o",
                linestyle="-",
                linewidth=1.2,
                markersize=4.5,
                capsize=3.0,
                elinewidth=0.8,
                color=color,
                label=f"L={L}",
            )

        if not plotted:
            plt.close(fig)
            return

        ax.set_xlabel("Iterations")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(t)) for t in x], rotation=45, ha="right")

        if log_scale:
            ax.set_yscale("log")
            ax.grid(True, which="both", axis="y", alpha=0.3)
        else:
            ax.grid(True, axis="y", alpha=0.3)

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.00),
            borderaxespad=0.0,
            frameon=True,
            framealpha=0.9,
        )

        save_fig(
            fig,
            ax,
            outpath,
            outside_legend=True,
            legend_space_frac=0.22,
        )


    qfim_eigs_history_optimization_path_by_layer = {}
    qfim_trace_history_optimization_path_by_layer = {}
    qfim_shannon_entropy_history_optimization_path_by_layer = {}
    qfim_trace_history_layer_list = []

    if INCLUDE_OPTIMIZATION_PATH_QFIM:
        qfim_eigs_history_result_path = os.path.join(
            qfim_results_dir,
            f"qfim_eigs_history_optimization_path_{keep_key}.npz",
        )
        qfim_eigs_history_results = load_npz_result(qfim_eigs_history_result_path)
        qfim_eigs_history_optimization_path_by_layer = _load_layer_arrays_from_npz(
            qfim_eigs_history_results,
            vqe_layer_list,
            suffix=None,
            dtype=NP_REAL_DTYPE,
        )

        qfim_trace_history_layer_list = list(vqe_layer_list)
        qfim_trace_history_optimization_path_by_layer = {
            int(L): qfim_trace_at_or_above_rank_threshold(eigs)
            for L, eigs in qfim_eigs_history_optimization_path_by_layer.items()
        }
        qfim_shannon_entropy_history_optimization_path_by_layer = {
            int(L): qfim_spectral_shannon_entropy(eigs)
            for L, eigs in qfim_eigs_history_optimization_path_by_layer.items()
        }

        if INCLUDE_QFIM_TRACE_FIGURES:
            plot_qfim_trace_history_mean_by_layer(
                qfim_trace_history_optimization_path_by_layer,
                qfim_trace_history_layer_list,
                sample_iters,
                title=rf"Mean QFIM trace along optimization path ({keep_label})",
                outpath=os.path.join(
                    qfim_trace_dir,
                    f"qfim_trace_mean_history_optimization_path_{keep_key}.pdf",
                ),
                cmap=cmap,
                log_scale=False,
            )

        plot_qfim_trace_history_mean_by_layer(
            qfim_shannon_entropy_history_optimization_path_by_layer,
            qfim_trace_history_layer_list,
            sample_iters,
            title=(
                "Mean QFIM spectral Shannon entropy along optimization path "
                f"({keep_label})"
            ),
            outpath=os.path.join(
                qfim_shannon_entropy_dir,
                (
                    "qfim_shannon_entropy_mean_sem_optimization_path_by_iteration_"
                    f"{QFIM_SHANNON_ENTROPY_THRESHOLD_TAG}_{keep_key}.pdf"
                ),
            ),
            ylabel=QFIM_SHANNON_ENTROPY_YLABEL,
            metric_name="QFIM spectral Shannon entropy",
            cmap=cmap,
            log_scale=False,
        )


    def _sample_mean_sem(samples: np.ndarray) -> Tuple[NP_REAL_DTYPE, NP_REAL_DTYPE]:
        samples = np.asarray(samples, dtype=NP_REAL_DTYPE).reshape(-1)
        samples = samples[np.isfinite(samples)]
        n = int(samples.size)

        if n == 0:
            return NP_REAL_DTYPE(np.nan), NP_REAL_DTYPE(np.nan)

        mean = NP_REAL_DTYPE(np.mean(samples))

        if n <= 1:
            sem = NP_REAL_DTYPE(0.0)
        else:
            sem = NP_REAL_DTYPE(np.std(samples, ddof=1) / np.sqrt(n))

        return mean, sem


    def _mean_sem_arrays_from_by_layer(stats_by_layer: dict, layers):
        valid_layers = [
            int(L)
            for L in layers
            if stats_by_layer.get(L) is not None
        ]

        x = np.asarray(valid_layers, dtype=NP_REAL_DTYPE)

        means = np.asarray(
            [stats_by_layer[L]["mean"] for L in valid_layers],
            dtype=NP_REAL_DTYPE,
        )

        sems = np.asarray(
            [stats_by_layer[L]["sem"] for L in valid_layers],
            dtype=NP_REAL_DTYPE,
        )

        return x, means, sems



    def _threshold_tex(threshold: float) -> str:
        threshold = float(threshold)

        if threshold <= 0.0:
            return f"{threshold:g}"

        exp = int(np.floor(np.log10(threshold)))
        mant = threshold / (10.0 ** exp)

        if np.isclose(mant, 1.0):
            return rf"10^{{{exp}}}"

        return rf"{mant:g}\times 10^{{{exp}}}"


    def qfim_eigcount_history_by_layer(
        eigs_history_by_layer: dict,
        layers,
        sample_iters_for_labels,
        *,
        threshold: float,
    ) -> dict:
        sample_iters_arr = np.asarray(sample_iters_for_labels, dtype=NP_INT_DTYPE)
        threshold = float(threshold)
        count_history_by_layer = {}

        for L in layers:
            L_int = int(L)
            if eigs_history_by_layer.get(L_int) is None:
                continue

            eigs_L = np.asarray(eigs_history_by_layer[L_int], dtype=NP_REAL_DTYPE)

            if eigs_L.ndim != 3:
                raise ValueError(
                    "Each QFIM eigenvalue history array must be 3D: "
                    "(num_runs, num_sample_iters, num_params)."
                )

            if eigs_L.shape[1] != sample_iters_arr.size and eigs_L.shape[0] == sample_iters_arr.size:
                eigs_L = np.transpose(eigs_L, (1, 0, 2))

            if eigs_L.shape[1] != sample_iters_arr.size:
                raise ValueError(
                    f"Shape mismatch for L={L_int}: "
                    f"eigs_L.shape={eigs_L.shape}, len(sample_iters)={sample_iters_arr.size}."
                )

            count_history_by_layer[L_int] = np.sum(
                eigs_L >= threshold,
                axis=2,
            ).astype(NP_REAL_DTYPE)

        return count_history_by_layer


    def plot_qfim_eigcount_history_mean_by_layer(
        eigcount_history_by_layer: dict,
        layers,
        sample_iters_for_labels,
        *,
        threshold: float,
        title: str,
        outpath: str,
        cmap=None,
    ):
        valid_layers = [
            int(L)
            for L in layers
            if eigcount_history_by_layer.get(int(L)) is not None
        ]

        if not valid_layers:
            return

        cmap = matplotlib.colormaps.get_cmap("viridis") if cmap is None else cmap
        threshold_label = _threshold_tex(threshold)
        x = np.asarray(sample_iters_for_labels, dtype=NP_REAL_DTYPE)
        fig, ax = new_fig_ax(outside_legend=True, legend_space_frac=0.22)
        n_layers = len(valid_layers)

        for layer_idx, L in enumerate(valid_layers):
            counts_L = np.asarray(
                eigcount_history_by_layer[L],
                dtype=NP_REAL_DTYPE,
            )

            if counts_L.ndim != 2:
                raise ValueError(
                    "Each QFIM eig-count history array must be 2D: "
                    "(num_runs, num_sample_iters)."
                )

            if counts_L.shape[1] != x.size:
                raise ValueError(
                    f"Shape mismatch for L={L}: "
                    f"counts_L.shape={counts_L.shape}, len(sample_iters)={x.size}."
                )

            valid = np.isfinite(counts_L)
            n_valid = np.sum(valid, axis=0)
            sums = np.sum(np.where(valid, counts_L, 0.0), axis=0)
            means = np.divide(
                sums,
                n_valid,
                out=np.full(x.shape, np.nan, dtype=NP_REAL_DTYPE),
                where=n_valid > 0,
            )

            centered = np.where(valid, counts_L - means[None, :], np.nan)
            sq = np.nansum(centered**2, axis=0)
            stds = np.sqrt(
                np.divide(
                    sq,
                    n_valid - 1.0,
                    out=np.zeros_like(sq, dtype=NP_REAL_DTYPE),
                    where=n_valid > 1,
                )
            )
            sems = np.divide(
                stds,
                np.sqrt(n_valid),
                out=np.zeros_like(stds, dtype=NP_REAL_DTYPE),
                where=n_valid > 1,
            )

            finite_mask = np.isfinite(means) & (n_valid > 0)
            if not np.any(finite_mask):
                continue

            color = cmap(layer_idx / max(n_layers - 1, 1))
            ax.plot(
                x[finite_mask],
                means[finite_mask],
                marker="o",
                linestyle="-",
                linewidth=1.2,
                markersize=4.5,
                color=color,
                label=f"L={L}",
            )
            ax.fill_between(
                x[finite_mask],
                means[finite_mask] - sems[finite_mask],
                means[finite_mask] + sems[finite_mask],
                color=color,
                alpha=0.16,
                linewidth=0.0,
            )

        ax.set_xlabel("Iterations")
        ax.set_ylabel(rf"Mean QFIM eigenvalue count ($\lambda_i \geq {threshold_label}$)")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(t)) for t in x], rotation=45, ha="right")
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.00),
            borderaxespad=0.0,
            frameon=True,
            framealpha=0.9,
        )

        save_fig(
            fig,
            ax,
            outpath,
            outside_legend=True,
            legend_space_frac=0.22,
        )


    def plot_qfim_eigcount_history_min_by_layer(
        eigcount_history_by_layer: dict,
        layers,
        sample_iters_for_labels,
        *,
        threshold: float,
        title: str,
        outpath: str,
        cmap=None,
    ):
        valid_layers = [
            int(L)
            for L in layers
            if eigcount_history_by_layer.get(int(L)) is not None
        ]

        if not valid_layers:
            return

        cmap = matplotlib.colormaps.get_cmap("viridis") if cmap is None else cmap
        threshold_label = _threshold_tex(threshold)
        x = np.asarray(sample_iters_for_labels, dtype=NP_REAL_DTYPE)
        fig, ax = new_fig_ax(outside_legend=True, legend_space_frac=0.22)
        n_layers = len(valid_layers)

        for layer_idx, L in enumerate(valid_layers):
            counts_L = np.asarray(
                eigcount_history_by_layer[L],
                dtype=NP_REAL_DTYPE,
            )

            if counts_L.ndim != 2:
                raise ValueError(
                    "Each QFIM eig-count history array must be 2D: "
                    "(num_runs, num_sample_iters)."
                )

            if counts_L.shape[1] != x.size:
                raise ValueError(
                    f"Shape mismatch for L={L}: "
                    f"counts_L.shape={counts_L.shape}, len(sample_iters)={x.size}."
                )

            valid = np.isfinite(counts_L)
            n_valid = np.sum(valid, axis=0)
            counts_for_min = np.where(valid, counts_L, np.inf)
            min_counts = np.min(counts_for_min, axis=0)
            min_counts = np.where(n_valid > 0, min_counts, np.nan)
            finite_mask = np.isfinite(min_counts) & (n_valid > 0)

            if not np.any(finite_mask):
                continue

            color = cmap(layer_idx / max(n_layers - 1, 1))
            ax.plot(
                x[finite_mask],
                min_counts[finite_mask],
                marker="o",
                linestyle="-",
                linewidth=1.2,
                markersize=4.5,
                color=color,
                label=f"L={L}",
            )

        ax.set_xlabel("Iterations")
        ax.set_ylabel(rf"Minimum QFIM eigenvalue count ($\lambda_i \geq {threshold_label}$)")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(t)) for t in x], rotation=45, ha="right")
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.00),
            borderaxespad=0.0,
            frameon=True,
            framealpha=0.9,
        )

        save_fig(
            fig,
            ax,
            outpath,
            outside_legend=True,
            legend_space_frac=0.22,
        )


    qfim_eigcount_sample_iters = np.asarray(sample_iters, dtype=NP_INT_DTYPE)
    qfim_eigcount_time_indices = np.arange(
        qfim_eigcount_sample_iters.size,
        dtype=NP_INT_DTYPE,
    )

    for threshold in (
        QFIM_PATH_EIGCOUNT_THRESHOLDS
        if INCLUDE_OPTIMIZATION_PATH_QFIM
        else ()
    ):
        eigcount_history_all_by_layer = qfim_eigcount_history_by_layer(
            qfim_eigs_history_optimization_path_by_layer,
            vqe_layer_list,
            sample_iters,
            threshold=threshold,
        )
        eigcount_history_by_layer = {
            int(L): np.asarray(counts, dtype=NP_REAL_DTYPE)[
                :,
                qfim_eigcount_time_indices,
            ]
            for L, counts in eigcount_history_all_by_layer.items()
        }
        threshold_tag = _thr_tag(threshold)
        threshold_label = _threshold_tex(threshold)

        plot_qfim_eigcount_history_mean_by_layer(
            eigcount_history_by_layer,
            vqe_layer_list,
            qfim_eigcount_sample_iters,
            threshold=threshold,
            title=(
                rf"Mean QFIM eigenvalue count along optimization path "
                rf"($\lambda_i \geq {threshold_label}$, {keep_label})"
            ),
            outpath=os.path.join(
                qfim_eigcount_optimization_path_mean_dir,
                f"qfim_eigcount_mean_history_optimization_path_thr_{threshold_tag}_{keep_key}.pdf",
            ),
            cmap=cmap,
        )

        plot_qfim_eigcount_history_min_by_layer(
            eigcount_history_by_layer,
            vqe_layer_list,
            qfim_eigcount_sample_iters,
            threshold=threshold,
            title=(
                rf"Minimum QFIM eigenvalue count along optimization path "
                rf"($\lambda_i \geq {threshold_label}$, {keep_label})"
            ),
            outpath=os.path.join(
                qfim_eigcount_optimization_path_min_dir,
                f"qfim_eigcount_min_history_optimization_path_thr_{threshold_tag}_{keep_key}.pdf",
            ),
            cmap=cmap,
        )


    # ============================================================
    # Mean ± SEM scalar QFIM diagnostics
    #   1. Sum of QFIM eigenvalues at or above the rank threshold
    #   2. Sum of absolute values of QFIM matrix entries
    #   reduced keep=(0,1,2,3) only
    # ============================================================
    # The trace summary below uses optimization-path samples. The absolute-entry
    # summary remains based on the random-point QFIM data saved above.
    def _metric_mean_sem_by_layer(metric_by_layer: dict, layers) -> dict:
        stats_by_layer = {}

        for L in layers:
            if metric_by_layer.get(L) is None:
                continue

            mean_L, sem_L = _sample_mean_sem(metric_by_layer[L])

            stats_by_layer[L] = {
                "mean": mean_L,
                "sem": sem_L,
                "n": NP_INT_DTYPE(
                    np.count_nonzero(np.isfinite(metric_by_layer[L]))
                ),
            }

        return stats_by_layer


    def plot_metric_mean_sem_by_layer(
        metric_by_layer: dict,
        layers,
        *,
        ylabel: str,
        title: str,
        outpath: str,
        label: str,
        color="C0",
        marker: str = "o",
        log_scale: bool = False,
    ):
        stats_by_layer = _metric_mean_sem_by_layer(metric_by_layer, layers)

        x, means, sems = _mean_sem_arrays_from_by_layer(
            stats_by_layer,
            layers,
        )

        finite = np.isfinite(means) & np.isfinite(sems)
        if x.size == 0 or not np.any(finite):
            return

        x = x[finite]
        means = means[finite]
        sems = sems[finite]

        fig, ax = new_fig_ax(outside_legend=False)

        ax.errorbar(
            x,
            means,
            yerr=sems,
            marker=marker,
            linestyle="-",
            linewidth=1.2,
            markersize=6.0,
            capsize=4.0,
            elinewidth=1.0,
            color=color,
            label=label,
        )

        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(L)) for L in x])

        if log_scale:
            ax.set_yscale("log")

        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="best", frameon=True, framealpha=0.9)

        save_fig(fig, ax, outpath, outside_legend=False)


    if INCLUDE_OPTIMIZATION_PATH_QFIM and INCLUDE_QFIM_TRACE_FIGURES:
        plot_metric_mean_sem_by_layer(
            qfim_trace_history_optimization_path_by_layer,
            qfim_trace_history_layer_list,
            ylabel=QFIM_TRACE_MEAN_YLABEL,
            title=(
                rf"QFIM trace mean $\pm$ SEM vs Layers along optimization path "
                rf"({keep_label})"
            ),
            outpath=os.path.join(
                qfim_trace_dir,
                f"qfim_trace_mean_errorbar_optimization_path_{keep_key}.pdf",
            ),
            label=QFIM_TRACE_SUM_LABEL,
            color="C0",
            marker="o",
            log_scale=False,
        )

    if INCLUDE_OPTIMIZATION_PATH_QFIM:
        plot_metric_mean_sem_by_layer(
            qfim_shannon_entropy_history_optimization_path_by_layer,
            qfim_trace_history_layer_list,
            ylabel=QFIM_SHANNON_ENTROPY_YLABEL,
            title=(
                rf"QFIM spectral Shannon entropy mean $\pm$ SEM vs Layers "
                rf"along optimization path ({keep_label})"
            ),
            outpath=os.path.join(
                qfim_shannon_entropy_dir,
                (
                    "qfim_shannon_entropy_flattened_mean_sem_"
                    "optimization_path_by_layer_"
                    f"{QFIM_SHANNON_ENTROPY_THRESHOLD_TAG}_{keep_key}.pdf"
                ),
            ),
            label=QFIM_SHANNON_ENTROPY_LABEL,
            color="C0",
            marker="o",
            log_scale=False,
        )

    plot_metric_mean_sem_by_layer(
        qfim_abs_entry_sum_reduced_0123_by_layer,
        qfim_layer_list,
        ylabel="Mean elementwise absolute sum",
        title=rf"QFIM elementwise-absolute-sum mean $\pm$ SEM vs Layers ({keep_label}) at {qfim_num_random_samples} random points",
        outpath=os.path.join(
            qfim_abs_entry_sum_dir,
            f"qfim_abs_entry_sum_mean_errorbar_{keep_key}.pdf",
        ),
        label=r"$\sum_{i,j} |F_{ij}|$",
        color="C1",
        marker="s",
        log_scale=False,
    )

    # ============================================================
    # Optional keep=(0,1,2,3,4) QFIM figures
    # ============================================================
    def _warn_skip_new_figure(message: str) -> None:
        warnings.warn(
            f"Skipping optional QFIM figure: {message}",
            RuntimeWarning,
            stacklevel=2,
        )


    def _load_optional_npz_result(path: str, *, description: str):
        if not os.path.exists(path):
            _warn_skip_new_figure(
                f"{description} result file was not found: {path}"
            )
            return None

        try:
            return load_npz_result(path)
        except (OSError, ValueError, KeyError) as exc:
            _warn_skip_new_figure(
                f"could not load {description} result file {path}: {exc}"
            )
            return None


    def _summary_layers_or_none(result: dict, *, description: str):
        if "layers" not in result:
            _warn_skip_new_figure(f"{description} archive has no 'layers' key")
            return None

        layers = [
            int(L)
            for L in np.asarray(result["layers"], dtype=NP_INT_DTYPE).reshape(-1)
        ]

        if not layers:
            _warn_skip_new_figure(f"{description} archive has an empty layer list")
            return None

        return layers


    def _summary_sample_iters_or_none(result: dict, *, description: str):
        if "sample_iters" not in result:
            _warn_skip_new_figure(
                f"{description} archive has no 'sample_iters' key"
            )
            return None

        sample_iters_result = np.asarray(
            result["sample_iters"],
            dtype=NP_INT_DTYPE,
        ).reshape(-1)

        if sample_iters_result.size == 0:
            _warn_skip_new_figure(
                f"{description} archive has an empty 'sample_iters' array"
            )
            return None

        return sample_iters_result


    def render_qfim_keep01234_core_figures() -> None:
        """Render the keep=(0,1,2,3,4) counterparts of the core QFIM figures."""
        random_result_path = os.path.join(
            qfim_results_dir,
            f"qfim_random_points_{keep_key_5}.npz",
        )
        random_result = _load_optional_npz_result(
            random_result_path,
            description=(
                "keep01234 random-point QFIM result; rerun "
                "DPQC_overparam_reset_qfim.py for complete keep01234 figures"
            ),
        )
        if random_result is not None:
            random_layers = _summary_layers_or_none(
                random_result,
                description="keep01234 random-point QFIM result",
            )

            if random_layers is not None:
                num_random_samples = int(
                    np.asarray(
                        random_result.get("num_qfim_samples", NUM_QFIM_SAMPLES),
                        dtype=NP_INT_DTYPE,
                    ).reshape(-1)[0]
                )
                eigs_by_layer = _load_layer_arrays_from_npz(
                    random_result,
                    random_layers,
                    "eigs_desc",
                    dtype=NP_REAL_DTYPE,
                )
                rank_by_layer = {
                    int(L): qfim_rank_at_or_above_threshold(eigs)
                    for L, eigs in eigs_by_layer.items()
                }
                trace_by_layer = {
                    int(L): qfim_trace_at_or_above_rank_threshold(eigs)
                    for L, eigs in eigs_by_layer.items()
                }
                shannon_entropy_by_layer = {
                    int(L): qfim_spectral_shannon_entropy(eigs)
                    for L, eigs in eigs_by_layer.items()
                }
                abs_entry_sum_by_layer = _load_layer_arrays_from_npz(
                    random_result,
                    random_layers,
                    "abs_entry_sum",
                    dtype=NP_REAL_DTYPE,
                )
                for L in random_layers:
                    if int(L) not in eigs_by_layer:
                        continue
                    save_qfim_eigs_by_index(
                        eigs_by_layer[int(L)],
                        title=(
                            rf"QFIM eigenvalues at {num_random_samples} random "
                            rf"points (L={int(L)}, {keep_label_5})"
                        ),
                        outpath=os.path.join(
                            qfim_eigs_dir_red5,
                            f"L{int(L)}_reduced_01234.pdf",
                        ),
                    )

                if INCLUDE_QFIM_EIGS_BY_INDEX_LAYERS:
                    save_qfim_eigs_by_index_colored_by_layer(
                        eigs_by_layer,
                        random_layers,
                        title=(
                            rf"QFIM eigenvalues at {num_random_samples} random "
                            rf"points ({keep_label_5})"
                        ),
                        outpath=os.path.join(
                            qfim_eigs_dir,
                            "qfim_eigs_by_index_layers_reduced_keep_01234.pdf",
                        ),
                        cmap=cmap,
                    )

                plot_qfim_random_eigcount_threshold_overlay(
                    eigs_by_layer,
                    random_layers,
                    QFIM_PATH_EIGCOUNT_THRESHOLDS,
                    title=(
                        "QFIM eigenvalue count at random points by threshold "
                        f"({keep_label_5})"
                    ),
                    outpath=os.path.join(
                        qfim_eigcount_random_dir,
                        (
                            "qfim_eigcount_threshold_overlay_random_points_"
                            f"{keep_key_5}.pdf"
                        ),
                    ),
                    cmap=cmap,
                )

                plot_qfim_rank_max_mean_sem_by_layer(
                    rank_by_layer,
                    random_layers,
                    title=(
                        f"QFIM rank over {num_random_samples} random parameter "
                        f"points ({keep_label_5})"
                    ),
                    outpath=os.path.join(
                        qfim_rank_random_dir,
                        (
                            "qfim_rank_mean_sem_min_max_random_points_"
                            f"{QFIM_RANK_THRESHOLD_TAG}_{keep_key_5}.pdf"
                        ),
                    ),
                )

                if INCLUDE_QFIM_TRACE_FIGURES:
                    plot_qfim_trace_max_mean_sem_by_layer(
                        trace_by_layer,
                        random_layers,
                        title=(
                            rf"QFIM trace over {num_random_samples} random points "
                            rf"({keep_label_5})"
                        ),
                        outpath=os.path.join(
                            qfim_trace_dir,
                            (
                                "qfim_trace_max_mean_sem_random_points_"
                                "reduced_01234.pdf"
                            ),
                        ),
                        color_max="C3",
                        color_mean="C0",
                        color_min="C2",
                        marker_max="^",
                        marker_mean="o",
                        marker_min="v",
                        lw=1.4,
                        log_scale=False,
                    )

                plot_qfim_trace_max_mean_sem_by_layer(
                    shannon_entropy_by_layer,
                    random_layers,
                    title=(
                        "QFIM spectral Shannon entropy over "
                        f"{num_random_samples} random points ({keep_label_5})"
                    ),
                    outpath=os.path.join(
                        qfim_shannon_entropy_dir,
                        (
                            "qfim_shannon_entropy_max_mean_sem_random_points_"
                            f"{QFIM_SHANNON_ENTROPY_THRESHOLD_TAG}_"
                            f"{keep_key_5}.pdf"
                        ),
                    ),
                    color_max="C3",
                    color_mean="C0",
                    color_min="C2",
                    marker_max="^",
                    marker_mean="o",
                    marker_min="v",
                    lw=1.4,
                    log_scale=False,
                    ylabel=QFIM_SHANNON_ENTROPY_YLABEL,
                )

                plot_metric_mean_sem_by_layer(
                    abs_entry_sum_by_layer,
                    random_layers,
                    ylabel="Mean elementwise absolute sum",
                    title=(
                        rf"QFIM elementwise-absolute-sum mean $\pm$ SEM vs "
                        rf"Layers ({keep_label_5}) at {num_random_samples} "
                        "random points"
                    ),
                    outpath=os.path.join(
                        qfim_abs_entry_sum_dir,
                        f"qfim_abs_entry_sum_mean_errorbar_{keep_key_5}.pdf",
                    ),
                    label=r"$\sum_{i,j} |F_{ij}|$",
                    color="C1",
                    marker="s",
                    log_scale=False,
                )
        if not INCLUDE_OPTIMIZATION_PATH_QFIM:
            return

        eigs_history_path = os.path.join(
            qfim_results_dir,
            f"qfim_eigs_history_optimization_path_{keep_key_5}.npz",
        )
        eigs_history_result = _load_optional_npz_result(
            eigs_history_path,
            description=(
                "keep01234 optimization-path QFIM-eigenvalue result; rerun "
                "DPQC_overparam_reset_qfim.py for spectrum-dependent figures"
            ),
        )

        eigs_history_layers = None
        eigs_history_sample_iters = None
        eigs_history_by_layer = {}

        if eigs_history_result is not None:
            eigs_history_layers = _summary_layers_or_none(
                eigs_history_result,
                description="keep01234 optimization-path QFIM-eigenvalue result",
            )
            eigs_history_sample_iters = _summary_sample_iters_or_none(
                eigs_history_result,
                description="keep01234 optimization-path QFIM-eigenvalue result",
            )

            if (
                eigs_history_layers is not None
                and eigs_history_sample_iters is not None
            ):
                eigs_history_by_layer = _load_layer_arrays_from_npz(
                    eigs_history_result,
                    eigs_history_layers,
                    suffix=None,
                    dtype=NP_REAL_DTYPE,
                )
                for threshold in QFIM_PATH_EIGCOUNT_THRESHOLDS:
                    eigcount_history_by_layer = qfim_eigcount_history_by_layer(
                        eigs_history_by_layer,
                        eigs_history_layers,
                        eigs_history_sample_iters,
                        threshold=threshold,
                    )
                    threshold_tag = _thr_tag(threshold)
                    threshold_label = _threshold_tex(threshold)

                    plot_qfim_eigcount_history_mean_by_layer(
                        eigcount_history_by_layer,
                        eigs_history_layers,
                        eigs_history_sample_iters,
                        threshold=threshold,
                        title=(
                            "Mean QFIM eigenvalue count along optimization path "
                            rf"($\lambda_i \geq {threshold_label}$, "
                            f"{keep_label_5})"
                        ),
                        outpath=os.path.join(
                            qfim_eigcount_optimization_path_mean_dir,
                            (
                                "qfim_eigcount_mean_history_optimization_path_"
                                f"thr_{threshold_tag}_{keep_key_5}.pdf"
                            ),
                        ),
                        cmap=cmap,
                    )
                    plot_qfim_eigcount_history_min_by_layer(
                        eigcount_history_by_layer,
                        eigs_history_layers,
                        eigs_history_sample_iters,
                        threshold=threshold,
                        title=(
                            "Minimum QFIM eigenvalue count along optimization "
                            rf"path ($\lambda_i \geq {threshold_label}$, "
                            f"{keep_label_5})"
                        ),
                        outpath=os.path.join(
                            qfim_eigcount_optimization_path_min_dir,
                            (
                                "qfim_eigcount_min_history_optimization_path_"
                                f"thr_{threshold_tag}_{keep_key_5}.pdf"
                            ),
                        ),
                        cmap=cmap,
                    )

        trace_history_layers = eigs_history_layers
        trace_history_sample_iters = eigs_history_sample_iters
        trace_history_by_layer = {
            int(L): qfim_trace_at_or_above_rank_threshold(eigs)
            for L, eigs in eigs_history_by_layer.items()
        }
        shannon_entropy_history_by_layer = {
            int(L): qfim_spectral_shannon_entropy(eigs)
            for L, eigs in eigs_history_by_layer.items()
        }

        if (
            INCLUDE_QFIM_TRACE_FIGURES
            and trace_history_layers is not None
            and trace_history_sample_iters is not None
        ):
            plot_qfim_trace_history_mean_by_layer(
                trace_history_by_layer,
                trace_history_layers,
                trace_history_sample_iters,
                title=(
                    "Mean QFIM trace along optimization path "
                    f"({keep_label_5})"
                ),
                outpath=os.path.join(
                    qfim_trace_dir,
                    f"qfim_trace_mean_history_optimization_path_{keep_key_5}.pdf",
                ),
                cmap=cmap,
                log_scale=False,
            )
            plot_metric_mean_sem_by_layer(
                trace_history_by_layer,
                trace_history_layers,
                ylabel=QFIM_TRACE_MEAN_YLABEL,
                title=(
                    rf"QFIM trace mean $\pm$ SEM vs Layers along optimization "
                    rf"path ({keep_label_5})"
                ),
                outpath=os.path.join(
                    qfim_trace_dir,
                    (
                        "qfim_trace_mean_errorbar_optimization_path_"
                        f"{keep_key_5}.pdf"
                    ),
                ),
                label=QFIM_TRACE_SUM_LABEL,
                color="C0",
                marker="o",
                log_scale=False,
            )

        if (
            trace_history_layers is not None
            and trace_history_sample_iters is not None
        ):
            plot_qfim_trace_history_mean_by_layer(
                shannon_entropy_history_by_layer,
                trace_history_layers,
                trace_history_sample_iters,
                title=(
                    "Mean QFIM spectral Shannon entropy along optimization path "
                    f"({keep_label_5})"
                ),
                outpath=os.path.join(
                    qfim_shannon_entropy_dir,
                    (
                        "qfim_shannon_entropy_mean_sem_optimization_path_"
                        "by_iteration_"
                        f"{QFIM_SHANNON_ENTROPY_THRESHOLD_TAG}_{keep_key_5}.pdf"
                    ),
                ),
                ylabel=QFIM_SHANNON_ENTROPY_YLABEL,
                metric_name="QFIM spectral Shannon entropy",
                cmap=cmap,
                log_scale=False,
            )
            plot_metric_mean_sem_by_layer(
                shannon_entropy_history_by_layer,
                trace_history_layers,
                ylabel=QFIM_SHANNON_ENTROPY_YLABEL,
                title=(
                    rf"QFIM spectral Shannon entropy mean $\pm$ SEM vs Layers "
                    rf"along optimization path ({keep_label_5})"
                ),
                outpath=os.path.join(
                    qfim_shannon_entropy_dir,
                    (
                        "qfim_shannon_entropy_flattened_mean_sem_"
                        "optimization_path_by_layer_"
                        f"{QFIM_SHANNON_ENTROPY_THRESHOLD_TAG}_{keep_key_5}.pdf"
                    ),
                ),
                label=QFIM_SHANNON_ENTROPY_LABEL,
                color="C0",
                marker="o",
                log_scale=False,
            )


    render_qfim_keep01234_core_figures()


    if args.with_hessian:
        run_hessian_workflow(args)
    else:
        # Ordinary visualization only reads saved Hessians. Explicit Hessian
        # workflow flags retain their existing compute/reuse behavior.
        _saved_hessian_dir, _saved_hessian_figures_dir = _resolve_hessian_paths(args)
        if (_saved_hessian_dir / "hessian_random_points.npz").is_file():
            visualize_hessian_results(
                _saved_hessian_dir,
                _saved_hessian_figures_dir,
                expected_h_param=float(args.h_param),
                layers=args.hessian_layers,
                expected_output_family=str(args.output_family),
                rank_threshold=args.hessian_rank_threshold,
                spectrum_layers=args.hessian_spectrum_layers,
                spectrum_bins=args.hessian_spectrum_bins,
            )
        else:
            print(
                "VQE/QFIM visualization complete. No optional saved "
                f"random-point Hessian results for {output_family} "
                f"in {_saved_hessian_dir}.",
                flush=True,
            )

    print(f"Visualized Hamiltonian parameter h: {h_param}")
    print(f"Saved figures to: {save_dir}")

    run_qfim_spectrum_workflow(args)
    if not args.skip_optimization_path_rank:
        run_optimization_path_rank_workflow(args, allow_missing=True, allow_stale=True)
    return 0


def main(argv=None):
    args = _parse_cli_args(argv)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.loss_heatmap_only:
        from common.analysis.energy.vqe_loss_heatmap import run_saved_loss_heatmap_visualization
        run_saved_loss_heatmap_visualization(family="dpqc_reset", h_param=args.h_param)
    elif args.convergence_only:
        from common.analysis.energy.convergence_results import run_saved_convergence_visualization
        run_saved_convergence_visualization(
            family="dpqc_reset", h_param=args.h_param,
            tolerances=args.convergence_tolerances,
        )
    elif args.optimization_path_rank_only:
        run_optimization_path_rank_workflow(args)
    elif args.qfim_spectrum_only:
        run_qfim_spectrum_workflow(args)
    elif args.hessian_spectrum_only:
        run_hessian_spectrum_workflow(args)
    elif args.qfim_logdet_only:
        run_qfim_logdet_workflow(args)
    elif args.gap_normalized_only:
        run_gap_normalized_energy_workflow(args)
    elif args.hessian_only:
        run_hessian_workflow(args)
    else:
        return run_saved_visualization(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
