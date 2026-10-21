#!/usr/bin/env python
# coding: utf-8
"""Visualize saved fixed-Rx(pi) reset-DPQC VQE and QFIM results.

The default workflow reads saved VQE and random-point QFIM archives and
renders QFIM optimization-path ranks when available. The current Cartan model
has 60 angles per layer and rejects results from the former 12-angle circuit.

Use --qfim-spectrum-only for log-eigenvalue variance, minimum positive
eigenvalues, and mean-density/pooled histograms from saved QFIM eigenvalues.
Use --qfim-logdet-only for mean log det(I + kappa F).
These QFIM-only modes require no VQE results or quantum runtime.
Use --loss-heatmap-only, --convergence-only, or --gap-normalized-only for
saved VQE energy diagnostics. Normal plotting never runs training.

Results use figs/dpqc_reset/u3_cartan/h_<h>/, with figures under
figures/energy/ and figures/qfim/. The reset_model_metadata.json marker is
validated before loading archives.

Examples::

    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --qfim-spectrum-only
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --qfim-logdet-only

The plotting runtime is dpqc_reset_visualize_runtime.py, launched in its
own process with the result family fixed to dpqc_reset.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence


_MODULE_DIR = Path(__file__).resolve().parent
_SRC_DIR = _MODULE_DIR.parent
_BASE_VISUALIZER = _MODULE_DIR / "dpqc_reset_visualize_runtime.py"
_OUTPUT_FAMILY = "dpqc_reset"


def _finite_float(value: str) -> float:
    """Parse one finite floating-point command-line value."""
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(
            "value must be a finite number"
        ) from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be a finite number")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(
            "value must be a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _comma_separated_ints(value: str) -> tuple[int, ...]:
    tokens = value.split(",")
    if not tokens or any(not token.strip() for token in tokens):
        raise argparse.ArgumentTypeError(
            "value must be a non-empty comma-separated integer list"
        )
    try:
        parsed = tuple(int(token.strip()) for token in tokens)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "value must be a comma-separated integer list"
        ) from exc
    if any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("layers must be positive integers")
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("layers must not be duplicated")
    return parsed


def _default_h_param() -> float:
    """Read the Hamiltonian default used by the reset compute program."""
    src_dir = str(_SRC_DIR)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from common import config_overparam as cfg

    return float(cfg.H_PARAM)


def _parse_cli_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize saved fixed-Rx(pi) reset-DPQC VQE and random-point QFIM. "
            "Default plotting uses VQE and QFIM results only."
        )
    )
    parser.add_argument(
        "--h-param",
        type=_finite_float,
        default=_default_h_param(),
        help=(
            "Hamiltonian parameter h whose reset-DPQC results are loaded "
            "(default: H_PARAM from config_overparam.py)."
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
            "convergence statistics. Repeat the option for multiple values "
            "(default: 1e-2, 1e-4, 1e-6)."
        ),
    )
    visualization_mode = parser.add_mutually_exclusive_group()
    visualization_mode.add_argument(
        "--loss-heatmap-only", action="store_true",
        help=(
            "Render step-versus-layer heatmaps of mean energy and mean absolute "
            "energy error from saved VQE histories only. No quantum runtime "
            "or numerical recalculation is needed."
        ),
    )
    visualization_mode.add_argument(
        "--convergence-only", action="store_true",
        help="Render first-passage figures from saved VQE histories only.",
    )
    visualization_mode.add_argument(
        "--optimization-path-rank-only",
        action="store_true",
        help=(
            "Render only cached optimization-path QFIM ranks versus "
            "layers. The complete QFIM archive is required; no numerical "
            "calculation or quantum runtime is used."
        ),
    )
    parser.add_argument(
        "--skip-optimization-path-rank", action="store_true",
        help="Omit cached optimization-path rank figures; plot the other saved results.",
    )
    visualization_mode.add_argument(
        "--qfim-spectrum-only",
        action="store_true",
        help=(
            "Render log-eigenvalue variance, minimum positive eigenvalue, and "
            "mean-density and pooled histograms using saved random-point QFIM spectra only."
        ),
    )
    visualization_mode.add_argument(
        "--qfim-logdet-only",
        action="store_true",
        help=(
            "Render only mean log det(I + kappa F) versus layers from saved "
            "random-point QFIM spectra. No training or QFIM "
            "calculations are run."
        ),
    )
    visualization_mode.add_argument(
        "--gap-normalized-only",
        action="store_true",
        help=(
            "Render only the gap-normalized final-energy error and success "
            "probability from saved VQE energies. No QFIM or "
            "training calculations are run."
        ),
    )
    parser.add_argument(
        "--qfim-spectrum-layers",
        type=_comma_separated_ints,
        default=None,
        metavar="l1,l2,...",
        help="Unique positive saved layers for histogram overlays (default: all saved layers).",
    )
    parser.add_argument(
        "--qfim-spectrum-bins",
        type=_positive_int,
        default=50,
        help="Number of common log10-eigenvalue bins for trial-normalized densities (default: 50).",
    )
    parser.add_argument(
        "--qfim-spectrum-results-dir",
        type=Path,
        default=None,
        help="QFIM archive directory override for --qfim-spectrum-only.",
    )
    parser.add_argument(
        "--qfim-spectrum-figures-dir",
        type=Path,
        default=None,
        help="Spectrum output directory override for --qfim-spectrum-only.",
    )
    parser.add_argument(
        "--qfim-logdet-kappa",
        type=_positive_float,
        default=1.0,
        metavar="KAPPA",
        help="Positive kappa for the saved-QFIM log-determinant metric (default: 1).",
    )
    args = parser.parse_args(argv)
    if not args.qfim_spectrum_only and (
        args.qfim_spectrum_results_dir is not None
        or args.qfim_spectrum_figures_dir is not None
    ):
        parser.error("QFIM spectrum directory overrides require --qfim-spectrum-only.")
    if args.optimization_path_rank_only and args.skip_optimization_path_rank:
        parser.error("--optimization-path-rank-only cannot be combined with --skip-optimization-path-rank.")
    return args


def _build_visualizer_command(
    h_param: float,
    convergence_tolerances: Sequence[float] | None = None,
    *,
    loss_heatmap_only: bool = False,
    convergence_only: bool = False,
    gap_normalized_only: bool = False,
    optimization_path_rank_only: bool = False,
    skip_optimization_path_rank: bool = False,
    qfim_logdet_only: bool = False,
    qfim_logdet_kappa: float = 1.0,
    qfim_spectrum_only: bool = False,
    qfim_spectrum_layers: Sequence[int] | None = None,
    qfim_spectrum_bins: int = 50,
    qfim_spectrum_results_dir: Path | None = None,
    qfim_spectrum_figures_dir: Path | None = None,
) -> tuple[str, ...]:
    """Return the fixed-family child-process command for saved-data plots."""
    h_param = float(h_param)
    if not math.isfinite(h_param):
        raise ValueError("h_param must be finite.")
    if not _BASE_VISUALIZER.is_file():
        raise FileNotFoundError(
            f"Reset-DPQC plotting runtime was not found: {_BASE_VISUALIZER}"
        )
    modes = {
        "loss-heatmap-only": loss_heatmap_only,
        "convergence-only": convergence_only,
        "gap-normalized-only": gap_normalized_only,
        "optimization-path-rank-only": optimization_path_rank_only,
        "qfim-logdet-only": qfim_logdet_only,
        "qfim-spectrum-only": qfim_spectrum_only,
    }
    if sum(bool(selected) for selected in modes.values()) > 1:
        raise ValueError("Visualization modes are mutually exclusive.")
    if optimization_path_rank_only and skip_optimization_path_rank:
        raise ValueError("Cannot request and skip optimization-path rank figures together.")
    if not qfim_spectrum_only and (
        qfim_spectrum_results_dir is not None or qfim_spectrum_figures_dir is not None
    ):
        raise ValueError("QFIM spectrum directory overrides require qfim_spectrum_only.")
    qfim_logdet_kappa = float(qfim_logdet_kappa)
    if not math.isfinite(qfim_logdet_kappa) or qfim_logdet_kappa <= 0.0:
        raise ValueError("qfim_logdet_kappa must be finite and positive.")
    command = [
        sys.executable, str(_BASE_VISUALIZER),
        "--h-param", repr(h_param), "--output-family", _OUTPUT_FAMILY,
        "--skip-optimization-path-qfim", "--skip-qfim-eigs-by-index-layers",
        "--qfim-logdet-kappa", repr(qfim_logdet_kappa),
        "--qfim-spectrum-bins", str(_positive_int(str(qfim_spectrum_bins))),
    ]
    if skip_optimization_path_rank:
        command.append("--skip-optimization-path-rank")
    if qfim_spectrum_layers is not None:
        normalized_layers = _comma_separated_ints(
            ",".join(str(layer) for layer in qfim_spectrum_layers)
        )
        command.extend(("--qfim-spectrum-layers", ",".join(map(str, normalized_layers))))
    for tolerance in (() if convergence_tolerances is None else convergence_tolerances):
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("convergence tolerances must be finite and positive")
        command.extend(("--convergence-tolerance", repr(tolerance)))
    for flag, selected in modes.items():
        if selected:
            command.append("--" + flag)
    if qfim_spectrum_results_dir is not None:
        command.extend(("--qfim-spectrum-results-dir", str(qfim_spectrum_results_dir)))
    if qfim_spectrum_figures_dir is not None:
        command.extend(("--qfim-spectrum-figures-dir", str(qfim_spectrum_figures_dir)))
    return tuple(command)


def _run_visualizer(
    h_param: float,
    convergence_tolerances: Sequence[float] | None = None,
    **visualization_options,
) -> int:
    """Run the canonical plotter and propagate its process status."""
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        _build_visualizer_command(
            h_param,
            convergence_tolerances,
            **visualization_options,
        ),
        check=False,
        env=environment,
        shell=False,
    )
    return int(completed.returncode)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    return _run_visualizer(
        args.h_param,
        args.convergence_tolerances,
        loss_heatmap_only=args.loss_heatmap_only,
        convergence_only=args.convergence_only,
        gap_normalized_only=args.gap_normalized_only,
        optimization_path_rank_only=args.optimization_path_rank_only,
        skip_optimization_path_rank=args.skip_optimization_path_rank,
        qfim_logdet_only=args.qfim_logdet_only,
        qfim_logdet_kappa=args.qfim_logdet_kappa,
        qfim_spectrum_only=args.qfim_spectrum_only,
        qfim_spectrum_layers=args.qfim_spectrum_layers,
        qfim_spectrum_bins=args.qfim_spectrum_bins,
        qfim_spectrum_results_dir=args.qfim_spectrum_results_dir,
        qfim_spectrum_figures_dir=args.qfim_spectrum_figures_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
