#!/usr/bin/env python
# coding: utf-8
"""Visualize saved fixed-Rx(pi) reset-DPQC results.

The current pair blocks use independent local RY-RZ-RY rotations before and
after RXX-RYY-RZZ (60 angles per layer). Model metadata rejects results from
the former 12-angle circuit; recompute those results with the current model.

Run ``DPQC_overparam_reset_vqe.py`` once for training results and use
``DPQC_overparam_reset_compute.py`` for the independent QFIM/Hessian analyses,
from the project directory that should contain the ``figs`` output tree.
Existing training results can be reused; visualization never runs VQE.
Figures are grouped under ``figures/energy``, ``figures/hessian``,
``figures/hs`` (reserved), and ``figures/qfim``.
Normal visualization writes trial-wise reduced purity and energy-error heatmaps
to ``h_<h_param>/purity``. Older histories use matching trajectory data or the
saved parameter checkpoints, with the step numbers shown on both plots.
The QFIM log10 histogram plots the arithmetic mean of unit-area trial
densities on common bins, using all saved trials (default: 100), without
dividing by the peak. An empty active trial makes its layer density undefined.
Normal visualization also writes ``figures/energy/energy_error_history_logstat.pdf``
with the same lognormal error center and shaded band as Unitary-PQC, using
all saved VQE iterations and the shared DPQC plotting implementation.
Early-stopped runs retain their terminal values on the common history grid;
the history axes identify this policy. ``vqe_stopping_steps.pdf`` and its
statistics archive report actual update counts and the number of early stops.
Use ``--convergence-only`` to plot first-passage step statistics from saved
VQE histories alone. Thresholds default to 1e-2, 1e-4, and 1e-6; repeat
``--convergence-tolerance`` to select other absolute energy-error thresholds.
Use ``--loss-heatmap-only`` for step-versus-layer heatmaps of the arithmetic
mean energy and mean absolute energy error across trials. These heatmaps are
saved as PNG and included in normal visualization; the saved-only mode needs no QFIM,
Hessian, or quantum runtime.
The shared visualizer renders ``success_probability_multiple_tolerances.pdf``
at final energy-error tolerances 1e-3 through 1e-10 using saved energies.
Gap-normalized errors use a beeswarm plot; normalized success rates at the
same eight tolerances 1e-3 through 1e-10 are saved as a separate figure.
Use ``--qfim-logdet-only`` to render mean log det(I + kappa F) versus layers
from saved random-point QFIM spectra, with no training, QFIM, or Hessian
calculation. ``--qfim-logdet-kappa`` selects a positive kappa (default: 1).

Use ``--qfim-spectrum-only`` for three diagnostics from saved random-point
QFIM eigenvalues, without a quantum runtime: natural-log eigenvalue population
variance per sample, minimum positive eigenvalue (log y-axis), and overlaid
histograms of log10 eigenvalues. All use the existing strict cutoff
``lambda > QFIM_EFFECTIVE_RANK_THRESHOLD``. The first two show mean/SEM and
minimum/maximum across samples; samples with no active eigenvalues are NaN.
Histograms use common bins and unit-area densities per sample. Lines show
the equally weighted sample mean without peak normalization or SD shading.
An empty active trial makes its layer density undefined; singleton SD is zero.
Sample densities and SDs (ddof=1) are saved in the NPZ.
A separate pooled histogram sums counts across all saved samples per layer,
uses the same bins and its own peak normalization, and has no SD band.
It is saved as ``qfim_log10_histogram_pooled_random_points_<keep>.pdf``.
Use ``--qfim-spectrum-layers 2,7`` to
select histogram depths (default: all saved layers) and ``--qfim-spectrum-bins``
for the number of bins (default: 50). Outputs are in ``figures/qfim/spectrum``;
normal visualization also includes these figures. The spectrum-only mode
accepts ``--qfim-spectrum-results-dir`` for the directory containing the two
QFIM archives and ``--qfim-spectrum-figures-dir`` for an output directory.
Matching ``reset_model_metadata.json`` must be in the input directory or an
ancestor directory; saved VQE and Hessian results are not required.

Hessian spectra have the same four diagnostics under ``figures/hessian/spectrum``:
natural-log magnitude variance, minimum active magnitude, and log10-magnitude
histograms with sample mean/SD and pooled counts. Negative eigenvalues contribute
through their absolute values, using ``abs(lambda) > hessian_rank_threshold``.
Normal Hessian visualization includes these figures and their statistics NPZ.
Use ``--hessian-spectrum-only`` to render them from saved Hessian matrices without
VQE, QFIM, or Hessian recalculation. ``--hessian-spectrum-layers`` selects histogram
depths, and ``--hessian-spectrum-bins`` sets the bin count (default: 50).
``--hessian-results-dir`` overrides the input archive directory, and outputs go
in ``spectrum/`` under ``--hessian-figures-dir`` when provided.

Use ``--gap-normalized-only`` to render only the final gap-normalized energy
error and success probability from saved energies, without QFIM or Hessian
analysis. This mode does not require their archives.
This entry point then renders the
saved VQE, random-point QFIM, and random-point Hessian results below
``figs/dpqc_reset/u3_cartan/h_<h_param>`` without recomputing them. Hessian figures are
saved under ``figures/hessian`` (override with ``--hessian-figures-dir``).
QFIM-style Hessian figures include rank, condition number,
absolute spectral sum, signed trace, Shannon entropy, matrix
absolute-entry sum, threshold-count overlays, and per-layer spectra. Scalar
figures show the layerwise minimum, maximum, and mean with SEM. Explicit
``--hessian-only`` or ``--with-hessian`` requests compute fresh Hessian samples
unless ``--reuse-hessian-results`` is also supplied.
Rank and condition numbers are computed from saved Hessian matrices at plot
time. Use ``--hessian-rank-threshold`` to change their active absolute-spectrum
threshold without rerunning the Hessian calculation. Reset Hessian archives
must use schema 3 for the current 60-angle layer.
Participation rank uses ``abs(lambda) > threshold``; rank, absolute spectral
sum, and entropy use ``abs(lambda) >= threshold``. Entropy normalizes those
absolute eigenvalues (nats). A zero active spectrum gives zero participation
rank and entropy. The signed trace uses all eigenvalues without a cutoff.
Signed spectra use a symmetric log scale; absolute spectra use a log scale.
These energy-Hessian figures have no QFIM retained-subsystem duplication.
The sampled statistics and their definitions are also saved in
``hessian_statistics_random_points.npz`` under the figure directory.
Saved matrices also produce three energy-width-normalized curvature figures:
diagonal square sum D, total square sum S, and negative-curvature square
fraction nu_minus. These use the full signed spectrum without the Hessian
rank threshold. Zero matrices give D=S=0 and undefined (NaN) nu_minus.
Hessian participation and curvature effective ranks are saved as numerical
statistics. The shared QFIM figures include Trace figures computed as
``sum(lambda[lambda >= 1e-12])`` and spectral Shannon entropy figures computed
as ``-sum(p * log(p))`` in nats from those same saved eigenvalues.  Here the
probabilities normalize the active spectrum ``lambda >= 1e-12``; a zero active
trace gives entropy zero.  Threshold QFIM rank is computed directly from the
saved spectra as ``count(lambda >= 1e-12)``.  For each retained subsystem, the
random-parameter figures use the number of layers on the x-axis.  The
threshold-rank, Trace, and Shannon-entropy figures show their
means with SEM error bars together with explicit minimum and maximum curves.
Optimization-path effective rank is neither computed nor rendered. Normal
visualization additionally renders cached optimization-path QFIM and Hessian
threshold ranks versus layers: separate saved-checkpoint curves and pooled
mean/SEM/minimum/maximum. These use a fixed inclusive 1e-12 cutoff (absolute
eigenvalues for the Hessian). The legacy skip-optimization-path-QFIM flag
does not disable these saved-rank figures. Missing rank archives and caches
from a different VQE history are skipped with a warning in normal mode;
corrupt or incomplete data remain errors. Skipped path figures are not updated.
Use ``--optimization-path-rank-only`` to render only these figures without
training, QFIM/Hessian calculation, or a quantum runtime. This strict mode
requires complete saved spectra for both metrics.
Use ``--skip-optimization-path-rank`` to omit these cached path figures when
only the current VQE and random-point results should be plotted. This does
not recompute or reuse stale optimization-path spectra.

The plotting implementation lives in ``dpqc_reset_visualize_runtime.py``.
It is launched in a separate Python process with the result family fixed to
``dpqc_reset``. Keeping the model selection here non-configurable prevents a
reset visualization command from silently reading the original DPQC archive.
The reset plotter also validates ``reset_model_metadata.json`` before it
loads the numerical results.  VQE figures are labeled with the optimizer saved
in the numerical archive; legacy archives without that field are labeled Adam.

Examples::

    python src/dpqc/DPQC_overparam_reset_visualize.py
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --loss-heatmap-only
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --gap-normalized-only
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --optimization-path-rank-only
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --qfim-spectrum-only --qfim-spectrum-layers 2,7
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --hessian-only
    python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1 --hessian-only --reuse-hessian-results

In a Jupyter notebook::

    !python src/dpqc/DPQC_overparam_reset_visualize.py --h-param 0.1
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


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(
            "value must be a nonnegative integer"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a nonnegative integer")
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


def _default_hessian_settings() -> tuple[int, int]:
    """Return the random-point sample count and seed used by reset QFIM."""
    src_dir = str(_SRC_DIR)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from common import config_overparam as cfg

    return int(cfg.NUM_QFIM_SAMPLES), int(cfg.PARAMETER_SEED)


def _parse_cli_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    default_hessian_samples, default_hessian_seed = _default_hessian_settings()
    parser = argparse.ArgumentParser(
        description=(
            "Visualize saved fixed-Rx(pi) reset-DPQC VQE, random-point QFIM, "
            "and QFIM-style random-point Hessian statistics, spectra, and "
            "three energy-width-normalized curvature figures. "
            "Hessian results are reused by default."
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
            "Render only cached optimization-path QFIM/Hessian ranks versus "
            "layers. Both complete archives are required; no numerical "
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
            "random-point QFIM spectra. No training, QFIM, or Hessian "
            "calculations are run."
        ),
    )
    visualization_mode.add_argument(
        "--gap-normalized-only",
        action="store_true",
        help=(
            "Render only the gap-normalized final-energy error and success "
            "probability from saved VQE energies. No QFIM, Hessian, or "
            "training calculations are run."
        ),
    )
    visualization_mode.add_argument(
        "--hessian-spectrum-only",
        action="store_true",
        help=(
            "Render absolute-eigenvalue spectrum diagnostics from saved Hessians "
            "only; no VQE, QFIM, or Hessian recalculation is run."
        ),
    )
    visualization_mode.add_argument(
        "--hessian-only",
        action="store_true",
        help=(
            "Compute/load random-point reset-DPQC Hessians and render only "
            "their statistics, spectra, and normalized curvature figures."
        ),
    )
    visualization_mode.add_argument(
        "--with-hessian",
        action="store_true",
        help=(
            "Run the reset-DPQC Hessian workflow after the existing "
            "energy/QFIM figures, recomputing Hessians unless "
            "--reuse-hessian-results is supplied. Without a Hessian mode "
            "option, saved Hessian results are plotted without recomputing."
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
    parser.add_argument(
        "--hessian-spectrum-layers",
        type=_comma_separated_ints,
        default=None,
        metavar="l1,l2,...",
        help="Saved Hessian layers for histogram overlays (default: all loaded layers).",
    )
    parser.add_argument(
        "--hessian-spectrum-bins",
        type=_positive_int,
        default=50,
        help="Number of common log10-absolute-eigenvalue histogram bins (default: 50).",
    )
    parser.add_argument(
        "--reuse-hessian-results",
        action="store_true",
        help=(
            "Render the existing reset-DPQC Hessian result without "
            "recomputing."
        ),
    )
    parser.add_argument(
        "--hessian-results-dir",
        type=Path,
        default=None,
        help="Optional reset-DPQC Hessian numerical-results directory.",
    )
    parser.add_argument(
        "--hessian-figures-dir",
        type=Path,
        default=None,
        help="Optional reset-DPQC Hessian figure output directory.",
    )
    parser.add_argument(
        "--hessian-layers",
        type=_comma_separated_ints,
        default=None,
        help=(
            "Comma-separated layers to analyze "
            "(default: QFIM layer schedule)."
        ),
    )
    parser.add_argument(
        "--hessian-rank-threshold",
        type=_positive_float,
        default=None,
        help=(
            "Positive absolute-eigenvalue threshold for Hessian rank, condition "
            "number, participation rank, absolute trace, and entropy, "
            "applied to saved matrices at plot time "
            "(default: QFIM_EFFECTIVE_RANK_THRESHOLD from config_overparam.py)."
        ),
    )
    parser.add_argument(
        "--hessian-num-samples",
        type=_positive_int,
        default=default_hessian_samples,
        help=(
            "Number of random parameter points per layer "
            f"(default: {default_hessian_samples})."
        ),
    )
    parser.add_argument(
        "--hessian-seed-base",
        type=_nonnegative_int,
        default=default_hessian_seed,
        help=(
            "Shared parameter-bank seed for fresh Hessian samples "
            f"(default: {default_hessian_seed})."
        ),
    )
    parser.add_argument(
        "--hessian-hvp-chunk-size",
        type=_positive_int,
        default=8,
        help=(
            "Number of Hessian-vector products per compiled batch "
            "(default: 8)."
        ),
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
    hessian_spectrum_only: bool = False,
    hessian_spectrum_layers: Sequence[int] | None = None,
    hessian_spectrum_bins: int = 50,
    hessian_only: bool = False,
    with_hessian: bool = False,
    reuse_hessian_results: bool = False,
    hessian_results_dir: Path | None = None,
    hessian_figures_dir: Path | None = None,
    hessian_layers: Sequence[int] | None = None,
    hessian_rank_threshold: float | None = None,
    hessian_num_samples: int | None = None,
    hessian_seed_base: int | None = None,
    hessian_hvp_chunk_size: int | None = None,
) -> tuple[str, ...]:
    """Return the fixed-family child-process command."""
    h_param = float(h_param)
    if not math.isfinite(h_param):
        raise ValueError("h_param must be finite.")
    if not _BASE_VISUALIZER.is_file():
        raise FileNotFoundError(
            f"Reset-DPQC plotting runtime was not found: {_BASE_VISUALIZER}"
        )
    if optimization_path_rank_only and skip_optimization_path_rank:
        raise ValueError("Cannot request and skip optimization-path rank figures together.")
    if loss_heatmap_only and (
        convergence_only or optimization_path_rank_only or gap_normalized_only
        or qfim_logdet_only or qfim_spectrum_only or hessian_spectrum_only
        or hessian_only or with_hessian
    ):
        raise ValueError("loss_heatmap_only is mutually exclusive with other visualization modes.")
    if convergence_only and (
        optimization_path_rank_only or gap_normalized_only or qfim_logdet_only
        or qfim_spectrum_only or hessian_spectrum_only or hessian_only or with_hessian
    ):
        raise ValueError("convergence_only is mutually exclusive with other visualization modes.")
    if hessian_spectrum_only and (
        optimization_path_rank_only or gap_normalized_only or qfim_logdet_only
        or qfim_spectrum_only or hessian_only or with_hessian
    ):
        raise ValueError("hessian_spectrum_only is mutually exclusive with other visualization modes.")
    if optimization_path_rank_only and (
        gap_normalized_only or qfim_logdet_only or qfim_spectrum_only
        or hessian_only or with_hessian
    ):
        raise ValueError("optimization_path_rank_only is mutually exclusive with other visualization modes.")
    if hessian_only and with_hessian:
        raise ValueError("hessian_only and with_hessian are mutually exclusive.")
    if gap_normalized_only and (hessian_only or with_hessian):
        raise ValueError(
            "gap_normalized_only is mutually exclusive with Hessian modes."
        )
    if qfim_logdet_only and (gap_normalized_only or hessian_only or with_hessian):
        raise ValueError("qfim_logdet_only is mutually exclusive with other visualization modes.")
    if qfim_spectrum_only and (qfim_logdet_only or gap_normalized_only or hessian_only or with_hessian):
        raise ValueError("qfim_spectrum_only is mutually exclusive with other visualization modes.")
    if not qfim_spectrum_only and (
        qfim_spectrum_results_dir is not None or qfim_spectrum_figures_dir is not None
    ):
        raise ValueError("QFIM spectrum directory overrides require qfim_spectrum_only.")
    qfim_logdet_kappa = float(qfim_logdet_kappa)
    if not math.isfinite(qfim_logdet_kappa) or qfim_logdet_kappa <= 0.0:
        raise ValueError("qfim_logdet_kappa must be finite and positive.")
    command = [
        sys.executable,
        str(_BASE_VISUALIZER),
        "--h-param",
        repr(h_param),
        "--output-family",
        _OUTPUT_FAMILY,
        "--skip-optimization-path-qfim",
        "--skip-qfim-eigs-by-index-layers",
        "--qfim-logdet-kappa",
        repr(qfim_logdet_kappa),
        "--qfim-spectrum-bins",
        str(_positive_int(str(qfim_spectrum_bins))),
    ]
    if skip_optimization_path_rank:
        command.append("--skip-optimization-path-rank")
    if qfim_spectrum_layers is not None:
        normalized_layers = _comma_separated_ints(
            ",".join(str(layer) for layer in qfim_spectrum_layers)
        )
        command.extend(("--qfim-spectrum-layers", ",".join(map(str, normalized_layers))))
    tolerance_values = (
        () if convergence_tolerances is None else convergence_tolerances
    )
    for tolerance in tolerance_values:
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("convergence tolerances must be finite and positive")
        command.extend(("--convergence-tolerance", repr(tolerance)))

    if loss_heatmap_only:
        command.append("--loss-heatmap-only")
        return tuple(command)

    if convergence_only:
        command.append("--convergence-only")
        return tuple(command)

    if optimization_path_rank_only:
        command.append("--optimization-path-rank-only")
        return tuple(command)

    if qfim_spectrum_only:
        command.append("--qfim-spectrum-only")
        if qfim_spectrum_results_dir is not None:
            command.extend(("--qfim-spectrum-results-dir", str(qfim_spectrum_results_dir)))
        if qfim_spectrum_figures_dir is not None:
            command.extend(("--qfim-spectrum-figures-dir", str(qfim_spectrum_figures_dir)))
        return tuple(command)

    if qfim_logdet_only:
        command.append("--qfim-logdet-only")
        return tuple(command)

    if gap_normalized_only:
        command.append("--gap-normalized-only")
        return tuple(command)

    # The runtime's plain mode renders existing Hessians when available.
    # Only explicit Hessian mode flags can request fresh numerical analysis.
    hessian_requested = bool(hessian_only or with_hessian or hessian_spectrum_only)
    command.extend(("--hessian-spectrum-bins", str(_positive_int(str(hessian_spectrum_bins)))))
    if hessian_spectrum_layers is not None:
        normalized_layers = _comma_separated_ints(
            ",".join(str(layer) for layer in hessian_spectrum_layers)
        )
        command.extend(("--hessian-spectrum-layers", ",".join(map(str, normalized_layers))))
    if hessian_spectrum_only:
        command.append("--hessian-spectrum-only")
    elif hessian_only:
        command.append("--hessian-only")
    elif with_hessian:
        command.append("--with-hessian")
    if hessian_requested and reuse_hessian_results:
        command.append("--reuse-hessian-results")
    if hessian_requested and hessian_results_dir is not None:
        command.extend(("--hessian-results-dir", str(hessian_results_dir)))
    if hessian_requested and hessian_figures_dir is not None:
        command.extend(("--hessian-figures-dir", str(hessian_figures_dir)))
    if hessian_requested and hessian_layers is not None:
        normalized_layers = tuple(int(layer) for layer in hessian_layers)
        if (
            not normalized_layers
            or any(layer <= 0 for layer in normalized_layers)
            or len(set(normalized_layers)) != len(normalized_layers)
        ):
            raise ValueError("hessian_layers must be unique positive integers.")
        command.extend(
            (
                "--hessian-layers",
                ",".join(str(layer) for layer in normalized_layers),
            )
        )
    if hessian_requested and hessian_num_samples is not None:
        command.extend(
            (
                "--hessian-num-samples",
                str(_positive_int(str(hessian_num_samples))),
            )
        )
    if hessian_requested and hessian_rank_threshold is not None:
        command.extend(
            (
                "--hessian-rank-threshold",
                repr(_positive_float(str(hessian_rank_threshold))),
            )
        )
    if hessian_requested and hessian_seed_base is not None:
        command.extend(
            (
                "--hessian-seed-base",
                str(_nonnegative_int(str(hessian_seed_base))),
            )
        )
    if hessian_requested and hessian_hvp_chunk_size is not None:
        command.extend(
            (
                "--hessian-hvp-chunk-size",
                str(_positive_int(str(hessian_hvp_chunk_size))),
            )
        )
    return tuple(command)


def _run_visualizer(
    h_param: float,
    convergence_tolerances: Sequence[float] | None = None,
    **hessian_options,
) -> int:
    """Run the canonical plotter and propagate its process status."""
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        _build_visualizer_command(
            h_param,
            convergence_tolerances,
            **hessian_options,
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
        hessian_spectrum_only=args.hessian_spectrum_only,
        hessian_spectrum_layers=args.hessian_spectrum_layers,
        hessian_spectrum_bins=args.hessian_spectrum_bins,
        hessian_only=args.hessian_only,
        with_hessian=args.with_hessian,
        reuse_hessian_results=args.reuse_hessian_results,
        hessian_results_dir=args.hessian_results_dir,
        hessian_figures_dir=args.hessian_figures_dir,
        hessian_layers=args.hessian_layers,
        hessian_rank_threshold=args.hessian_rank_threshold,
        hessian_num_samples=args.hessian_num_samples,
        hessian_seed_base=args.hessian_seed_base,
        hessian_hvp_chunk_size=args.hessian_hvp_chunk_size,
    )


if __name__ == "__main__":
    raise SystemExit(main())
