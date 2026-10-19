"""Lightweight shared options for reduced-state SLD-QNG depth/trial sweeps."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from common import config_overparam as cfg
from common.runtime.qng_selection import resolve_qng_selection


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _finite_float(value: str, *, positive: bool) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or (parsed <= 0 if positive else parsed < 0):
        requirement = "positive" if positive else "nonnegative"
        raise argparse.ArgumentTypeError(f"value must be finite and {requirement}")
    return parsed


def _positive_float(value: str) -> float:
    return _finite_float(value, positive=True)


def _nonnegative_float(value: str) -> float:
    return _finite_float(value, positive=False)


def add_qng_arguments(parser) -> None:
    """Add only QNG-specific options, without importing a numerical backend."""
    group = parser.add_argument_group("multi-depth/multi-trial reduced-state SLD-QNG")
    group.add_argument(
        "--layers", type=_positive_int, nargs="+", default=None, metavar="L",
        help=("Circuit depths for QNG; 60L parameters per depth. Defaults to "
              "QNG_LAYERS or the shared layer schedule."),
    )
    group.add_argument(
        "--steps", type=_positive_int, default=str(cfg.QNG_STEPS),
        help="Number of QNG updates (default: %(default)s).",
    )
    group.add_argument(
        "--learning-rate", type=_positive_float, default=str(cfg.QNG_LEARNING_RATE),
        help="Fixed QNG learning rate eta > 0 (default: %(default)s).",
    )
    group.add_argument(
        "--regularization", type=_positive_float, default=str(cfg.QNG_REGULARIZATION),
        help="Fixed diagonal shift lambda > 0 in F + lambda I (default: %(default)s).",
    )
    group.add_argument(
        "--tau-rho", type=_nonnegative_float, default=str(cfg.QNG_TAU_RHO),
        help="Include pairs only when p_a + p_b > tau_rho (default: %(default)s).",
    )
    group.add_argument(
        "--negative-eigenvalue-tolerance", type=_nonnegative_float,
        default=str(cfg.QNG_NEGATIVE_EIGENVALUE_TOLERANCE),
        help="Largest permitted roundoff-sized negative rho eigenvalue (default: %(default)s).",
    )
    group.add_argument(
        "--jvp-chunk", type=_positive_int, default=str(cfg.QNG_JVP_CHUNK),
        help="State derivatives evaluated per JVP chunk (default: %(default)s).",
    )
    trials = group.add_mutually_exclusive_group()
    trials.add_argument(
        "--num-runs", type=_positive_int, default=None, metavar="N",
        help="Run trials 1..N at every depth (default: configured QNG trials or NUM_RUNS).",
    )
    trials.add_argument(
        "--trial-id", type=_positive_int, default=None, metavar="ID",
        help="Run one trial ID from the shared parameter bank at every selected depth.",
    )
    trials.add_argument(
        "--trial-ids", type=_positive_int, nargs="+", default=None, metavar="ID",
        help="Run these distinct trial IDs at every selected depth.",
    )
    group.add_argument(
        "--output", type=Path, default=None,
        help=("QNG NPZ path: one trial's archive for a singleton selection, or "
              "a sweep summary with a sibling <stem>_trials directory. Defaults to "
              "the circuit's numerical_results/qng directory."),
    )


def finalize_qng_arguments(parser, args):
    """Validate QNG selections before routing or initializing a backend."""
    try:
        args.layers, args.trial_ids = resolve_qng_selection(
            args.layers, num_runs=args.num_runs, trial_id=args.trial_id,
            trial_ids=args.trial_ids,
        )
    except ValueError as exc:
        parser.error(str(exc))
    # Use one canonical selector so forwarding never creates conflicting flags.
    args.num_runs = None
    args.trial_id = None
    return args


_QNG_ARGUMENTS = (
    "layers", "steps", "learning_rate", "regularization", "tau_rho",
    "negative_eigenvalue_tolerance", "jvp_chunk", "num_runs", "trial_id",
    "trial_ids", "output",
)


def qng_stage_kwargs(args) -> dict:
    """Return QNG-specific keyword arguments; shared stage options stay separate."""
    return {name: getattr(args, name) for name in _QNG_ARGUMENTS}


def qng_subprocess_arguments(args) -> list[str]:
    """Serialize the same QNG settings for an independently launched stage."""
    command = []
    for name, value in qng_stage_kwargs(args).items():
        if value is not None:
            command.append("--" + name.replace("_", "-"))
            if name in ("layers", "trial_ids") and isinstance(value, (list, tuple)):
                command.extend(str(item) for item in value)
            else:
                command.append(str(value))
    return command
