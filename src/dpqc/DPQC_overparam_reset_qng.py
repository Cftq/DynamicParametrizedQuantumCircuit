#!/usr/bin/env python
# coding: utf-8
"""Optimize reset-DPQC depths and trials with the output-system SLD-QFIM.

    python src/dpqc/DPQC_overparam_reset_qng.py --layers 1 2 --num-runs 3 --steps 100

The output is the nonselective density matrix on q0, q1, q2, q3. Numerical
dependencies are loaded only after argument parsing and device selection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

import dpqc_reset_model as _model
from common.runtime import dpqc_backend, dpqc_wsl
from common.runtime.qng_cli import (
    add_qng_arguments, finalize_qng_arguments, qng_stage_kwargs,
)
from common.runtime.shared_parameters import add_parameter_arguments


def run_reset_qng_stage(**kwargs) -> Path:
    """Save each selected QNG trial and return its archive or the sweep summary."""
    from common.runtime.qng_stage import run_qng_stage

    return run_qng_stage("reset", **kwargs)


def main(argv=None) -> int:
    default_h, _ = _model._default_config_values()
    parser = argparse.ArgumentParser(description=__doc__)
    dpqc_backend.add_device_argument(parser)
    add_parameter_arguments(parser)
    parser.add_argument("--h-param", type=_model._finite_float, default=default_h)
    add_qng_arguments(parser)
    args = parser.parse_args(argv)
    finalize_qng_arguments(parser, args)
    args.device = dpqc_backend.resolve_stage_device(args.device, "qng")
    routed_status = dpqc_wsl.maybe_relaunch_in_wsl(__file__, argv, args.device)
    if routed_status is not None:
        return routed_status
    archive_path = run_reset_qng_stage(
        h_param=args.h_param,
        device=args.device,
        parameter_seed=args.parameter_seed,
        parameter_bank_dir=args.parameter_bank_dir,
        **qng_stage_kwargs(args),
    )
    print(f"Saved reset-DPQC QNG results to: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
