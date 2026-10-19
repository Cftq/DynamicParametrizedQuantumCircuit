#!/usr/bin/env python
# coding: utf-8
"""Optimize Unitary-PQC depths and trials with the output-system SLD-QFIM.

    python src/unitary_pqc/unitary_pqc_overparam_qng.py --layers 1 2 --num-runs 3 --steps 100

The metric uses the density matrix reduced to q0, q1, q2, q3. Importing this
entry point does not initialize numerical dependencies or run optimization.
"""

from __future__ import annotations

from pathlib import Path


def run_unitary_pqc_qng_stage(**kwargs) -> Path:
    """Save each selected QNG trial and return its archive or the sweep summary."""
    if __package__:
        from . import unitary_pqc_overparam_cli  # noqa: F401
    else:
        import unitary_pqc_overparam_cli  # noqa: F401
    from common.runtime.qng_stage import run_qng_stage

    return run_qng_stage("unitary", **kwargs)


def main(argv=None) -> int:
    if __package__:
        from . import unitary_pqc_overparam_cli as _cli
    else:
        import unitary_pqc_overparam_cli as _cli
    from common.runtime.qng_cli import qng_stage_kwargs

    args = _cli.parse_stage_args("qng", argv)
    routed_status = _cli.maybe_relaunch_stage_in_wsl("qng", args, __file__, argv)
    if routed_status is not None:
        return routed_status
    archive_path = run_unitary_pqc_qng_stage(
        h_param=args.h_param,
        device=args.device,
        parameter_seed=args.parameter_seed,
        parameter_bank_dir=args.parameter_bank_dir,
        **qng_stage_kwargs(args),
    )
    print(f"Saved Unitary-PQC QNG results to: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
