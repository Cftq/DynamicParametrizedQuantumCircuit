#!/usr/bin/env python
# coding: utf-8
"""Compute reset-DPQC energy Hessians without VQE or QFIM execution.

This entry point uses the reset-specific Hessian runtime. It saves signed
matrices and parameters from the shared parameter bank under
figs/dpqc_reset/u3_cartan/h_<h>/numerical_results/hessian by default. Neither trained
parameters nor a VQE archive are required. Plot these saved matrices with
DPQC_overparam_reset_visualize.py --hessian-only --reuse-hessian-results.

    python src/dpqc/DPQC_overparam_reset_hessian.py --h-param 0.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

import dpqc_reset_model as _model
from common.runtime.dpqc_backend import (
    add_device_argument, configure_jax_backend, initialize_jax_backend,
    resolve_stage_device,
)
from common.runtime.dpqc_wsl import maybe_relaunch_in_wsl
from common.runtime.shared_parameters import add_parameter_arguments


def run_hessian(
    *, h_param=None, device=None, output_dir=None, layers=None,
    num_samples=None, hvp_chunk_size=None,
    parameter_seed=None, parameter_bank_dir=None,
) -> int:
    """Evaluate the shared bank points using the reset-specific runtime."""
    configure_jax_backend(resolve_stage_device(device, "hessian"))
    import dpqc_reset_hessian_runtime as runtime
    initialize_jax_backend()

    default_h, _ = _model._default_config_values()
    runtime.run_hessian_analysis(
        h_param=default_h if h_param is None else h_param,
        output_dir=output_dir,
        layers=layers,
        num_samples=runtime.DEFAULT_NUM_SAMPLES if num_samples is None else num_samples,
        hvp_chunk_size=(
            runtime.DEFAULT_HVP_CHUNK_SIZE if hvp_chunk_size is None else hvp_chunk_size
        ),
        parameter_seed=parameter_seed,
        parameter_bank_dir=parameter_bank_dir,
    )
    return 0


def main(argv=None) -> int:
    default_h, _ = _model._default_config_values()
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_argument(parser)
    parser.add_argument("--h-param", type=_model._finite_float, default=default_h)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--layers", default=None, help="Comma-separated positive layers.")
    parser.add_argument("--num-samples", type=_model._positive_int, default=None)
    add_parameter_arguments(parser)
    parser.add_argument("--hvp-chunk-size", type=_model._positive_int, default=None)
    args = parser.parse_args(argv)
    args.device = resolve_stage_device(args.device, "hessian")
    wsl_returncode = maybe_relaunch_in_wsl(
        __file__, sys.argv[1:] if argv is None else argv, args.device,
    )
    if wsl_returncode is not None:
        return wsl_returncode
    configure_jax_backend(args.device)
    if args.layers is not None:
        # Use the same validation as the numerical runtime, after backend routing.
        import dpqc_reset_hessian_runtime as runtime
        layers = runtime._parse_layer_list(args.layers)
    else:
        layers = None
    return run_hessian(
        h_param=args.h_param, device=args.device, output_dir=args.output_dir,
        layers=layers, num_samples=args.num_samples, hvp_chunk_size=args.hvp_chunk_size,
        parameter_seed=args.parameter_seed, parameter_bank_dir=args.parameter_bank_dir,
    )



if __name__ == "__main__":
    raise SystemExit(main())
