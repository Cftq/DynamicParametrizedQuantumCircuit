"""Compact, threshold-independent Hessian data needed by every plot.

Keep the signed spectrum and three entrywise sums per point. Full matrices
and duplicate parameter samples are unnecessary for the existing analyses.
"""

from __future__ import annotations

import numpy as np


MATRIX_STATISTIC_NAMES = (
    "diagonal_square_sum", "curvature_square_sum", "abs_entry_sum",
)


def summarize_hessian_matrices(matrices):
    """Reduce one matrix or a sample batch without retaining a matrix copy."""
    values = np.asarray(matrices, dtype=np.float64)
    return {
        "diagonal_square_sum": np.sum(
            np.square(np.diagonal(values, axis1=-2, axis2=-1)), axis=-1,
        ),
        "curvature_square_sum": np.sum(np.square(values), axis=(-2, -1)),
        "abs_entry_sum": np.sum(np.abs(values), axis=(-2, -1)),
    }


def load_compact_hessian_layer(archive, layer, num_samples, dimension):
    """Validate one layer's signed spectrum and entrywise sufficient data."""
    arrays = {}
    for name, shape in (
        ("eigvals", (num_samples, dimension)),
        *((name, (num_samples,)) for name in MATRIX_STATISTIC_NAMES),
    ):
        key = f"L{layer}_{name}"
        if key not in archive:
            raise KeyError(f"Compact Hessian archive is missing: {key}.")
        value = np.asarray(archive[key])
        if (
            value.shape != shape or not np.issubdtype(value.dtype, np.number)
            or np.iscomplexobj(value) or not np.all(np.isfinite(value))
            or (name != "eigvals" and np.any(value < 0.0))
        ):
            raise ValueError(f"Invalid compact Hessian array {key}; expected finite real shape {shape}.")
        arrays[name] = value.astype(np.float64, copy=False)
    eigenvalues = arrays.pop("eigvals")
    return eigenvalues, arrays


def rank_and_condition(eigenvalues, threshold):
    """Derive threshold-dependent summaries from the full signed spectrum."""
    absolute = np.abs(eigenvalues)
    active = absolute >= threshold
    ranks = np.count_nonzero(active, axis=1)
    largest = np.max(np.where(active, absolute, 0.0), axis=1)
    smallest = np.min(np.where(active, absolute, np.inf), axis=1)
    conditions = np.full(len(eigenvalues), np.nan)
    np.divide(largest, smallest, out=conditions, where=ranks > 0)
    return ranks, conditions
