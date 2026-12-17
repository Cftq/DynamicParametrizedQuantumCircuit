"""Magnitude-spectrum diagnostics from saved random-point Hessian eigenvalues.

Hessians can be indefinite. Both signs contribute through ``abs(lambda)``;
negative eigenvalues are never clipped to zero or discarded by sign. The
strict active-spectrum cutoff is ``abs(lambda) > threshold``. Log variance
uses natural logs; histogram bins use log10 magnitudes. Statistics use the
same per-sample weighting, empty-spectrum policy, and histogram normalization
as the QFIM diagnostics. Analysis requires NumPy only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.analysis.qfim.qfim_logdet import _positive_integer, _spectra_array
from common.analysis.qfim.qfim_spectrum import compute_qfim_spectrum_statistics, _plot_spectrum_outputs


def compute_hessian_spectrum_statistics(
    eigenvalues_by_layer, *, threshold, histogram_layers=None, bins=50,
):
    """Summarize signed spectra of shape (samples, parameters) by magnitude.

    Parameter counts may vary by depth. Empty active samples have NaN
    variance/minimum/density and are excluded from means and sample SDs.
    Singleton spectra have zero log variance. Summary SDs use ddof=1, and
    singleton summaries have SD=SEM=0. Histograms share bins across selected
    depths: one overlay averages unit-area sample histograms (mean +/- SD),
    and the other pools all active eigenvalues with equal eigenvalue weight.
    Scalar summaries always include every saved depth. Positive/negative
    active counts retain the sign information behind each magnitude summary.
    """
    if not eigenvalues_by_layer:
        raise ValueError("Saved random-point Hessian spectra are required.")
    signed = {}
    for layer, values in eigenvalues_by_layer.items():
        _positive_integer(layer, "Layer key")
        # Validate before taking abs: complex/bool spectra must not become
        # valid-looking real arrays, and signed integer minima must not wrap.
        signed[layer] = _spectra_array(values, layer)
    result = compute_qfim_spectrum_statistics(
        {layer: np.abs(values) for layer, values in signed.items()},
        threshold=threshold, histogram_layers=histogram_layers, bins=bins,
        empty_histogram_policy="exclude",
    )
    for key in list(result):
        if key.startswith("min_positive_"):
            result[key.replace("min_positive_", "min_abs_", 1)] = result.pop(key)
    cutoff = result["threshold"]
    result["positive_rank_by_layer"] = {
        layer: np.count_nonzero(values > cutoff, axis=1).astype(np.int64)
        for layer, values in signed.items()
    }
    result["negative_rank_by_layer"] = {
        layer: np.count_nonzero(values < -cutoff, axis=1).astype(np.int64)
        for layer, values in signed.items()
    }
    return result


def save_hessian_spectrum_outputs(result, *, output_dir, metadata=None):
    """Write four Hessian PDFs and auditable, pickle-free derived statistics.

    Files have no QFIM subsystem/keep suffix because the Hessian acts on the
    full cost parameter space. Source metadata is stored with ``source_``
    prefixes; pass ``metadata={"path": ...}`` to record the input archive.
    The NPZ records the absolute-value convention, strict cutoff, per-sample
    sign counts, sample statistics and all common-bin histogram data.
    """
    sample_keys = (
        "rank", "positive_rank", "negative_rank", "log_variance", "min_abs",
        "histogram_counts", "histogram_density",
    )
    arrays = {
        key: np.asarray(value) for key, value in result.items()
        if key not in {f"{metric}_by_layer" for metric in sample_keys}
    }
    arrays.update({
        "schema_version": np.asarray(1, dtype=np.int64),
        "absolute_eigenvalue_criterion": np.asarray("abs(lambda) > threshold (strict)"),
        "eigenvalue_transform": np.asarray("absolute value; retain both positive and negative Hessian eigenvalues"),
        "rank_definition": np.asarray("per sample: count(abs(lambda) > threshold); positive_rank counts lambda > threshold; negative_rank counts lambda < -threshold"),
        "log_variance_definition": np.asarray("per sample: var(log(abs(lambda)[abs(lambda) > threshold]), ddof=0)"),
        "log_variance_log_base": np.asarray("e"),
        "min_abs_definition": np.asarray("per sample: min(abs(lambda)[abs(lambda) > threshold])"),
        "summary_definition": np.asarray("mean/std(ddof=1)/SEM/min/max over finite sample metrics; singleton std=SEM=0"),
        "empty_spectrum_policy": np.asarray("undefined variance/minimum and sample histogram densities are NaN; exclude empty samples from summaries and histogram mean/SD; all-empty histogram mean/SD/normalization are NaN"),
        "histogram_log_base": np.asarray("10"),
        "histogram_definition": np.asarray("common log10(abs(lambda)) bins; normalize each nonempty sample histogram to unit area; equal-weight mean across samples per layer"),
        "histogram_counts_definition": np.asarray("sum counts across all saved samples per layer; used for the separate pooled histogram; do not weight the sample mean density"),
        "histogram_pooled_definition": np.asarray("pool abs(lambda) satisfying abs(lambda) > threshold across every saved sample per layer; common log10 bins; density = counts / total retained eigenvalues / bin width"),
        "histogram_pooled_normalization": np.asarray("divide pooled density by its maximum within each layer; no sample SD band; all-empty pooled density, peak and normalization are NaN"),
        "histogram_std_definition": np.asarray("sample standard deviation of per-sample densities, ddof=1; singleton SD=0; not SEM"),
        "histogram_std_ddof": np.asarray(1, dtype=np.int64),
        "histogram_normalization": np.asarray("divide mean and SD by the maximum mean density within each layer"),
        "histogram_band_definition": np.asarray("mean +/- SD divided by peak mean density; displayed lower band clipped at zero; upper band not capped at one"),
        "sample_source": np.asarray("saved random-point Hessian spectra; no Hessian or training recomputation"),
    })
    for metric in sample_keys:
        for layer, samples in result[f"{metric}_by_layer"].items():
            arrays[f"L{layer}_{metric}"] = samples
    for key, value in (metadata or {}).items():
        if not isinstance(key, str) or f"source_{key}" in arrays:
            raise ValueError(f"Invalid or reserved metadata key: {key!r}.")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"Metadata {key!r} must not require pickle storage.")
        arrays[f"source_{key}"] = array

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    statistics_path = output_dir / "hessian_spectrum_random_points.npz"
    np.savez_compressed(statistics_path, **arrays)
    figure_paths = _plot_spectrum_outputs(
        result, output_dir, prefix="hessian", suffix="random_points",
        minimum_metric="min_abs",
        variance_label=r"$\operatorname{Var}[\log|\lambda(H)|]$",
        minimum_label=r"$\min_{|\lambda|>\tau}|\lambda(H)|$",
        histogram_label=r"$\log_{10}|\lambda(H)|$",
        empty_message="No eigenvalue magnitudes above cutoff",
    )
    return {"figure_paths": figure_paths, "statistics_path": statistics_path}
