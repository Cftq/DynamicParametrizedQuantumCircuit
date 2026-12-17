"""Positive-spectrum diagnostics from saved random-point QFIM eigenvalues.

Only NumPy is needed for analysis. Each sample uses the strict existing
cutoff ``lambda > threshold``. Log variance uses the natural log and ddof=0;
minimum positive eigenvalue is also evaluated per sample. Layer summaries
average these sample statistics, excluding undefined (empty-spectrum) samples.
Histograms use common bins in log10 space and normalize each sample to unit
area before taking an equally weighted sample mean and sample SD. The QFIM
mean line is the probability density itself, so its integral remains one.
An empty trial makes this mean undefined unless exclusion is requested
explicitly (used by the Hessian diagnostics).
A separate histogram pools every retained eigenvalue across all samples at
each layer, using the same bins and normalization by its own peak density.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from common.analysis.qfim.qfim_logdet import _finite_scalar, _positive_integer, _spectra_array


def _sample_summary(samples):
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        return (np.nan,) * 5 + (0,)
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    return (
        float(np.mean(finite)), std, std / np.sqrt(finite.size),
        float(np.min(finite)), float(np.max(finite)), finite.size,
    )


def compute_qfim_spectrum_statistics(
    eigenvalues_by_layer, *, threshold, histogram_layers=None, bins=50,
    empty_histogram_policy="undefined",
):
    """Derive metrics without computing a QFIM or diagonalizing any matrix.

    Input arrays have shape (samples, parameters); parameter counts may vary
    by depth. Empty active spectra have NaN variance/minimum, and a single
    active eigenvalue has zero log variance. Summary standard deviations use
    ddof=1, SEM is std/sqrt(valid samples), and singleton summaries have SEM=0.
    Each histogram sample is normalized to unit area before averaging across
    all saved trials (R=100 with the default analysis configuration). Histogram
    SD uses ddof=1 (zero for a singleton), not SEM. Empty samples have zero
    counts and NaN densities: their layer mean/SD is undefined, since division
    by n=0 cannot define a probability density. The explicit policy "exclude"
    instead averages nonempty trials. All-empty layers have NaN means, SDs,
    and peaks. A separate pooled histogram sums all sample counts before
    density normalization;
    it weights eigenvalues equally and does not change the sample mean/SD.
    ``histogram_layers`` selects both overlays; scalar plots use all depths.
    """
    threshold = _finite_scalar(threshold, "threshold")
    if threshold <= 0.0:
        raise ValueError("threshold must be finite and positive.")
    bins = _positive_integer(bins, "bins")
    if empty_histogram_policy not in ("undefined", "exclude"):
        raise ValueError('empty_histogram_policy must be "undefined" or "exclude".')
    if not eigenvalues_by_layer:
        raise ValueError("Saved random-point QFIM spectra are required.")
    for layer in eigenvalues_by_layer:
        _positive_integer(layer, "Layer key")
    layers = np.asarray(sorted(eigenvalues_by_layer), dtype=np.int64)
    if histogram_layers is None:
        selected = layers.copy()
    else:
        try:
            selected = np.asarray([
                _positive_integer(layer, "histogram layer") for layer in histogram_layers
            ], dtype=np.int64)
        except TypeError as exc:
            raise ValueError("histogram_layers must be a sequence of positive integers.") from exc
        if not selected.size or np.unique(selected).size != selected.size:
            raise ValueError("histogram_layers must be nonempty and contain unique depths.")
        missing = sorted(set(selected) - set(layers))
        if missing:
            raise ValueError(f"Requested histogram layers are not saved: {missing}; available: {layers.tolist()}.")

    result = {
        "threshold": threshold,
        "layers": layers,
        "histogram_layers": selected,
        "histogram_bins": bins,
        "histogram_empty_policy": empty_histogram_policy,
        "rank_by_layer": {},
        "log_variance_by_layer": {},
        "min_positive_by_layer": {},
        "histogram_counts_by_layer": {},
        "histogram_density_by_layer": {},
    }
    sample_counts, parameter_counts = [], []
    summaries = {"log_variance": [], "min_positive": []}
    histogram_values = {}
    for layer in layers:
        layer = int(layer)
        values = _spectra_array(eigenvalues_by_layer[layer], layer)
        active = values > threshold
        rank = np.count_nonzero(active, axis=1).astype(np.int64)
        variances = np.full(values.shape[0], np.nan)
        minima = np.full(values.shape[0], np.nan)
        for index in np.flatnonzero(rank):
            positive = values[index, active[index]]
            variances[index] = np.var(np.log(positive), ddof=0)
            minima[index] = np.min(positive)
        result["rank_by_layer"][layer] = rank
        result["log_variance_by_layer"][layer] = variances
        result["min_positive_by_layer"][layer] = minima
        for metric, samples in (("log_variance", variances), ("min_positive", minima)):
            summaries[metric].append(_sample_summary(samples))
        sample_counts.append(values.shape[0])
        parameter_counts.append(values.shape[1])
        if layer in selected:
            histogram_values[layer] = [
                np.log10(row[mask]) for row, mask in zip(values, active)
            ]

    result["num_samples_by_layer"] = np.asarray(sample_counts, dtype=np.int64)
    result["num_parameters_by_layer"] = np.asarray(parameter_counts, dtype=np.int64)
    for metric, rows in summaries.items():
        for key, values in zip(("mean", "std", "sem", "min", "max", "num_valid"), np.asarray(rows).T):
            result[f"{metric}_{key}"] = values.astype(np.int64) if key == "num_valid" else values

    nonempty = [
        values for samples in histogram_values.values()
        for values in samples if values.size
    ]
    if nonempty:
        low = min(float(np.min(values)) for values in nonempty)
        high = max(float(np.max(values)) for values in nonempty)
        if low == high:
            low, high = low - 0.5, high + 0.5
        # Include the maximum observed value in a genuinely half-open bin.
        high = np.nextafter(high, np.inf)
    else:
        low = float(np.log10(threshold))
        high = low + 1.0
    edges = np.linspace(low, high, bins + 1)
    if np.any(np.diff(edges) <= 0.0):
        # Almost identical log values can otherwise give zero-width bins.
        center = (low + high) / 2.0
        edges = np.linspace(center - 0.5, center + 0.5, bins + 1)
    counts = np.zeros((selected.size, bins), dtype=np.int64)
    density = np.full(counts.shape, np.nan)
    density_std = np.full(counts.shape, np.nan)
    normalized = np.full(counts.shape, np.nan)
    normalized_std = np.full(counts.shape, np.nan)
    peaks = np.full(selected.size, np.nan)
    num_valid = np.zeros(selected.size, dtype=np.int64)
    pooled_density = np.full(counts.shape, np.nan)
    pooled_normalized = np.full(counts.shape, np.nan)
    pooled_peaks = np.full(selected.size, np.nan)
    pooled_num_eigenvalues = np.zeros(selected.size, dtype=np.int64)
    for index, layer in enumerate(selected):
        layer = int(layer)
        samples = histogram_values[layer]
        sample_counts = np.asarray([
            np.histogram(values, bins=edges)[0] for values in samples
        ], dtype=np.int64)
        active_counts = sample_counts.sum(axis=1)
        valid = active_counts > 0
        sample_density = np.full(sample_counts.shape, np.nan)
        sample_density[valid] = (
            sample_counts[valid] / active_counts[valid, None] / np.diff(edges)
        )
        result["histogram_counts_by_layer"][layer] = sample_counts
        result["histogram_density_by_layer"][layer] = sample_density
        counts[index] = sample_counts.sum(axis=0)
        pooled_num_eigenvalues[index] = counts[index].sum()
        if pooled_num_eigenvalues[index]:
            pooled_density[index] = (
                counts[index] / pooled_num_eigenvalues[index] / np.diff(edges)
            )
            pooled_peaks[index] = np.max(pooled_density[index])
            pooled_normalized[index] = pooled_density[index] / pooled_peaks[index]
        num_valid[index] = np.count_nonzero(valid)
        if num_valid[index] and (
            empty_histogram_policy == "exclude" or np.all(valid)
        ):
            density[index] = np.mean(sample_density[valid], axis=0)
            density_std[index] = (
                np.std(sample_density[valid], axis=0, ddof=1)
                if num_valid[index] > 1 else np.zeros(bins)
            )
            peaks[index] = np.max(density[index])
            normalized[index] = density[index] / peaks[index]
            normalized_std[index] = density_std[index] / peaks[index]
    result.update(
        histogram_bin_edges=edges, histogram_counts=counts,
        histogram_density=density, histogram_normalized=normalized,
        histogram_density_std=density_std,
        histogram_normalized_std=normalized_std,
        histogram_peak_density=peaks, histogram_num_valid=num_valid,
        histogram_pooled_density=pooled_density,
        histogram_pooled_normalized=pooled_normalized,
        histogram_pooled_peak_density=pooled_peaks,
        histogram_pooled_num_eigenvalues=pooled_num_eigenvalues,
    )
    return result


def save_qfim_spectrum_outputs(
    result, output_dir, *, keep_key, title=None, source_path=None, metadata=None,
):
    """Write four PDFs and reproducible, pickle-free derived statistics.

    The input archives are never modified. Source metadata is prefixed with
    ``source_``; per-sample values and histogram bin edges/counts/densities are
    saved alongside the layer summaries, means and SDs. Undefined values
    remain NaN. The plotted mean is a density in log10 space, without peak
    normalization or SD shading. SDs are retained in the statistics archive.
    The mean integrates to one whenever all trials have nonempty active spectra.
    The separate pooled histogram includes all samples, has no SD band, and
    is normalized by its own peak; both histogram figures use the same bins.
    """
    if not isinstance(keep_key, str) or not re.fullmatch(r"[A-Za-z0-9_]+", keep_key):
        raise ValueError("keep_key must contain only letters, digits, and underscores.")
    sample_keys = (
        "rank", "log_variance", "min_positive", "histogram_counts",
        "histogram_density",
    )
    arrays = {
        key: np.asarray(value) for key, value in result.items()
        if key not in {f"{metric}_by_layer" for metric in sample_keys}
    }
    arrays.update({
        "schema_version": np.asarray(4, dtype=np.int64),
        "keep_key": np.asarray(keep_key),
        "positive_eigenvalue_criterion": np.asarray("lambda > threshold (strict)"),
        "log_variance_definition": np.asarray("per sample: var(log(lambda[lambda > threshold]), ddof=0)"),
        "log_variance_log_base": np.asarray("e"),
        "min_positive_definition": np.asarray("per sample: min(lambda[lambda > threshold])"),
        "summary_definition": np.asarray("mean/std(ddof=1)/SEM/min/max over finite sample metrics; singleton std=SEM=0"),
        "empty_spectrum_policy": np.asarray("undefined variance/minimum and sample histogram densities are NaN; scalar summaries exclude empty samples; histogram mean/SD follow histogram_empty_policy (default: undefined if any trial is empty)"),
        "histogram_log_base": np.asarray("10"),
        "histogram_definition": np.asarray("common half-open log10 bins; P_l,r(x_j) = n_l,r,j / (n_l,r * bin_width); mean density = sum_r P_l,r / R over all saved trials per layer (default R=100); n_l,r=0 is undefined"),
        "histogram_bin_convention": np.asarray("[b_j, b_j+1); final edge strictly exceeds the largest retained log10 eigenvalue"),
        "histogram_counts_definition": np.asarray("sum counts across all saved samples per layer; used for the separate pooled histogram; do not weight the sample mean density"),
        "histogram_pooled_definition": np.asarray("pool all eigenvalues satisfying lambda > threshold across every saved sample per layer; common log10 bins; density = counts / total retained eigenvalues / bin width"),
        "histogram_pooled_normalization": np.asarray("divide pooled density by its maximum within each layer; no sample SD band; all-empty pooled density, peak and normalization are NaN"),
        "histogram_std_definition": np.asarray("sample standard deviation of per-sample densities, ddof=1; singleton SD=0; not SEM"),
        "histogram_std_ddof": np.asarray(1, dtype=np.int64),
        "histogram_normalization": np.asarray("per-trial unit area; plotted mean density integrates to one; no peak division"),
        "histogram_peak_normalization_definition": np.asarray("legacy histogram_normalized and histogram_normalized_std arrays divide mean and SD by peak mean density; not used by the QFIM mean-density figure"),
        "histogram_band_definition": np.asarray("no SD band displayed; mean density only; sample SD retained in histogram_density_std"),
        "sample_source": np.asarray("saved random-point QFIM spectra; no QFIM or training recomputation"),
    })
    if title is not None:
        arrays["title"] = np.asarray(title)
    if source_path is not None:
        arrays["source_path"] = np.asarray(str(source_path))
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
    basename = f"qfim_spectrum_random_points_{keep_key}"
    statistics_path = output_dir / f"{basename}.npz"
    np.savez_compressed(statistics_path, **arrays)
    figure_paths = _plot_spectrum_outputs(
        result, output_dir, prefix="qfim", suffix=f"random_points_{keep_key}",
        minimum_metric="min_positive",
        variance_label=r"$\operatorname{Var}[\log\lambda^{+}]$",
        minimum_label=r"$\lambda_{\min}^{+}(F)$",
        histogram_label=r"$\log_{10}\lambda$", title=title,
        pooled_histogram_label=r"$x=\log_{10}\lambda$",
        histogram_probability_density=True,
        histogram_show_std=False,
    )
    return {"figure_paths": figure_paths, "statistics_path": statistics_path}


def spectrum_layer_colors(layers):
    """Map the ordered spectrum depths to their histogram and scatter colors."""
    from matplotlib import colormaps

    cmap = colormaps["viridis"]
    return {
        layer: cmap(0.05 + 0.85 * index / max(1, len(layers) - 1))
        for index, layer in enumerate(layers)
    }


def _plot_spectrum_outputs(
    result, output_dir, *, prefix, suffix, minimum_metric, variance_label,
    minimum_label, histogram_label, title=None,
    pooled_histogram_label=None,
    empty_message="No eigenvalues above cutoff",
    histogram_probability_density=False,
    histogram_show_std=True,
):
    """Draw the shared QFIM/Hessian summaries without changing their data."""
    from common.plot import new_fig_ax, save_fig

    figure_paths = {}
    layers = result["layers"]
    tick_indices = np.unique(np.linspace(0, len(layers) - 1, min(len(layers), 7)).round().astype(int))
    for metric, ylabel in (
        ("log_variance", variance_label),
        (minimum_metric, minimum_label),
    ):
        fig, ax = new_fig_ax(outside_legend=True, legend_space_frac=0.30)
        if metric == minimum_metric:
            ax.set_yscale("log")
        if np.any(np.isfinite(result[f"{metric}_mean"])):
            ax.errorbar(
                layers, result[f"{metric}_mean"], yerr=result[f"{metric}_sem"],
                fmt="o-", capsize=2.5, color="C0", label=r"Mean $\pm$ SEM",
            )
            ax.plot(layers, result[f"{metric}_min"], "v--", color="C1", label="Minimum")
            ax.plot(layers, result[f"{metric}_max"], "^--", color="C2", label="Maximum")
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
        else:
            ax.text(0.5, 0.5, "Undefined: " + empty_message.lower(), ha="center", va="center", transform=ax.transAxes)
        if metric == "log_variance":
            ax.set_ylim(bottom=0.0)
        ax.set_xlabel(r"Number of layers $l$")
        ax.set_ylabel(ylabel)
        ax.set_xticks(layers[tick_indices])
        if title is not None:
            ax.set_title(title)
        figure_paths[metric] = output_dir / f"{prefix}_{metric}_{suffix}.pdf"
        save_fig(fig, ax, str(figure_paths[metric]), outside_legend=True, legend_space_frac=0.30)

    layer_symbol = "L" if prefix == "qfim" else "l"
    layer_colors = spectrum_layer_colors(result["histogram_layers"])
    histogram_outside_legend = prefix != "qfim"
    histogram_legend_anchor = (1.02, 1.0) if histogram_outside_legend else None
    fig, ax = new_fig_ax(outside_legend=histogram_outside_legend, legend_space_frac=0.25)
    # Leave enough vertical room for every selected-depth legend entry.
    if len(result["histogram_layers"]) > 8:
        fig.set_size_inches(fig.get_figwidth(), max(fig.get_figheight(), 0.27 * len(result["histogram_layers"]) + 0.9))
    density_key = "histogram_density" if histogram_probability_density else "histogram_normalized"
    spread_key = "histogram_density_std" if histogram_probability_density else "histogram_normalized_std"
    for index, layer in enumerate(result["histogram_layers"]):
        layer_label = rf"${layer_symbol}={layer}$"
        mean_density = result[density_key][index]
        color = layer_colors[layer]
        if np.any(np.isfinite(mean_density)):
            if histogram_show_std:
                spread = result[spread_key][index]
                lower = np.maximum(mean_density - spread, 0.0)
                upper = mean_density + spread
                ax.fill_between(
                    result["histogram_bin_edges"], np.r_[lower, lower[-1]],
                    np.r_[upper, upper[-1]], step="post", color=color,
                    alpha=0.15, linewidth=0.0, zorder=1,
                )
            ax.stairs(mean_density, result["histogram_bin_edges"], label=layer_label, baseline=None, color=color, zorder=3)
        else:
            status = "undefined" if histogram_probability_density else "empty"
            ax.plot([], [], label=f"{layer_label} ({status})", color=color)
    if not np.any(np.isfinite(result[density_key])):
        message = "Undefined: a trial has no eigenvalues above cutoff" if histogram_probability_density else empty_message
        ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(histogram_label)
    ax.set_ylabel(
        "Mean probability density" if histogram_probability_density
        else r"$\overline{P}_l(x) / \overline{P}_{\max}(l)$"
    )
    band_upper = result[density_key]
    if histogram_show_std:
        band_upper = band_upper + result[spread_key]
    finite_upper = band_upper[np.isfinite(band_upper)]
    upper_limit = float(np.max(finite_upper)) if finite_upper.size else 1.0
    if not histogram_probability_density:
        upper_limit = max(1.0, upper_limit)
    ax.set_ylim(0.0, 1.05 * upper_limit)
    ax.set_xlim(result["histogram_bin_edges"][[0, -1]])
    ax.legend(
        loc="upper left", bbox_to_anchor=histogram_legend_anchor,
        title=r"Mean $\pm$ SD" if histogram_outside_legend else None,
    )
    if title is not None:
        ax.set_title(title)
    figure_paths["histogram"] = output_dir / f"{prefix}_log10_histogram_{suffix}.pdf"
    save_fig(fig, ax, str(figure_paths["histogram"]), outside_legend=histogram_outside_legend, legend_space_frac=0.25)

    fig, ax = new_fig_ax(outside_legend=histogram_outside_legend, legend_space_frac=0.25)
    if len(result["histogram_layers"]) > 8:
        fig.set_size_inches(fig.get_figwidth(), max(fig.get_figheight(), 0.27 * len(result["histogram_layers"]) + 0.9))
    for index, layer in enumerate(result["histogram_layers"]):
        layer_label = rf"${layer_symbol}={layer}$"
        normalized = result["histogram_pooled_normalized"][index]
        color = layer_colors[layer]
        if np.any(np.isfinite(normalized)):
            ax.stairs(normalized, result["histogram_bin_edges"], label=layer_label, baseline=None, color=color)
        else:
            ax.plot([], [], label=f"{layer_label} (empty)", color=color)
    if not np.any(np.isfinite(result["histogram_pooled_normalized"])):
        ax.text(0.5, 0.5, empty_message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(histogram_label if pooled_histogram_label is None else pooled_histogram_label)
    ax.set_ylabel(r"$P_l(x) / P_{\max}(l)$")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(result["histogram_bin_edges"][[0, -1]])
    ax.legend(
        loc="upper left", bbox_to_anchor=histogram_legend_anchor,
        title="All samples pooled" if histogram_outside_legend else None,
    )
    if title is not None:
        ax.set_title(title)
    figure_paths["histogram_pooled"] = output_dir / f"{prefix}_log10_histogram_pooled_{suffix}.pdf"
    save_fig(fig, ax, str(figure_paths["histogram_pooled"]), outside_legend=histogram_outside_legend, legend_space_frac=0.25)
    return figure_paths
