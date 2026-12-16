"""Trial-aware rank plots from saved optimization-path samples.

Numerical helpers require only NumPy. Checkpoints from one optimization run
are dependent observations: the pooled SEM is therefore computed from each
run's mean over saved checkpoints, rather than from flattened checkpoints.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


DEFAULT_THRESHOLD = 1e-12


def _metric_and_threshold(metric, threshold):
    if metric not in ("qfim", "hessian"):
        raise ValueError("metric must be 'qfim' or 'hessian'.")
    value = np.asarray(threshold)
    if (
        value.ndim != 0 or not np.issubdtype(value.dtype, np.number)
        or np.iscomplexobj(value) or not np.isfinite(value) or value <= 0
    ):
        raise ValueError("threshold must be a finite positive real scalar.")
    return metric, float(value)


def _finite_real_array(values, *, name, ndim):
    values = np.asarray(values)
    if (
        values.ndim != ndim or 0 in values.shape
        or not np.issubdtype(values.dtype, np.number)
        or np.iscomplexobj(values) or not np.all(np.isfinite(values))
    ):
        raise ValueError(f"{name} must be a nonempty finite real {ndim}D array.")
    with np.errstate(over="ignore"):
        values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must have finite float64 values.")
    return values


def ranks_from_eigenvalues(
    eigenvalues, *, metric="qfim", threshold=DEFAULT_THRESHOLD,
):
    """Return integer ranks for a ``(runs, checkpoints, eigenvalues)`` array.

    QFIM counts ``lambda >= threshold``. Hessian counts
    ``abs(lambda) >= threshold``, so both curvature signs contribute. The
    positive absolute cutoff is inclusive; no relative cutoff is introduced.
    """
    metric, threshold = _metric_and_threshold(metric, threshold)
    values = _finite_real_array(eigenvalues, name="eigenvalues", ndim=3)
    if metric == "hessian":
        values = np.abs(values)
    return np.count_nonzero(values >= threshold, axis=-1).astype(np.int64)


def summarize_ranks(rank_by_layer, sample_iters):
    """Summarize ranks without treating checkpoints as independent trials.

    Each layer must contain ``(runs, checkpoints)`` nonnegative integer ranks.
    ``time_mean/time_sem`` have shape ``(layers, checkpoints)`` and summarize
    independent runs at each checkpoint. ``mean/std/sem`` summarize the run
    means over checkpoints. ``min/max`` include all sampled ranks. All saved
    checkpoints receive equal weight; this is not a continuous-time average.
    """
    if not rank_by_layer:
        raise ValueError("rank_by_layer must not be empty.")
    if any(
        isinstance(layer, (bool, np.bool_))
        or not isinstance(layer, (int, np.integer)) or layer < 1
        for layer in rank_by_layer
    ):
        raise ValueError("Layer keys must be positive integers.")
    checkpoints = _finite_real_array(sample_iters, name="sample_iters", ndim=1)
    if (
        np.any(checkpoints < 0) or np.any(checkpoints != np.floor(checkpoints))
        or np.any(np.diff(checkpoints) <= 0)
        or np.any(checkpoints >= np.iinfo(np.int64).max)
    ):
        raise ValueError("sample_iters must be increasing nonnegative integers.")
    checkpoints = checkpoints.astype(np.int64)
    layers = np.asarray(sorted(rank_by_layer), dtype=np.int64)
    ranks_by_layer, run_mean_by_layer = {}, {}
    time_means, time_sems, time_mins, time_maxes = [], [], [], []
    means, stds, sems, minima, maxima, counts = [], [], [], [], [], []
    for layer in layers:
        ranks = _finite_real_array(
            rank_by_layer[int(layer)], name=f"L{layer} ranks", ndim=2,
        )
        if (
            ranks.shape[1] != checkpoints.size or np.any(ranks < 0)
            or np.any(ranks != np.floor(ranks))
            or np.any(ranks >= np.iinfo(np.int64).max)
        ):
            raise ValueError(
                f"L{layer} ranks must be nonnegative integers with one column "
                "for every sample_iters entry."
            )
        ranks = ranks.astype(np.int64)
        runs = ranks.shape[0]
        run_means = ranks.mean(axis=1)
        std = float(run_means.std(ddof=1)) if runs > 1 else 0.0
        time_sem = (
            ranks.std(axis=0, ddof=1) / math.sqrt(runs)
            if runs > 1 else np.zeros(checkpoints.size, dtype=np.float64)
        )
        ranks_by_layer[int(layer)] = ranks
        run_mean_by_layer[int(layer)] = run_means
        time_means.append(ranks.mean(axis=0))
        time_sems.append(time_sem)
        time_mins.append(ranks.min(axis=0))
        time_maxes.append(ranks.max(axis=0))
        means.append(run_means.mean())
        stds.append(std)
        sems.append(std / math.sqrt(runs))
        minima.append(ranks.min())
        maxima.append(ranks.max())
        counts.append(runs)
    return {
        "layers": layers,
        "sample_iters": checkpoints,
        "rank_by_layer": ranks_by_layer,
        "run_mean_by_layer": run_mean_by_layer,
        "num_runs": np.asarray(counts, dtype=np.int64),
        "time_mean": np.asarray(time_means),
        "time_sem": np.asarray(time_sems),
        "time_min": np.asarray(time_mins, dtype=np.int64),
        "time_max": np.asarray(time_maxes, dtype=np.int64),
        "mean": np.asarray(means),
        "std": np.asarray(stds),
        "sem": np.asarray(sems),
        "min": np.asarray(minima, dtype=np.int64),
        "max": np.asarray(maxima, dtype=np.int64),
    }


def _threshold_tex(threshold):
    exponent = int(math.floor(math.log10(threshold)))
    power = 10.0 ** exponent
    if power > 0 and math.isclose(threshold / power, 1.0, rel_tol=1e-12):
        return rf"10^{{{exponent}}}"
    return f"{threshold:g}"


def write_rank_outputs(
    rank_by_layer, sample_iters, output_dir, *, metric="qfim",
    threshold=DEFAULT_THRESHOLD, family, h_param, metadata=None,
):
    """Save checkpoint and pooled rank PDFs with companion statistics NPZs.

    The QFIM filename explicitly identifies reduced ``keep0123``. Raw input
    spectra are never changed or recomputed. ``metadata`` values are preserved
    in both NPZs with a ``source_`` prefix and must not require pickle storage.
    Returns four paths keyed by checkpoint/pooled and figure/statistics.
    """
    metric, threshold = _metric_and_threshold(metric, threshold)
    if not isinstance(family, str) or not family.strip():
        raise ValueError("family must be a nonempty string.")
    h_array = np.asarray(h_param)
    if (
        h_array.ndim != 0 or not np.issubdtype(h_array.dtype, np.number)
        or np.iscomplexobj(h_array) or not np.isfinite(h_array)
    ):
        raise ValueError("h_param must be a finite real scalar.")
    result = summarize_ranks(rank_by_layer, sample_iters)
    has_early_stops = bool((metadata or {}).get("has_early_stops", False))
    arrays = {
        key: np.asarray(value) for key, value in result.items()
        if key not in ("rank_by_layer", "run_mean_by_layer")
    }
    arrays.update({
        "schema_version": np.asarray(1, dtype=np.int64),
        "analysis_kind": np.asarray("optimization_path"),
        "metric": np.asarray(metric),
        "family": np.asarray(family),
        "h_param": np.asarray(float(h_array)),
        "threshold": np.asarray(threshold),
        "rank_criterion": np.asarray(
            "eigenvalue >= threshold (inclusive)" if metric == "qfim"
            else "abs(eigenvalue) >= threshold (inclusive)"
        ),
        "checkpoint_semantics": np.asarray(
            "nominal sample_iters grid; checkpoints after stopping repeat the terminal state"
            if has_early_stops else
            "sample_iters are actual saved optimization checkpoints; "
            "no interpolation or relabeling"
        ),
        "time_sem_definition": np.asarray(
            "sample standard deviation across independent trials at each "
            "checkpoint, ddof=1, divided by sqrt(number of trials)"
        ),
        "pooled_mean_definition": np.asarray(
            "mean across trials of each trial's equally weighted mean over "
            "saved checkpoints; not an average over all optimization steps"
        ),
        "pooled_sem_definition": np.asarray(
            "sample standard deviation of trial checkpoint means, ddof=1, "
            "divided by sqrt(number of trials); checkpoints are dependent"
        ),
        "extrema_definition": np.asarray(
            "minimum/maximum over all trials and saved checkpoints at each layer"
        ),
        "singleton_sem_convention": np.asarray("SEM is zero for one trial"),
    })
    if metric == "qfim":
        arrays["keep_key"] = np.asarray("keep0123")
        arrays["keep_wires"] = np.asarray([0, 1, 2, 3], dtype=np.int64)
    for layer in result["layers"]:
        arrays[f"L{layer}_rank"] = result["rank_by_layer"][int(layer)]
        arrays[f"L{layer}_run_mean"] = result["run_mean_by_layer"][int(layer)]
    for key, value in (metadata or {}).items():
        if not isinstance(key, str) or not key:
            raise ValueError("Metadata keys must be nonempty strings.")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"Metadata {key!r} must not require pickle storage.")
        arrays[f"source_{key}"] = array

    from common.plot import new_fig_ax, save_fig
    import matplotlib
    from matplotlib.ticker import MaxNLocator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_keep0123" if metric == "qfim" else ""
    checkpoint_stem = f"{metric}_rank_optimization_path_by_layer{suffix}"
    pooled_stem = f"{metric}_rank_mean_sem_min_max_optimization_path_by_layer{suffix}"
    paths = {
        "checkpoint_figure_path": output_dir / f"{checkpoint_stem}.pdf",
        "checkpoint_statistics_path": output_dir / f"{checkpoint_stem}.npz",
        "pooled_figure_path": output_dir / f"{pooled_stem}.pdf",
        "pooled_statistics_path": output_dir / f"{pooled_stem}.npz",
    }
    for kind in ("checkpoint", "pooled"):
        np.savez_compressed(
            paths[f"{kind}_statistics_path"], **arrays,
            displayed_summary=np.asarray(kind),
        )
    layers = result["layers"]
    metric_label = "QFIM" if metric == "qfim" else "Hessian"
    symbol = r"\lambda_i" if metric == "qfim" else r"|\lambda_i|"
    ylabel = rf"{metric_label} rank (${symbol}\geq {_threshold_tex(threshold)}$)"

    def style_axis(ax):
        ax.set_xlabel("Number of Layers" + (
            "\nStopped runs retain their terminal values" if has_early_stops else ""
        ))
        ax.set_ylabel(ylabel)
        ax.set_xticks(layers)
        ax.set_xticklabels([str(int(layer)) for layer in layers])
        ax.set_ylim(bottom=0.0)
        if not np.any(result["max"]):
            ax.set_ylim(top=1.0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, axis="y", alpha=0.3)

    fig, ax = new_fig_ax(outside_legend=True, legend_space_frac=0.28)
    cmap = matplotlib.colormaps.get_cmap("tab10")
    markers = ("o", "s", "^", "D", "v", "P")
    for index, step in enumerate(result["sample_iters"]):
        ax.errorbar(
            layers, result["time_mean"][:, index],
            yerr=result["time_sem"][:, index],
            marker=markers[index % len(markers)], linestyle="-",
            linewidth=1.15, markersize=4.0, capsize=2.5, elinewidth=0.8,
            color=cmap(index % 10),
            label=rf"$t={int(step)}$",
        )
    style_axis(ax)
    ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        title=r"Mean $\pm$ SEM",
    )
    save_fig(
        fig, ax, str(paths["checkpoint_figure_path"]), outside_legend=True,
        legend_space_frac=0.28,
    )

    fig, ax = new_fig_ax(outside_legend=False)
    ax.errorbar(
        layers, result["mean"], yerr=result["sem"], marker="o",
        linestyle="-", linewidth=1.4, markersize=5.0, capsize=3.0,
        elinewidth=0.9, color="C0", label=r"Trial mean $\pm$ SEM", zorder=3,
    )
    ax.plot(
        layers, result["min"], marker="v", linestyle="--", linewidth=1.2,
        markersize=5.0, color="C2", label="Sample minimum",
    )
    ax.plot(
        layers, result["max"], marker="^", linestyle="--", linewidth=1.2,
        markersize=5.0, color="C3", label="Sample maximum",
    )
    style_axis(ax)
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    save_fig(fig, ax, str(paths["pooled_figure_path"]), outside_legend=False)
    return paths
