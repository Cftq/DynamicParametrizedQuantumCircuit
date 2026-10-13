"""Trial-mean VQE loss heatmaps on the saved optimizer-step/layer grid.

The loss is the raw energy, averaged arithmetically over every archived run.
A companion figure averages each run's absolute ground-energy error before
applying logarithmic colors. Neither quantity is a mean of logarithms or a
lognormal fitted center. Stopped runs keep their archived terminal values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.analysis.energy.convergence_results import _scalar, _validate_model
from common.analysis.energy.vqe_stopping_results import history_xlabel, load_stopping_metadata


def compute_loss_heatmap_statistics(histories, layers, *, ground_energy):
    """Return exact trial means, with rows ordered by numeric layer count.

    Histories must be finite, dense (runs, stored steps) arrays on a common
    step grid. Missing trials are rejected rather than silently removed from
    the denominator. A zero error remains exactly zero in these statistics.
    """
    layers = np.asarray(tuple(layers))
    if (layers.ndim != 1 or layers.size == 0 or layers.dtype.kind not in "iu"
            or np.any(layers <= 0) or np.unique(layers).size != layers.size):
        raise ValueError("layers must contain unique positive integers.")
    ground_energy = _scalar(ground_energy, name="ground_energy")
    layers = np.sort(layers).astype(np.int64)
    shape = None
    means, error_means = [], []
    for layer in layers:
        values = np.asarray(histories[int(layer)])
        if (values.ndim != 2 or 0 in values.shape
                or values.dtype.kind not in "iuf" or not np.all(np.isfinite(values))):
            raise ValueError(f"L{layer} histories must be finite nonempty real (runs, steps) arrays.")
        if shape is not None and values.shape != shape:
            raise ValueError("History shapes must match across layers.")
        shape = values.shape
        values = np.asarray(values, dtype=np.float64)
        means.append(np.mean(values, axis=0))
        error_means.append(np.mean(np.abs(values - ground_energy), axis=0))
    return {
        "schema_version": np.asarray(1, dtype=np.int64),
        "layers": layers,
        "step_indices": np.arange(shape[1], dtype=np.int64),
        "num_runs": np.asarray(shape[0], dtype=np.int64),
        "num_runs_by_layer": np.full(layers.size, shape[0], dtype=np.int64),
        "ground_energy": np.asarray(ground_energy),
        "mean_energy": np.stack(means),
        "mean_absolute_energy_error": np.stack(error_means),
        "averaging_definition": np.asarray("arithmetic mean over all archived trials at each (step, layer)"),
        "absolute_error_definition": np.asarray("mean_r(abs(E_r(step, layer) - E0))"),
    }


def _cell_edges(centers):
    """Numeric cell boundaries for sorted, potentially nonuniform samples."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.size == 1:
        return np.asarray([centers[0] - .5, centers[0] + .5])
    midpoints = .5 * (centers[:-1] + centers[1:])
    return np.concatenate((
        [centers[0] - .5 * (centers[1] - centers[0])], midpoints,
        [centers[-1] + .5 * (centers[-1] - centers[-2])],
    ))


def _plot_loss_heatmap(statistics, *, key, outpath, stopping):
    """Save a PNG of every stored step without smoothing or time averaging."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import MaxNLocator

    from common.plot import (
        SAVE_DPI,
        SAVEFIG_PAD_INCHES, apply_fontsizes, new_fig_ax, style_axes_for_prx,
    )

    values = statistics[key]
    logarithmic = key == "mean_absolute_energy_error"
    color_floor = None
    if logarithmic:
        # Only the displayed colors are floored; the saved means stay exact.
        color_floor = 1e-12
        display_values = np.maximum(values, color_floor)
        norm = LogNorm(vmin=color_floor, vmax=max(float(np.max(display_values)), 10 * color_floor))
        label = r"Mean error $\langle |E-E_0|\rangle$"
        if np.any(values < color_floor):
            label += "\n(color floor: $10^{-12}$)"
        cmap = "inferno"
    else:
        display_values = values
        lower, upper = float(np.min(values)), float(np.max(values))
        if lower == upper:
            padding = max(abs(lower), 1.) * .01
            lower, upper = lower - padding, upper + padding
        norm = Normalize(vmin=lower, vmax=upper)
        label = r"Mean loss $\langle E\rangle$"
        cmap = "viridis"

    fig, ax = new_fig_ax(width="double", margins={
        "left": .12, "right": .26, "bottom": .20 if stopping["has_early_stops"] else .15,
        "top": .04,
    })
    bottom = ax.get_position().y0
    cax = fig.add_axes([.79, bottom, .025, .96 - bottom])
    mesh = ax.pcolormesh(
        _cell_edges(statistics["step_indices"]), _cell_edges(statistics["layers"]),
        display_values, cmap=cmap, norm=norm, shading="flat", rasterized=True,
    )
    ax.set_xscale("linear")
    last_step = int(statistics["step_indices"][-1])
    ax.set_xlim(-.5, last_step + .5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=2))
    ax.set_yticks(statistics["layers"])
    ax.set_ylim(max(.5, _cell_edges(statistics["layers"])[0]), _cell_edges(statistics["layers"])[-1])
    ax.set_xlabel(history_xlabel(stopping, "Optimization step $t$"))
    ax.set_ylabel("Number of layers $L$")
    style_axes_for_prx(ax, use_minor_ticks=False, grid=False)
    apply_fontsizes(ax)
    colorbar = fig.colorbar(mesh, cax=cax)
    colorbar.set_label(label)
    apply_fontsizes(cax)
    cax.tick_params(which="both", direction="out")
    outpath = Path(outpath)
    png_path = outpath.with_suffix(".png")
    try:
        fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=SAVEFIG_PAD_INCHES)
    finally:
        plt.close(fig)
    return {"figure_paths": {"png": png_path}, "color_floor": color_floor}


def run_saved_loss_heatmap_visualization(*, family, h_param, root=None):
    """Read saved VQE energies and save mean-loss and mean-error heatmaps.

    Uses archived depths, trial counts and step budgets, independently of the
    current training settings. Explicit unitary terminal energies are appended
    at their observed optimizer endpoint; legacy data keep their saved range.
    No quantum runtime, training, QFIM or Hessian archive is needed.
    """
    if family not in {"dpqc_reset", "unitary_pqc"}:
        raise ValueError("family must be 'dpqc_reset' or 'unitary_pqc'.")
    selected_h = _scalar(h_param, name="h_param")
    output_root = Path.cwd() if root is None else Path(root).expanduser().resolve()
    h_root = output_root / "figs" / family / "u3_cartan" / f"h_{selected_h}"
    filename = ("vqe_optimization_histories.npz" if family == "dpqc_reset"
                else "vqe_optimization_results.npz")
    source_archive = h_root / "numerical_results" / "energy" / filename
    _validate_model(family, h_root, source_archive, selected_h)

    with np.load(source_archive, allow_pickle=False) as archive:
        saved_h = _scalar(archive["h_param"], name="VQE h_param")
        if saved_h != selected_h:
            raise ValueError(f"VQE h_param mismatch: {saved_h} != {selected_h}.")
        ground = _scalar(archive["smallest_eigval"], name="VQE smallest_eigval")
        steps = _scalar(archive["steps"], name="VQE steps", integer=True)
        runs = _scalar(archive["num_runs"], name="VQE num_runs", integer=True)
        layers = np.asarray(archive["vqe_layers" if family == "dpqc_reset" else "layers"])
        if (layers.ndim != 1 or layers.size == 0 or layers.dtype.kind not in "iu"
                or np.any(layers <= 0) or np.unique(layers).size != layers.size):
            raise ValueError("VQE layers must contain unique positive integers.")
        stopping = load_stopping_metadata(archive, layers, num_runs=runs, optimizer_steps=steps)
        final_fields = [f"L{int(layer)}_final_energies" in archive for layer in layers]
        if any(final_fields) and not all(final_fields):
            raise ValueError("VQE final-energy arrays must be present for all layers or none.")
        histories, stored_length, appended_endpoint = {}, None, False
        for raw_layer in layers:
            layer = int(raw_layer)
            key = f"L{layer}_energy_traces"
            history = np.asarray(archive[key])
            if (history.ndim != 2 or history.shape[0] != runs
                    or history.shape[1] not in (steps, steps + 1)
                    or history.dtype.kind not in "iuf"):
                raise ValueError(f"VQE {key} must have {runs} runs and {steps} or {steps + 1} stored energies.")
            if stored_length is not None and history.shape[1] != stored_length:
                raise ValueError("VQE energy history lengths must match across layers.")
            stored_length = history.shape[1]
            history = np.asarray(history, dtype=np.float64)
            if all(final_fields):
                endpoint = np.asarray(archive[f"L{layer}_final_energies"])
                if (endpoint.shape != (runs,) or endpoint.dtype.kind not in "iuf"
                        or not np.all(np.isfinite(endpoint))):
                    raise ValueError(f"L{layer} final energies must be a finite real vector of {runs} runs.")
                if family == "unitary_pqc" and history.shape[1] == steps:
                    history = np.column_stack((history, endpoint))
                    appended_endpoint = True
                elif history.shape[1] == steps + 1 and not np.array_equal(history[:, -1], endpoint):
                    raise ValueError(f"L{layer} final energy disagrees with its saved endpoint.")
            histories[layer] = history

    statistics = compute_loss_heatmap_statistics(histories, layers, ground_energy=ground)
    statistics.update({key: np.asarray(value) for key, value in {
        "h_param": selected_h, "architecture": family, "optimizer_steps": steps,
        "source_archive": str(source_archive.resolve()),
        "source_num_stored_energy_samples": stored_length,
        "source_has_stopping_metadata": stopping["has_metadata"],
        "appended_saved_optimizer_endpoint": appended_endpoint,
        "history_tail_policy": "archived terminal values retained for stopped trials",
        "has_early_stops": stopping["has_early_stops"],
        "step_axis_scale": "linear",
        "absolute_error_color_floor": 1e-12,
    }.items()})
    statistics["stop_steps"] = np.stack([
        stopping["stop_steps_by_layer"][int(layer)] for layer in statistics["layers"]
    ])
    statistics["stopped_early"] = np.stack([
        stopping["stopped_early_by_layer"][int(layer)] for layer in statistics["layers"]
    ])
    figure_dir = h_root / "figures" / "energy"
    figure_dir.mkdir(parents=True, exist_ok=True)
    statistics_path = figure_dir / "vqe_loss_heatmap_statistics.npz"
    np.savez_compressed(statistics_path, **statistics)
    outputs = {}
    for key, filename in (
        ("mean_energy", "mean_energy_history_heatmap.png"),
        ("mean_absolute_energy_error", "mean_energy_error_history_heatmap.png"),
    ):
        outputs[key] = _plot_loss_heatmap(
            statistics, key=key, outpath=figure_dir / filename, stopping=stopping,
        )
    print(f"Saved trial-mean loss heatmaps ({runs} runs per layer) to: {figure_dir}")
    return {
        "statistics": statistics, "statistics_path": statistics_path,
        "figure_dir": figure_dir, "source_archive": source_archive, "outputs": outputs,
    }
