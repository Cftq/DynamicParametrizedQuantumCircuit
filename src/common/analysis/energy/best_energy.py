"""Saved VQE energy-error distributions, beeswarms and success curves, without retraining.

Run from any directory: python <repo>/src/common/analysis/energy/best_energy.py
Use --density-only for final/best error densities for both Cartan U3 families.
The original beeswarm/success modes default to Reset DPQC; h defaults to 0.1,0.5,0.9.
The minimum includes initialization and every saved energy evaluation. It is
taken over time within each trial, before computing the absolute error.
Use --success-only to add success figures without rewriting any beeswarms.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

# Support both direct script execution and package imports.
_SRC_DIR = Path(__file__).resolve().parents[3]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np


DISPLAY_FLOOR = 1e-12
PDF_NAME = "best_energy_error_beeswarm_logscale.pdf"
STATISTICS_NAME = "best_energy_error_statistics.npz"
SUCCESS_THRESHOLDS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
SUCCESS_PDF_NAME = "success_probability_multiple_tolerances_best_recorded_energy.pdf"
SUCCESS_STATISTICS_NAME = "success_probability_multiple_tolerances_best_recorded_energy.npz"


def best_energy_statistics(energy_traces, ground_energy):
    """Return unfloored per-trial statistics; first argmin resolves ties.

    Rows are independent trials and columns are saved energy evaluations.
    Keep the absolute error even for a minimum slightly below E0 due to
    roundoff: min(abs(E - E0)) and abs(min(E) - E0) are different quantities.
    """
    raw = np.asarray(energy_traces)
    if np.iscomplexobj(raw):
        raise ValueError("Energy histories must be real.")
    traces = np.asarray(raw, dtype=np.float64)
    e0 = float(ground_energy)
    if traces.ndim != 2 or 0 in traces.shape:
        raise ValueError("Energy histories must have nonempty (trial, step) axes.")
    if not np.isfinite(e0) or not np.isfinite(traces).all():
        raise ValueError("Ground energy and every saved energy must be finite.")
    min_step = np.argmin(traces, axis=1)
    best_energy = traces[np.arange(traces.shape[0]), min_step]
    final_energy = traces[:, -1].copy()
    return {
        "best_energy": best_energy,
        "best_step": min_step,
        "best_abs_error": np.abs(best_energy - e0),
        "final_energy": final_energy,
        "final_abs_error": np.abs(final_energy - e0),
        "num_trials": np.asarray(traces.shape[0]),
        "num_saved_steps": np.asarray(traces.shape[1]),
    }


def _validated_layers(layers):
    array = np.asarray(layers)
    if (array.ndim != 1 or not array.size
            or not np.issubdtype(array.dtype, np.integer)
            or np.any(array <= 0) or np.unique(array).size != array.size):
        raise ValueError("Layers must be distinct positive integers.")
    return array.astype(np.int64, copy=False)


def energy_error_densities(errors_by_layer, *, bins=50):
    """Histogram and reflected KDE per unit absolute error, one distribution per layer."""
    from scipy.stats import norm

    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    samples = {}
    for layer in sorted(_validated_layers(list(errors_by_layer))):
        values = np.asarray(errors_by_layer[layer])
        if (values.ndim != 1 or not values.size or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all() or np.any(values < 0)):
            raise ValueError(f"L{layer}: expected a nonempty vector of finite nonnegative trial errors.")
        samples[layer] = values.astype(np.float64, copy=False)

    pooled = np.concatenate(list(samples.values()))
    positive = pooled[pooled > 0]
    scale = float(positive.min()) if positive.size else DISPLAY_FLOOR
    maximum = max(float(pooled.max()), scale)
    log_ten = np.log(10.0)
    coordinates = {layer: np.log1p(values / scale) / log_ten for layer, values in samples.items()}
    widths = {layer: max(0.1, values.std(ddof=1) * values.size ** (-0.2)) if values.size > 1 else 0.1
              for layer, values in coordinates.items()}
    edges = scale * np.expm1(np.linspace(0, np.log1p(maximum / scale), bins + 1))
    edges[-1] = maximum
    upper = max(values.max() + 8 * widths[layer] for layer, values in coordinates.items())
    grid = np.linspace(0, upper, max(1025, 1 + int(np.ceil(256 * upper))))
    error_grid = scale * np.expm1(grid * log_ten)
    curves = {}
    for layer, values in samples.items():
        histogram = np.histogram(values, bins=edges)[0] / (values.size * np.diff(edges))
        centers = coordinates[layer]
        width = widths[layer]
        density = (norm.pdf(grid[:, None], centers, width) + norm.pdf(grid[:, None], -centers, width)).mean(axis=1)
        curves[layer] = (histogram, density / ((scale + error_grid) * log_ten))
    return edges, error_grid, scale, curves


def write_energy_error_density_figures(stats_by_layer, output_dir):
    """Overlay layers using the unfloored trial errors underlying the beeswarms."""
    from matplotlib import colormaps
    from common.plot import new_fig_ax, save_fig

    paths = []
    for kind, xlabel in (
        ("final", r"Final absolute energy error $|E_{\mathrm{last}}-E_0|$"),
        ("best", r"Best recorded absolute energy error $|\min_t E(t)-E_0|$"),
    ):
        errors = {layer: trial[f"{kind}_abs_error"] for layer, trial in stats_by_layer.items()}
        edges, grid, scale, curves = energy_error_densities(errors)
        colors = colormaps["viridis"](np.linspace(0.06, 0.90, len(curves)))
        occupied = np.concatenate([hist[hist > 0] for hist, _ in curves.values()])
        top = max(occupied.max(), max(kde.max() for _, kde in curves.values()))
        for method in ("histogram", "kde"):
            fig, ax = new_fig_ax(width="double", outside_legend=True)
            fig.set_figheight(max(fig.get_figheight(), 0.24 * len(curves) + 1.0))
            for (layer, (hist, kde)), color in zip(curves.items(), colors):
                if method == "histogram":
                    ax.stairs(np.where(hist > 0, hist, np.nan), edges, baseline=None,
                              color=color, label=str(layer))
                else:
                    ax.plot(grid, np.ma.masked_less_equal(kde, 0), color=color, label=str(layer))
            ax.set_yscale("log")
            ax.set(xlabel=xlabel, ylabel="Probability density (per unit energy error)",
                   xlim=(0, edges[-1] * 1.1), ylim=(occupied.min() / 10, top * 2))
            if edges[-1] > 10 * scale:
                ax.set_xscale("symlog", linthresh=scale)
                ax.xaxis.get_major_locator().set_params(numticks=7)
                ticks = ax.get_xticks()
                ax.set_xticks(np.r_[0.0, ticks[(ticks >= scale) & (ticks <= ax.get_xlim()[1])]])
            ax.yaxis.get_major_locator().set_params(numticks=7)
            ax.legend(title=r"Layers $L$", loc="upper left", bbox_to_anchor=(1.02, 1))
            path = Path(output_dir) / f"{kind}_energy_error_{method}_by_layer.pdf"
            save_fig(fig, ax, str(path), outside_legend=True)
            paths.append(path)
    return paths


def best_energy_success_statistics(
    energy_traces_by_layer, layers, ground_energy, *, thresholds=SUCCESS_THRESHOLDS,
):
    """Compute P(abs(min_t E - E0) <= delta) without a plotting floor.

    All saved energy evaluations, including initialization, contribute to
    each independent trial's minimum. Threshold comparisons are inclusive;
    negative ground-energy undershoots retain their absolute error. The
    returned dictionary contains only pickle-free arrays suitable for NPZ.
    """
    layer_array = _validated_layers(layers)
    raw_thresholds = np.asarray(thresholds)
    if (raw_thresholds.ndim != 1 or not raw_thresholds.size
            or not np.issubdtype(raw_thresholds.dtype, np.number)
            or np.iscomplexobj(raw_thresholds)):
        raise ValueError("Thresholds must be distinct finite positive real values.")
    threshold_array = raw_thresholds.astype(np.float64)
    if (not np.all(np.isfinite(threshold_array)) or np.any(threshold_array <= 0)
            or np.unique(threshold_array).size != threshold_array.size):
        raise ValueError("Thresholds must be distinct finite positive real values.")
    payload = {
        "schema_version": np.asarray(1, dtype=np.int64),
        "layers": layer_array,
        "thresholds": threshold_array,
        "ground_energy": np.asarray(ground_energy, dtype=np.float64),
        "smallest_eigval": np.asarray(ground_energy, dtype=np.float64),
        "error_definition": np.asarray("abs(min_t energy[trial,t] - E0)"),
        "success_definition": np.asarray("best_abs_error <= threshold (inclusive)"),
        "time_selection": np.asarray("all saved evaluations, including initialization"),
        "step_index_convention": np.asarray("zero-based saved index; first minimum on ties"),
        "error_floor_applied": np.asarray(False),
        "negative_undershoot_handling": np.asarray("retain absolute error; do not clip to zero"),
    }
    counts, trial_counts, saved_steps = [], [], []
    for layer in layer_array:
        sample = best_energy_statistics(energy_traces_by_layer[int(layer)], ground_energy)
        counts.append(np.count_nonzero(
            sample["best_abs_error"][:, None] <= threshold_array[None, :], axis=0,
        ))
        trial_counts.append(int(sample["num_trials"]))
        saved_steps.append(int(sample["num_saved_steps"]))
        for key, value in sample.items():
            payload[f"L{layer}_{key}"] = value
    if len(set(trial_counts)) != 1:
        raise ValueError("Every layer must contain the same number of independent trials.")
    payload["num_trials"] = np.asarray(trial_counts[0], dtype=np.int64)
    payload["num_trials_by_layer"] = np.asarray(trial_counts, dtype=np.int64)
    payload["num_saved_steps_by_layer"] = np.asarray(saved_steps, dtype=np.int64)
    payload["success_counts"] = np.asarray(counts, dtype=np.int64)
    payload["success_probabilities"] = payload["success_counts"] / payload["num_trials"]
    return payload


def write_best_energy_success_outputs(
    energy_traces_by_layer, layers, ground_energy, output_dir, *,
    thresholds=SUCCESS_THRESHOLDS, source_archive=None, family=None, h_param=None,
):
    """Save best-recorded-energy success curves and their unfloored samples.

    This writer is independent of the beeswarm and final-energy writers.
    Source archive provenance is included when an archive is supplied; the
    CLI also records the validated circuit family and Hamiltonian parameter.
    """
    payload = best_energy_success_statistics(
        energy_traces_by_layer, layers, ground_energy, thresholds=thresholds,
    )
    if source_archive is not None:
        source = Path(source_archive).resolve()
        payload["source_archive"] = np.asarray(str(source))
        with source.open("rb") as stream:
            payload["source_sha256"] = np.asarray(hashlib.file_digest(stream, "sha256").hexdigest())
    if family is not None:
        if not isinstance(family, str) or not family:
            raise ValueError("family must be a nonempty string.")
        payload["family"] = np.asarray(family)
    if h_param is not None:
        h = np.asarray(h_param)
        if h.ndim != 0 or np.iscomplexobj(h) or not np.isfinite(h):
            raise ValueError("h_param must be finite and real.")
        payload["h_param"] = np.asarray(h_param, dtype=np.float64)

    import matplotlib
    from common.plot import new_fig_ax, save_fig

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = new_fig_ax(outside_legend=True)
    layer_array = payload["layers"]
    threshold_array = payload["thresholds"]
    colors = matplotlib.colormaps.get_cmap("viridis")(
        np.linspace(0.08, 0.92, threshold_array.size),
    )
    markers = ("o", "s", "^", "D", "P", "v", "X")
    linestyles = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)))
    for plot_index, threshold_index in enumerate(np.argsort(threshold_array, kind="stable")):
        threshold = threshold_array[threshold_index]
        exponent = int(np.floor(np.log10(threshold)))
        mantissa = threshold / 10.0 ** exponent
        if np.isclose(mantissa, 1.0, rtol=1e-12, atol=0):
            label = rf"$\delta=10^{{{exponent}}}$"
        else:
            label = rf"$\delta={mantissa:.3g}\times 10^{{{exponent}}}$"
        ax.plot(
            layer_array, payload["success_probabilities"][:, threshold_index],
            color=colors[plot_index], marker=markers[plot_index % len(markers)],
            linestyle=linestyles[plot_index % len(linestyles)], linewidth=1.35,
            markersize=4.5, label=label, zorder=3,
        )
    ax.set_xlabel(r"Number of Layers $L$")
    ax.set_ylabel(r"Success probability $\widehat{S}^{\mathrm{best}}_L(\delta)$")
    ax.set_xticks(layer_array)
    ax.set_xticklabels([str(int(layer)) for layer in layer_array])
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(
        title=("Best recorded energy\n" + r"$|\min_t E(t)-E_0|\leq\delta$" + "\n"
               + rf"$N={int(payload['num_trials'])}$ independent trials"),
        loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
    )
    pdf_path = output_dir / SUCCESS_PDF_NAME
    statistics_path = output_dir / SUCCESS_STATISTICS_NAME
    save_fig(fig, ax, str(pdf_path), outside_legend=True)
    np.savez_compressed(statistics_path, **payload)
    return {"figure_path": pdf_path, "statistics_path": statistics_path}


def _beeswarm_offsets(y, max_width=0.32):
    """Match the deterministic binned layout of the final-energy figures."""
    y = np.asarray(y, dtype=float)
    offsets = np.zeros(y.size)
    if y.size <= 1:
        return offsets
    nbins = max(6, int(np.ceil(np.sqrt(y.size))))
    if np.isclose(y.min(), y.max()):
        bin_ids = np.zeros(y.size, dtype=int)
    else:
        edges = np.linspace(y.min(), y.max(), nbins + 1)
        bin_ids = np.digitize(y, edges[1:-1], right=False)
    for b in np.unique(bin_ids):
        indices = np.flatnonzero(bin_ids == b)
        if indices.size <= 1:
            continue
        indices = indices[np.argsort(y[indices])]
        order = np.zeros(indices.size)
        for k in range(1, indices.size):
            order[k] = (1 if k % 2 else -1) * ((k + 1) // 2)
        offsets[indices] = order / np.max(np.abs(order)) * max_width
    return offsets


def write_best_energy_outputs(
    energy_traces_by_layer, layers, ground_energy, output_dir,
    *, display_floor=DISPLAY_FLOOR, source_archive=None, family=None, h_param=None,
):
    """Save best-energy beeswarm, success curves, and lossless statistics.

    The display floor is applied only to plotting, never to saved errors.
    Input histories and existing final-energy figures are not modified.
    """
    if not np.isfinite(display_floor) or display_floor <= 0:
        raise ValueError("The display floor must be finite and positive.")
    layer_array = np.asarray(layers)
    if (layer_array.ndim != 1 or not layer_array.size
            or not np.issubdtype(layer_array.dtype, np.integer)
            or np.any(layer_array <= 0)
            or np.unique(layer_array).size != layer_array.size):
        raise ValueError("Layers must be distinct positive integers.")
    stats = {
        int(layer): best_energy_statistics(
            energy_traces_by_layer[int(layer)], ground_energy
        ) for layer in layer_array
    }
    # Lazy plotting imports keep numerical audits independent of a GUI/runtime.
    import matplotlib
    from common.plot import new_fig_ax, save_fig

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = new_fig_ax(outside_legend=False)
    cmap = matplotlib.colormaps.get_cmap("viridis")
    payload = {
        "layers": layer_array,
        "smallest_eigval": np.asarray(ground_energy, dtype=float),
        "display_floor": np.asarray(display_floor),
        "definition": np.asarray("abs(min_t energy[trial,t] - E0)"),
        "time_selection": np.asarray("all saved evaluations, including initialization"),
        "step_index_convention": np.asarray("zero-based saved index; first minimum on ties"),
    }
    if source_archive is not None:
        source = Path(source_archive).resolve()
        payload["source_archive"] = np.asarray(str(source))
        with source.open("rb") as stream:
            payload["source_sha256"] = np.asarray(hashlib.file_digest(stream, "sha256").hexdigest())
    for idx, layer in enumerate(layer_array):
        sample = stats[int(layer)]
        y = np.maximum(sample["best_abs_error"], display_floor)
        x = float(layer) + _beeswarm_offsets(np.log10(y))
        ax.scatter(x, y, s=18, alpha=0.65, color=cmap(idx / len(layer_array)),
                   edgecolors="black", linewidths=0.25, zorder=3)
        ax.hlines(np.median(y), float(layer) - 0.32, float(layer) + 0.32,
                  color="black", linewidth=1.0, zorder=4)
        for key, value in sample.items():
            payload[f"L{layer}_{key}"] = value
        payload[f"L{layer}_plot_x"] = x
        payload[f"L{layer}_plot_y"] = y
    ax.set_xticks(layer_array)
    ax.set_xticklabels([str(layer) for layer in layer_array])
    ax.set_xlabel("Number of Layers")
    ax.set_ylabel("Best energy error")
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", alpha=0.3)
    save_fig(fig, ax, str(output_dir / PDF_NAME), outside_legend=False)
    np.savez_compressed(output_dir / STATISTICS_NAME, **payload)
    write_best_energy_success_outputs(
        energy_traces_by_layer, layer_array, ground_energy, output_dir,
        source_archive=source_archive, family=family, h_param=h_param,
    )
    write_energy_error_density_figures(stats, output_dir)
    return stats


def render_saved_archive(repo_root, family, h_param, *, success_only=False, density_only=False):
    """Validate model identity and plot one saved Cartan U3 VQE archive."""
    if family not in ("dpqc_reset", "unitary_pqc"):
        raise ValueError(f"Unsupported family: {family}")
    base = Path(repo_root) / "figs" / family / "u3_cartan" / f"h_{h_param:g}"
    output_dir = base / "figures" / "energy"
    statistics_path = output_dir / STATISTICS_NAME
    if density_only and statistics_path.is_file():
        with np.load(statistics_path, allow_pickle=False) as data:
            if (("h_param" in data and float(data["h_param"]) != h_param)
                    or ("family" in data and data["family"].item() != family)):
                raise ValueError(f"{statistics_path}: energy statistics do not match {family}, h={h_param:g}.")
            stats = {int(layer): {key: data[f"L{layer}_{key}"] for key in ("final_abs_error", "best_abs_error")}
                     for layer in _validated_layers(data["layers"])}
        return write_energy_error_density_figures(stats, output_dir)
    if family == "dpqc_reset":
        dpqc_dir = Path(__file__).resolve().parents[3] / "dpqc"
        if str(dpqc_dir) not in sys.path:
            sys.path.insert(0, str(dpqc_dir))
        from dpqc_reset_model import _validate_model_metadata
        _validate_model_metadata(base, h_param, require_vqe_archive=True)
        filename, layer_key = "vqe_optimization_histories.npz", "vqe_layers"
    else:
        filename, layer_key = "vqe_optimization_results.npz", "layers"
    source = base / "numerical_results" / "energy" / filename
    with np.load(source, allow_pickle=False) as data:
        if not np.isclose(float(data["h_param"]), h_param, rtol=0, atol=1e-15):
            raise ValueError("Saved archive has a different h_param.")
        if family == "unitary_pqc" and (
            str(data["ansatz"].item()) != "unitary_pqc"
            or int(data["num_params_per_layer"]) != 60
        ):
            raise ValueError("Archive is not the 60-parameter Cartan U3 Unitary model.")
        layers = data[layer_key]
        traces = {int(layer): data[f"L{layer}_energy_traces"] for layer in layers}
        n_runs, steps = int(data["num_runs"]), int(data["steps"])
        saved_steps = steps + (1 if family == "dpqc_reset" else 0)
        for layer, values in traces.items():
            if values.shape != (n_runs, saved_steps):
                raise ValueError(f"L{layer}: history shape disagrees with archive metadata.")
        if density_only:
            ground_energy = float(data["smallest_eigval"])
            stats = {layer: best_energy_statistics(values, ground_energy) for layer, values in traces.items()}
            return write_energy_error_density_figures(stats, output_dir)
        writer = write_best_energy_success_outputs if success_only else write_best_energy_outputs
        writer(traces, layers, float(data["smallest_eigval"]), output_dir,
               source_archive=source, family=family, h_param=h_param)
    return output_dir / (SUCCESS_PDF_NAME if success_only else PDF_NAME)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("dpqc_reset", "unitary_pqc"))
    parser.add_argument("--h-param", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[4])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--success-only", action="store_true",
                      help="Create only best-recorded-energy success PDF/NPZ files.")
    mode.add_argument("--density-only", action="store_true",
                      help="Plot only the final/best energy-error densities by layer (default: both families).")
    args = parser.parse_args(argv)
    if not all(np.isfinite(h) for h in args.h_param):
        parser.error("--h-param must contain finite values")
    families = (args.family,) if args.family else (("dpqc_reset", "unitary_pqc") if args.density_only else ("dpqc_reset",))
    for family in families:
        for h in args.h_param:
            result = render_saved_archive(args.repo_root, family, h, success_only=args.success_only,
                                          density_only=args.density_only)
            if args.density_only:
                print(*result, sep="\n")
            else:
                print(result)


if __name__ == "__main__":
    main()
