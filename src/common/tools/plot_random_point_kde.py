"""Draw KDEs and paired eigenvalue/gradient scatter overlays from saved random points."""

import argparse
from pathlib import Path
import sys

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common.analysis.qfim.qfim_logdet import _spectra_array


def _fit(log_values, weights):
    """Use Scott's rule, or a 0.1-decade kernel for constant samples."""
    from scipy.stats import gaussian_kde, norm

    if np.ptp(log_values) == 0:
        return norm(loc=log_values[0], scale=0.1).pdf, 0.1
    estimate = gaussian_kde(log_values, weights=weights, bw_method="scott")
    return estimate.pdf, float(np.sqrt(estimate.covariance[0, 0]))


def _fit_kde_groups(groups):
    fits, lower, upper = {}, [], []
    for layer, samples in groups.items():
        if samples is not None and samples[0].size:
            logs, weights, _ = samples
            evaluate, bandwidth = _fit(logs, weights)
            fits[layer] = evaluate
            lower.append(logs.min() - 5 * bandwidth)
            upper.append(logs.max() + 5 * bandwidth)
    return fits, (min(lower, default=-0.5), max(upper, default=0.5))


def _kde_curves(groups):
    fits, (left, right) = _fit_kde_groups(groups)
    grid = np.linspace(left, right, 641)
    curves = {
        layer: fits[layer](grid) * samples[2] if layer in fits else np.zeros_like(grid)
        for layer, samples in groups.items() if samples is not None
    }
    return grid, curves


def _layer_plot_height(fig, count):
    """Allow the same vertical space for depth labels in both types of plot."""
    return max(fig.get_figheight(), 0.27 * count + 0.9)


def _save_kde(groups, path, *, xlabel, ylabel, peak_normalized=False, zero_note=False,
              peer_groups=None, share_xlim=False):
    from matplotlib import colormaps
    from matplotlib.figure import Figure
    from common.plot import new_fig_ax, save_fig

    grid, curves = _kde_curves(groups)
    fig, ax = new_fig_ax(width="double")
    fig.set_figheight(_layer_plot_height(fig, len(groups)))
    colors = colormaps["viridis"](np.linspace(0.05, 0.9, len(groups)))
    for (layer, samples), color in zip(groups.items(), colors):
        label = rf"$L={layer}$"
        if samples is None:
            ax.plot([], [], label=f"{label} (undefined)", color=color)
            continue
        density = curves[layer]
        if peak_normalized and samples[0].size:
            density /= density.max()
        ax.plot(grid, density, label=label, color=color, linestyle="-")
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(grid[0], grid[-1]), ylim=(0, None))
    if peak_normalized:
        ax.set_ylim(0, 1.05)
    if peer_groups is not None:
        peer_grid, peer_curves = _kde_curves(peer_groups)
        if share_xlim:
            ax.set_xlim(min(grid[0], peer_grid[0]), max(grid[-1], peer_grid[-1]))
        if not peak_normalized:
            peer_ax = Figure().subplots()
            if peer_curves:
                peer_ax.update_datalim(((0, min(values.min() for values in peer_curves.values())),
                                       (1, max(values.max() for values in peer_curves.values()))))
                peer_ax.autoscale_view(scalex=False)
            peer_ax.set_ylim(bottom=0)
            ax.set_ylim(top=max(ax.get_ylim()[1], peer_ax.get_ylim()[1]))
    ax.legend(loc="upper left")
    if zero_note:
        ax.text(1.02, 0, "Zero mass in NPZ", transform=ax.transAxes, fontsize="small")
    save_fig(fig, ax, str(path), save_png=False, save_pdf=True)


def _peer_circuit_archive(source, model=None):
    peers = {"unitary_pqc": "dpqc_reset", "dpqc_reset": "unitary_pqc"}
    source = source.resolve()
    for parent in source.parents:
        if parent.name in peers and (model is None or parent.name == model):
            peer_model = peers[parent.name]
            peer_path = parent.with_name(peer_model) / source.relative_to(parent)
            return (peer_path, peer_model) if peer_path.is_file() else None
    return None


def _qfim_spectrum_dir(source):
    if (source.parent.name, source.parent.parent.name) == ("qfim", "numerical_results"):
        return source.parents[2] / "figures" / "qfim" / "spectrum"
    return source.parent / "spectrum"


def _qfim_spectrum_settings(source):
    """Use the saved spectrum's cutoff and layer order, independent of axis scaling."""
    suffix = source.stem.removeprefix("qfim_")
    summary = _qfim_spectrum_dir(source) / f"qfim_spectrum_{suffix}.npz"
    if summary.is_file():
        with np.load(summary, allow_pickle=False) as stats:
            return (float(stats["threshold"]), stats["histogram_layers"],
                    stats["histogram_empty_policy"].item() == "exclude")
    with np.load(source, allow_pickle=False) as archive:
        return float(archive["qfim_effective_rank_threshold"]), archive["layers"], False


def _qfim_kde_groups(source, *, pooled=False):
    threshold, layers, exclude_empty = _qfim_spectrum_settings(source)
    trial_groups, pooled_groups = {}, {}
    with np.load(source, allow_pickle=False) as archive:
        h_param = archive.get("h_param")
        for layer in layers.tolist():
            values = _spectra_array(archive[f"L{layer}_eigs_desc"], layer)
            active = values > threshold
            counts = active.sum(axis=1)
            logs = np.log10(values[active])
            trial_groups[layer] = None
            if logs.size and (exclude_empty or np.all(counts)):
                nonempty = counts[counts > 0]
                weights = np.repeat(1.0 / nonempty, nonempty)
                trial_groups[layer] = (logs, weights, 1.0)
            if pooled:
                pooled_groups[layer] = (logs, None, 1.0) if logs.size else None
    return trial_groups, pooled_groups, h_param


def save_qfim_kde_figures(source, *, output_dir=None, pooled=False):
    """Keep the histogram's threshold, depth selection and trial weights."""
    source = Path(source)
    suffix = source.stem.removeprefix("qfim_")
    output_dir = Path(output_dir) if output_dir is not None else _qfim_spectrum_dir(source)
    trial_groups, pooled_groups, h_param = _qfim_kde_groups(source, pooled=pooled)
    peer_groups = None
    peer = _peer_circuit_archive(source)
    if peer is not None:
        peer_path, _ = peer
        peer_groups, _, peer_h = _qfim_kde_groups(peer_path)
        if not np.array_equal(h_param, peer_h):
            raise ValueError(f"{peer_path}: QFIM archive does not match the requested field.")
    xlabel = r"$\log_{10}\lambda$"
    paths = [output_dir / f"qfim_log10_kde_{suffix}.pdf"]
    _save_kde(trial_groups, paths[0], xlabel=xlabel, ylabel="Mean probability density",
              peer_groups=peer_groups)
    if pooled:
        paths.append(output_dir / f"qfim_log10_kde_pooled_{suffix}.pdf")
        _save_kde(pooled_groups, paths[-1], xlabel=xlabel, ylabel="Peak-normalized density",
                  peak_normalized=True)
    return paths


def _gradient_kde_groups(archive, field):
    groups = {}
    for layer in archive["layers"].tolist():
        values = np.abs(archive[f"L{layer}_{field}"])
        positive = values[values > 0]
        groups[layer] = (np.log10(positive), None, positive.size / values.size)
    return groups


def _peer_gradient_norm_groups(source, archive):
    match = _peer_circuit_archive(source, model=str(archive.get("ansatz", "")))
    if match is None:
        return None
    peer_path, peer_model = match
    with np.load(peer_path, allow_pickle=False) as peer:
        if (str(peer["ansatz"]) != peer_model or peer["h_param"].item() != archive["h_param"].item()
                or peer["keep_key"].item() != archive["keep_key"].item()):
            raise ValueError(f"{peer_path}: gradient archive does not match the requested comparison.")
        return _gradient_kde_groups(peer, "gradient_norm")


def save_gradient_kde_figures(source, *, output_dir=None, norm_only=False):
    """Smooth positive magnitudes while retaining their unconditional mass."""
    source = Path(source)
    suffix = source.stem.removeprefix("gradient_distributions_")
    output_dir = Path(output_dir) if output_dir is not None else source.parent
    paths = []
    with np.load(source, allow_pickle=False) as archive:
        for metric, field, xlabel, ylabel in (
            ("norm", "gradient_norm", r"$\log_{10}\left\|\nabla_{\theta} E\right\|_2$", "Probability density"),
            ("abs_component", "gradient", r"$\log_{10}|\partial E / \partial\theta_j|$", "Mean probability density"),
        ):
            if norm_only and metric != "norm":
                continue
            groups = _gradient_kde_groups(archive, field)
            zero_note = any(mass < 1.0 for _, _, mass in groups.values())
            peer_groups = _peer_gradient_norm_groups(source, archive) if metric == "norm" else None
            path = output_dir / f"gradient_{metric}_log10_kde_{suffix}.pdf"
            _save_kde(groups, path, xlabel=xlabel, ylabel=ylabel, zero_note=zero_note,
                      peer_groups=peer_groups, share_xlim=metric == "norm")
            paths.append(path)
    return paths


def _set_projection_axes(ax, threshold):
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=threshold)
    ax.set(xlabel=r"QFIM eigenvalue $\lambda_k$",
           ylabel=r"Projected energy gradient $|v_k^{\mathsf{T}}\nabla_\theta E_h|$")
    for axis in (ax.xaxis, ax.yaxis):
        axis.get_major_locator().set_params(numticks=6)


def _projection_output_dir(source, output_dir):
    if output_dir is not None:
        return Path(output_dir)
    directory = source.parent
    if directory.parts[-3:] == ("numerical_results", "qfim", "gradient_projections"):
        return directory.parents[2] / "figures" / "qfim" / "gradient_projections"
    return directory


def _group_projection_sources(sources):
    groups = {}
    for source in map(Path, sources):
        with np.load(source, allow_pickle=False) as pairs:
            ids = tuple(pairs["trial_ids"].tolist())
            keep = "keep" + "".join(map(str, pairs["keep_wires"].tolist()))
            key = (str(pairs["model"].item()), float(pairs["h_param"]), keep, len(ids))
            archived = Path(str(pairs["source_archive"].item()).replace("\\", "/"))
            provenance = ((_SRC_DIR.parent / archived).resolve(), ids, float(pairs["linear_threshold"]))
            layer = int(pairs["layer"])
            reference, by_layer = groups.setdefault(key, (provenance, {}))
            if provenance != reference or layer in by_layer:
                raise ValueError(f"{source}: incompatible QFIM source, trial IDs, symlog threshold or duplicate layer.")
            by_layer[layer] = source
    return groups


def save_projection_scatter_comparisons(sources, *, output_dir=None, height_inches=None):
    """Plot only active QFIM directions, using the spectrum's depth colors."""
    from matplotlib.lines import Line2D
    from common.analysis.qfim.qfim_spectrum import spectrum_layer_colors
    from common.config_overparam import QFIM_EFFECTIVE_RANK_THRESHOLD
    from common.plot import new_fig_ax, save_fig

    paths = []
    for (model, h_value, keep, count), (provenance, by_layer) in _group_projection_sources(sources).items():
        archive, _, linear_width = provenance
        layers = sorted(by_layer)
        # Standalone projection files may have been copied without their source.
        cutoff, palette_layers = QFIM_EFFECTIVE_RANK_THRESHOLD, layers
        if archive.is_file():
            cutoff, spectrum_layers, _ = _qfim_spectrum_settings(archive)
            if set(layers).issubset(spectrum_layers):
                palette_layers = spectrum_layers
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError(f"{archive}: expected a positive finite QFIM rank threshold.")
        colors = spectrum_layer_colors(palette_layers)
        fig, ax = new_fig_ax(width="double", outside_legend=True)
        # Leave room for the external legend while keeping the axes wide.
        height = _layer_plot_height(fig, len(layers)) if height_inches is None else height_inches
        fig.set_size_inches(8.0, height)
        _set_projection_axes(ax, linear_width)
        upper = np.array([cutoff, linear_width])
        handles = []
        for layer in reversed(layers):
            source = by_layer[layer]
            with np.load(source, allow_pickle=False) as pairs:
                eigs, projections = pairs["eigenvalues"], pairs["abs_projections"]
                if (eigs.ndim != 2 or not eigs.size or eigs.shape != projections.shape or eigs.shape[0] != count
                        or any(not np.isfinite(values).all() or np.any(values < 0) for values in (eigs, projections))):
                    raise ValueError(f"{source}: expected finite, nonnegative paired arrays with {count} trials.")
                active = eigs > cutoff
                if not np.any(active):
                    continue
                x, y = eigs[active], projections[active]
                upper = np.maximum(upper, [x.max(), y.max()])
                layer_label = f"L={layer}"
                ax.scatter(
                    x, y, color=colors[layer], s=1.6, alpha=0.35,
                    linewidths=0, rasterized=True, label=layer_label,
                )
                handles.append(Line2D(
                    [], [], ls="none", marker="o", markersize=4, color=colors[layer], label=layer_label,
                ))
        ax.set(xlim=(cutoff, 1.15 * upper[0]), ylim=(-0.25 * linear_width, 1.15 * upper[1]))
        if not handles:
            ax.text(0.5, 0.5, "No eigenvalues above cutoff", transform=ax.transAxes,
                    ha="center", va="center")
        ax.legend(
            handles=handles[::-1], loc="center left", bbox_to_anchor=(1.018, 0.5),
            borderaxespad=0, borderpad=0, handlelength=0.6, handletextpad=0.3,
        )
        depths = "-".join(map(str, layers))
        name = f"qfim_scatter_overlay_{model}_h{h_value:g}_{keep}_n{count}_L{depths}.pdf"
        path = _projection_output_dir(by_layer[layers[0]], output_dir) / name
        save_fig(fig, ax, str(path), outside_legend=True, save_png=False, save_pdf=True)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path,
                        help="Saved QFIM, gradient or paired projection NPZs, or directories of projection NPZs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pooled", action="store_true", help="Also plot a peak-normalized pooled QFIM KDE.")
    mode.add_argument("--scatter-only", action="store_true",
                      help="Plot gradient projections above the QFIM eigenvalue cutoff, colored by depth.")
    mode.add_argument("--gradient-norm-only", action="store_true",
                      help="Only plot log10 gradient norms, sharing the x limits with the matching circuit archive when available.")
    parser.add_argument("--output-dir", type=Path, help="Override the figure destination.")
    parser.add_argument("--scatter-height", type=float, metavar="INCHES",
                        help="Set the projection figure height before tight cropping to match a companion plot.")
    args = parser.parse_args()
    if args.scatter_height is not None and (not np.isfinite(args.scatter_height) or args.scatter_height <= 0):
        parser.error("--scatter-height requires a positive finite height in inches.")
    if args.output_dir is not None and len(args.archives) != 1 and not args.scatter_only:
        parser.error("--output-dir requires a single input unless using --scatter-only.")

    import matplotlib

    matplotlib.use("Agg")
    projection_sources = []
    for entry in args.archives:
        sources = sorted(entry.glob("qfim_gradient_projections_*.npz")) if entry.is_dir() else [entry]
        if not sources:
            parser.error(f"No paired QFIM projection archives in {entry}")
        for source in sources:
            if args.gradient_norm_only and not source.stem.startswith("gradient_distributions_random_points_"):
                parser.error(f"--gradient-norm-only requires a gradient archive, not {source.name}")
            if source.stem.startswith("qfim_gradient_projections_"):
                projection_sources.append(source)
                continue
            if args.scatter_only:
                parser.error(f"--scatter-only requires paired projection archives, not {source.name}")
            if source.stem.startswith("qfim_random_points_"):
                paths = save_qfim_kde_figures(source, output_dir=args.output_dir, pooled=args.pooled)
            elif source.stem.startswith("gradient_distributions_random_points_"):
                paths = save_gradient_kde_figures(source, output_dir=args.output_dir, norm_only=args.gradient_norm_only)
            else:
                parser.error(f"Unrecognized archive name: {source.name}")
            for path in paths:
                print(path, flush=True)
    if projection_sources:
        for path in save_projection_scatter_comparisons(
                projection_sources, output_dir=args.output_dir, height_inches=args.scatter_height):
            print(path, flush=True)


if __name__ == "__main__":
    main()
