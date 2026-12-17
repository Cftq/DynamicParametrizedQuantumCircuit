"""Plot purity distributions at the exact parameter points saved by random QFIM runs."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MODELS = ("unitary_pqc", "dpqc_reset")
KEPT_WIRES = {"keep0123": (0, 1, 2, 3), "keep01234": (0, 1, 2, 3, 4)}
PURITY_ATOL = 1e-12


def make_purity_batch(model, keep_key, h_param, *, unitary_runtime=None):
    """Return a batched Tr(rho^2) evaluator for the selected QFIM subsystem."""
    if keep_key not in KEPT_WIRES:
        raise ValueError(f"Unsupported QFIM subsystem: {keep_key}")
    if model == "unitary_pqc":
        if unitary_runtime is None:
            from unitary_pqc import unitary_pqc_overparam_common as unitary_runtime
            unitary_runtime.configure_unitary_pqc_overparam(h_value=h_param)
        state = (unitary_runtime.rho_keep_sequential_unitary_pqc if keep_key == "keep0123"
                 else unitary_runtime.rho_full_sequential_unitary_pqc)
    elif model == "dpqc_reset":
        from dpqc import dpqc_reset_hessian_runtime as runtime

        state = runtime.reduced_state if keep_key == "keep0123" else runtime.full_state
    else:
        raise ValueError(f"Unknown circuit model: {model}")

    import jax
    import jax.numpy as jnp

    def at_point(theta, layer):
        rho = state(theta, layer)
        return jnp.vdot(rho, rho).real

    return jax.jit(jax.vmap(at_point, in_axes=(0, None)), static_argnums=1)


def purity_distributions(purity, layers, model, keep_key, *, bins=50):
    """Equal trial weights per depth; one discarded reset qubit can at most double the rank per layer."""
    from scipy.special import ndtr

    values = np.asarray(purity)
    layers = np.asarray(layers)
    if (model not in MODELS or keep_key not in KEPT_WIRES or bins < 1
            or layers.ndim != 1 or layers.dtype.kind not in "iu" or np.any(layers < 1)
            or np.unique(layers).size != layers.size or values.ndim != 2 or not values.size
            or values.shape[0] != layers.size or values.dtype.kind not in "iuf" or not np.isfinite(values).all()):
        raise ValueError("Expected finite (layers, trials) purities, distinct positive depths and a supported model/subsystem.")
    if model == "unitary_pqc":
        lower = np.full(layers.size, 0.5 if keep_key == "keep0123" else 1.0)
    else:
        lower = 2.0 ** (-np.minimum(layers, 4).astype(float))
    if np.any(values < lower[:, None] - PURITY_ATOL) or np.any(values > 1 + PURITY_ATOL):
        raise ValueError("Purity is outside the physical range for the selected circuit and subsystem.")
    values = np.clip(values, lower[:, None], 1.0)
    xmin = 2.0 ** -len(KEPT_WIRES[keep_key])
    edges = np.linspace(xmin, 1.0, bins + 1)
    kde_edges = np.unique(np.r_[np.linspace(xmin, 1.0, 513), lower])
    histogram = np.stack([np.histogram(row, edges)[0] for row in values]) / (values.shape[1] * np.diff(edges))
    density = np.zeros((layers.size, kde_edges.size - 1))
    atom = np.full(layers.size, np.nan)
    for index, row in enumerate(values):
        if np.ptp(row) <= PURITY_ATOL:
            atom[index] = row.mean()
            continue
        bandwidth = row.std(ddof=1) * row.size ** (-0.2)
        cdf = ndtr((np.maximum(kde_edges, lower[index])[:, None] - row) / bandwidth)
        mass = np.diff(cdf, axis=0) / (cdf[-1] - cdf[0])
        density[index] = mass.mean(axis=1) / np.diff(kde_edges)
    return dict(purity=values, bin_edges=edges, histogram_density=histogram, kde_edges=kde_edges,
                kde_density=density, point_mass_location=atom, support_min=lower)


def save_purity_figures(stats, layers, directory, stem):
    from matplotlib import colormaps
    from common.plot import new_fig_ax, save_fig

    paths = []
    colors = colormaps["viridis"](np.linspace(0.06, 0.90, len(layers)))
    for method in ("histogram", "kde"):
        fig, ax = new_fig_ax(width="double", outside_legend=True)
        fig.set_figheight(max(fig.get_figheight(), 0.24 * len(layers) + 1))
        for index, (layer, color) in enumerate(zip(layers, colors)):
            if method == "histogram":
                ax.stairs(stats["histogram_density"][index], stats["bin_edges"], baseline=None,
                          color=color, label=str(layer))
            elif np.isfinite(stats["point_mass_location"][index]):
                ax.axvline(stats["point_mass_location"][index], color=color, linestyle=":",
                           zorder=3, label=f"{layer} (point mass)")
            else:
                edges = stats["kde_edges"]
                centers = (edges[:-1] + edges[1:]) / 2
                active = centers >= stats["support_min"][index]
                ax.plot(centers[active], stats["kde_density"][index, active], color=color, label=str(layer))
        ax.set(xlabel=r"Purity $\mathrm{Tr}(\rho^2)$", ylabel="Probability density",
               xlim=(stats["bin_edges"][0], 1), ylim=(0, None))
        if method == "kde" and np.isfinite(stats["point_mass_location"]).all():
            ax.set(yticks=[], ylabel="Point mass (probability 1)")
        ax.legend(title=r"Layers $L$", loc="upper left", bbox_to_anchor=(1.02, 1))
        path = Path(directory) / f"{stem}_{method}.pdf"
        save_fig(fig, ax, str(path), outside_legend=True)
        paths.append(path)
    return paths


def analyze_archive(source, model, h_param, keep_key, *, layers=None, bins=50, batch_size=10,
                    output_dir=None, sample_cache=None, unitary_runtime=None, reuse_saved=False):
    """Read theta in original trial order; write only new purity data and figures."""
    source = Path(source).resolve()
    if source.name != f"qfim_random_points_{keep_key}.npz" or keep_key not in KEPT_WIRES or model not in MODELS:
        raise ValueError(f"Expected a per-keep random QFIM archive for {model}, {keep_key}: {source}")
    if bins < 1 or batch_size < 1:
        raise ValueError("bins and batch_size must be positive.")
    with np.load(source, allow_pickle=False) as archive:
        if (float(archive["h_param"]) != h_param
                or ("ansatz" in archive and archive["ansatz"].item() != model)
                or ("analysis_kind" in archive and archive["analysis_kind"].item() != "random_points")
                or ("keep_key" in archive and archive["keep_key"].item() != keep_key)
                or ("keep_wires" in archive and not np.array_equal(archive["keep_wires"], KEPT_WIRES[keep_key]))):
            raise ValueError(f"{source}: archived model, h or subsystem does not match the request.")
        saved = archive["layers"]
        if (saved.ndim != 1 or not saved.size or saved.dtype.kind not in "iu" or np.any(saved < 1)
                or np.unique(saved).size != saved.size):
            raise ValueError(f"{source}: invalid saved layer list.")
        depths = sorted(saved.tolist() if layers is None else layers)
        if not depths or len(set(depths)) != len(depths) or set(depths) - set(saved.tolist()):
            raise ValueError(f"{source}: select distinct depths from {saved.tolist()}.")
        count = int(archive["num_qfim_samples"])
        if count < 1:
            raise ValueError(f"{source}: empty QFIM sample set.")
        origin = source.relative_to(SRC_DIR.parent) if source.is_relative_to(SRC_DIR.parent) else source
        metadata = dict(layers=depths, num_qfim_samples=count, model=model, h_param=h_param,
                keep_key=keep_key, keep_wires=KEPT_WIRES[keep_key], source_qfim_archive=origin.as_posix(),
                purity_atol=PURITY_ATOL)
        if "trial_ids" in archive:
            ids = archive["trial_ids"]
            if ids.shape != (count,) or np.unique(ids).size != count:
                raise ValueError(f"{source}: trial IDs do not identify the {count} samples.")
            metadata["trial_ids"] = ids
        stem = f"purity_random_points_{model}_h{h_param:g}_{keep_key}"
        if len(depths) != saved.size:
            stem += "_L" + "-".join(map(str, depths))
        purity_dir = Path(output_dir) if output_dir is not None else source.parents[2] / "purity"
        archive_path = purity_dir / f"{stem}.npz"
        evaluate = None
        purity = np.empty((len(depths), count), dtype=np.float64)
        saved_hashes = None
        write_statistics = True
        if reuse_saved and archive_path.is_file():
            with np.load(archive_path, allow_pickle=False) as previous:
                if ({"purity", "theta_sha256", "bin_edges"}.issubset(previous.files)
                        and ("trial_ids" in previous.files) == ("trial_ids" in metadata)
                        and all(np.array_equal(previous.get(key), value) for key, value in metadata.items())):
                    prior = previous["purity"]
                    fingerprints = previous["theta_sha256"]
                    if (prior.shape == purity.shape and prior.dtype == purity.dtype and np.isfinite(prior).all()
                            and fingerprints.shape == (len(depths),)):
                        purity[:] = prior
                        saved_hashes = fingerprints
                        write_statistics = previous["bin_edges"].size != bins + 1
        hashes = []
        for index, depth in enumerate(depths):
            if f"L{depth}_eigs_desc" not in archive.files:
                raise ValueError(f"{source}: no saved random-point QFIM spectrum for L={depth}.")
            theta = archive[f"L{depth}_theta"]
            if theta.shape != (count, 60 * depth) or theta.dtype != np.float64 or not np.isfinite(theta).all():
                raise ValueError(f"{source}: invalid Cartan QFIM points for L={depth}.")
            hashes.append(hashlib.sha256(theta.tobytes()).hexdigest())
            if saved_hashes is not None and saved_hashes[index] == hashes[-1]:
                continue
            write_statistics = True
            key = (model, keep_key, depth, hashes[-1])
            if sample_cache is not None and key in sample_cache:
                purity[index] = sample_cache[key]
                print(f"{model} h={h_param:g} {keep_key} L={depth}: reusing identical theta rows", flush=True)
                continue
            if evaluate is None:
                evaluate = make_purity_batch(model, keep_key, h_param, unitary_runtime=unitary_runtime)
            print(f"{model} h={h_param:g} {keep_key} L={depth}: {count} saved QFIM points", flush=True)
            for start in range(0, count, batch_size):
                rows = slice(start, start + batch_size)
                purity[index, rows] = evaluate(theta[rows], depth)
            if sample_cache is not None:
                sample_cache[key] = purity[index].copy()

    stats = purity_distributions(purity, depths, model, keep_key, bins=bins)
    if write_statistics:
        purity_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive_path, **stats, **metadata, theta_sha256=hashes)
    return [archive_path, *save_purity_figures(stats, depths, purity_dir, stem)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Default: both circuits.")
    parser.add_argument("--h-params", "--h-param", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--keep", choices=KEPT_WIRES, default="keep0123")
    parser.add_argument("--layers", type=int, nargs="+", help="Default: all depths in each archive.")
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, help="Place the new NPZs and PDFs together in this directory.")
    args = parser.parse_args(argv)
    if (args.bins < 1 or args.batch_size < 1 or not np.isfinite(args.h_params).all()
            or len(set(args.h_params)) != len(args.h_params)):
        parser.error("Require positive bins/batch size and distinct finite h values.")
    models = (args.model,) if args.model else MODELS
    jobs = [(model, h_param, SRC_DIR.parent / "figs" / model / "u3_cartan" / f"h_{h_param:g}"
             / "numerical_results" / "qfim" / f"qfim_random_points_{args.keep}.npz")
            for model in models for h_param in args.h_params]
    for _, _, source in jobs:
        if not source.is_file():
            parser.error(f"Missing saved QFIM archive: {source}")

    import matplotlib
    matplotlib.use("Agg")
    sample_cache = {}
    for model, h_param, source in jobs:
        paths = analyze_archive(source, model, h_param, args.keep, layers=args.layers, bins=args.bins,
                                batch_size=args.batch_size, output_dir=args.output_dir, sample_cache=sample_cache)
        print(*paths, sep="\n", flush=True)


if __name__ == "__main__":
    main()
