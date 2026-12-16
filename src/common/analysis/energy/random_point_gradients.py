"""Loss-gradient distributions at the parameter points saved by QFIM runs."""

from pathlib import Path

import numpy as np


def make_qfim_projection_batch(model, keep_key, layer, h_param, *, eig_sum_eps, jvp_chunk):
    """Evaluate paired eigenvalues and absolute energy slopes at supplied points only."""
    if keep_key not in ("keep0123", "keep01234"):
        raise ValueError("Use a per-keep random-point QFIM archive (keep0123 or keep01234).")
    if model == "unitary_pqc":
        from unitary_pqc import unitary_pqc_overparam_common as runtime

        runtime.configure_unitary_pqc_overparam(h_value=h_param)
        energy = runtime.make_energy_fn_for_layer(layer)

        def state(theta):
            if keep_key == "keep01234":
                return runtime.statevector_sequential_unitary_pqc(theta, num_layers=layer)
            return runtime.rho_keep_sequential_unitary_pqc(theta, num_layers=layer)
    elif model == "dpqc_reset":
        from dpqc import dpqc_reset_hessian_runtime as runtime

        energy = runtime.make_energy_function(layer, h_param)
        density = runtime.reduced_state if keep_key == "keep0123" else runtime.full_state
        def state(theta):
            return density(theta, layer)
    else:
        raise ValueError(f"Unknown circuit model: {model}")

    import jax
    from common.numerics.qfim import (
        make_mixed_state_qfim_fn, make_pure_state_qfim_fn, qfim_gradient_components,
    )

    if model == "unitary_pqc" and keep_key == "keep01234":
        qfim = make_pure_state_qfim_fn(state)
    else:
        qfim = make_mixed_state_qfim_fn(jax.jit(state), eig_sum_eps=eig_sum_eps, jvp_chunk=jvp_chunk)
    gradient = jax.grad(energy)

    def at_point(theta):
        return qfim_gradient_components(qfim(theta), gradient(theta))

    return jax.jit(lambda points: jax.lax.map(at_point, points))


def compute_qfim_projection_distribution(eigenvalues, abs_components, *, bins=50):
    """Mean per-point joint probability mass, indexed [eigenvalue bin, slope bin]."""
    eigenvalues = np.asarray(eigenvalues)
    abs_components = np.asarray(abs_components)
    if (bins < 1 or eigenvalues.ndim != 2 or not eigenvalues.size
            or eigenvalues.shape != abs_components.shape):
        raise ValueError("Expected paired (points, directions) arrays and positive bins.")
    linear_width = 1e-12

    def bin_edges(values):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("QFIM eigenvalues and absolute gradient components must be finite and nonnegative.")
        maximum = max(values.max(), 10 * linear_width)
        upper = max(maximum, 10.0 ** np.ceil(np.log10(maximum)))
        if bins == 1:
            return np.array([0.0, upper])
        return np.r_[0.0, np.geomspace(linear_width, upper, bins)]

    counts, eigenvalue_edges, component_edges = np.histogram2d(
        eigenvalues.ravel(), abs_components.ravel(), bins=(bin_edges(eigenvalues), bin_edges(abs_components)),
    )
    return dict(lambda_edges=eigenvalue_edges, projection_edges=component_edges,
                mean_probability=counts / eigenvalues.size, linear_threshold=linear_width)


def save_qfim_projection_figure(stats, path, *, title):
    from matplotlib.colors import LogNorm
    from common.plot import new_fig_ax, save_fig

    probability = stats["mean_probability"]
    fig, ax = new_fig_ax(width="double")
    ax.set_xscale("symlog", linthresh=stats["linear_threshold"])
    ax.set_yscale("symlog", linthresh=stats["linear_threshold"])
    ax.xaxis.get_major_locator().set_params(numticks=6)
    ax.yaxis.get_major_locator().set_params(numticks=6)
    mesh = ax.pcolormesh(stats["lambda_edges"], stats["projection_edges"],
                         np.ma.masked_equal(probability.T, 0), shading="flat", cmap="viridis",
                         norm=LogNorm(vmin=min(0.1, probability[probability > 0].min()), vmax=1),
                         rasterized=True)
    fig.colorbar(mesh, ax=ax, label="Mean probability per bin")
    ax.set(xlabel=r"QFIM eigenvalue $\lambda_k$", ylabel=r"Projected energy gradient $|c_k|$", title=title)
    save_fig(fig, ax, str(path), save_pdf=True)


def compute_gradient_distributions(gradients_by_layer, *, bins=50):
    """Equal point weights; exact zeros retain separate mass outside log space."""
    if not gradients_by_layer or bins < 1:
        raise ValueError("Expected gradients for at least one depth and positive bins.")
    layers = sorted(gradients_by_layer)
    stats = {"layers": np.asarray(layers)}
    norms, components, shapes = [], [], []
    for layer in layers:
        gradient = np.asarray(gradients_by_layer[layer], dtype=np.float64)
        if gradient.ndim != 2 or not gradient.size or not np.isfinite(gradient).all():
            raise ValueError(f"L{layer}: expected finite gradients shaped (points, parameters).")
        norm = np.linalg.norm(gradient, axis=1)
        stats[f"L{layer}_gradient"] = gradient
        stats[f"L{layer}_gradient_norm"] = norm
        norms.append(norm)
        components.append(np.abs(gradient))
        shapes.append(gradient.shape)
    stats["num_points_by_layer"], stats["num_parameters_by_layer"] = np.asarray(shapes).T
    for metric, values in (("norm", norms), ("abs_component", components)):
        logs = [np.log10(array[array > 0]) for array in values]
        nonempty = [array for array in logs if array.size]
        low = np.floor(min(array.min() for array in nonempty)) if nonempty else -0.5
        high = np.ceil(max(array.max() for array in nonempty)) if nonempty else 0.5
        if low == high:
            low, high = low - 0.5, high + 0.5
        edges = np.linspace(low, high, bins + 1)
        stats[f"{metric}_bin_edges"] = edges
        stats[f"{metric}_density"] = np.stack([
            np.histogram(log_values, bins=edges)[0] / (array.size * np.diff(edges))
            for array, log_values in zip(values, logs)
        ])
        stats[f"{metric}_zero_fraction"] = np.asarray([
            1 - log_values.size / array.size for array, log_values in zip(values, logs)
        ])
    return stats


def save_gradient_distribution_figures(stats, output_dir, *, keep_key, title=None):
    from matplotlib import colormaps
    from common.plot import new_fig_ax, save_fig

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = stats["layers"]
    colors = colormaps["viridis"](np.linspace(0.05, 0.9, layers.size))
    for metric, xlabel, ylabel in (
        ("norm", r"$\log_{10}\left\|\nabla_{\theta} E\right\|_2$", "Probability density"),
        ("abs_component", r"$\log_{10}|\partial E / \partial\theta_j|$", "Mean probability density"),
    ):
        fig, ax = new_fig_ax(width="double")
        if layers.size > 8:
            fig.set_size_inches(fig.get_figwidth(), max(fig.get_figheight(), 0.27 * layers.size + 0.9))
        edges = stats[f"{metric}_bin_edges"]
        for index, layer in enumerate(layers):
            ax.stairs(stats[f"{metric}_density"][index], edges, label=rf"$l={layer}$",
                      color=colors[index], linestyle="-", baseline=None)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(edges[0], edges[-1]), ylim=(0, None))
        if title is not None:
            ax.set_title(title)
        ax.legend(loc="upper left")
        if np.any(stats[f"{metric}_zero_fraction"] > 0):
            ax.text(1.02, 0, "Zero mass in NPZ", transform=ax.transAxes, fontsize="small")
        path = output_dir / f"gradient_{metric}_log10_histogram_random_points_{keep_key}.pdf"
        save_fig(fig, ax, str(path), save_pdf=True)