"""Plot synchronized reduced-system purity and energy for both VQE models."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


PURITY_MIN = 1 / 16
UNITARY_PURITY_BOUND = 0.5
ENERGY_ERROR_FLOOR = 1e-12


def _matching_reset_purity(root, archive, layer, trial_ids, energy):
    """Reuse standalone DPQC trajectories only for the same VQE history."""
    from dpqc.dpqc_reset_model import MODEL_ID

    for directory in (root / "purity", root / "figures" / "energy" / "optimization_trajectories"):
        path = directory / "trajectory_data" / f"L{layer:02d}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as saved:
            expected = {
                "model_id": MODEL_ID, "depth": layer, "h_param": archive["h_param"],
                "ground_energy": archive["smallest_eigval"], "trial_ids": trial_ids,
                "step_indices": np.arange(energy.shape[1]),
            }
            if "parameter_bank_id" in archive:
                expected["parameter_bank_id"] = archive["parameter_bank_id"]
            if (all(np.array_equal(saved.get(k), v) for k, v in expected.items())
                    and np.array_equal(saved["energy"], energy)):
                return saved["purity"]
    return None


def _checkpoint_purity(archive, layer, family, last_step, evaluate):
    """Evaluate only the parameter vectors actually retained by older VQE runs."""
    steps = np.asarray(archive["sample_iters"])
    samples = np.asarray(archive[f"L{layer}_theta_samples"])
    num_runs = int(archive["num_runs"])
    if (steps.ndim != 1 or steps.dtype.kind not in "iu" or np.any(steps < 0)
            or np.any(steps > last_step) or np.unique(steps).size != steps.size
            or samples.ndim != 3 or samples.shape[:2] != (num_runs, steps.size)):
        raise ValueError(f"L{layer} invalid VQE parameter checkpoints.")
    states = {int(step): samples[:, i] for i, step in enumerate(steps)}
    initial_key = f"L{layer}_theta_initial"
    if 0 not in states and initial_key in archive:
        states[0] = archive[initial_key]
    final_key = f"L{layer}_theta_final" if family == "dpqc_reset" else f"L{layer}_theta_history"
    if last_step == int(archive["steps"]) and last_step not in states and final_key in archive:
        states[last_step] = archive[final_key]
    if not states:
        raise ValueError(f"L{layer} has no saved VQE parameters.")
    indices = np.asarray(sorted(states), dtype=np.int64)
    values = np.empty((num_runs, indices.size))
    for column, step in enumerate(indices):
        theta = states[step]
        if theta.shape != (num_runs, samples.shape[2]) or not np.isfinite(theta).all():
            raise ValueError(f"L{layer} invalid parameters at step {step}.")
        values[:, column] = evaluate(theta, layer)
    return indices, values


def save_vqe_trajectory_heatmaps(
    archive, *, family, save_dir, energy_traces_by_layer, unitary_runtime=None,
):
    """Plot the current visualizer's VQE histories, including any saved endpoint."""
    if family not in ("dpqc_reset", "unitary_pqc"):
        raise ValueError(f"Unknown VQE family: {family}")
    root = Path(save_dir)
    h_param = float(archive["h_param"])
    trial_ids = archive.get("trial_ids", np.arange(1, int(archive["num_runs"]) + 1))
    step_indices = np.arange(next(iter(energy_traces_by_layer.values())).shape[1])
    trajectories = {}
    evaluate = None
    for layer, energy in energy_traces_by_layer.items():
        purity = archive.get(f"L{layer}_purity_traces")
        if purity is None and family == "dpqc_reset":
            purity = _matching_reset_purity(root, archive, layer, trial_ids, energy)
        purity_steps = step_indices
        if purity is None:
            if evaluate is None:
                from common.tools.plot_random_point_purity import make_purity_batch
                evaluate = make_purity_batch(
                    family, "keep0123", h_param, unitary_runtime=unitary_runtime,
                )
            purity_steps, purity = _checkpoint_purity(
                archive, layer, family, int(step_indices[-1]), evaluate,
            )
            print(f"L={layer}: using {purity_steps.size} saved VQE checkpoints for heatmaps.",
                  flush=True)
        if family == "unitary_pqc":
            if np.any(purity < UNITARY_PURITY_BOUND - 1e-10):
                raise ValueError(f"L{layer} Unitary-PQC purity below 1/2.")
            purity = np.maximum(purity, UNITARY_PURITY_BOUND)
        trajectories[layer] = {
            "trial_ids": trial_ids, "purity": purity, "energy": energy, "purity_steps": purity_steps,
        }

    output_dir = root / "purity"
    outputs = save_optimization_trajectory_heatmaps(
        trajectories, ground_energy=archive["smallest_eigval"], output_dir=output_dir,
        step_indices=step_indices, success_tolerance=archive["tolerance"], h_param=h_param,
    )
    print(f"Saved {2 * len(trajectories)} trajectory heatmaps (PDF and PNG) to {output_dir}",
          flush=True)
    return outputs


def _trajectory_data(trajectory, *, layer, num_steps, ground_energy):
    trial_ids = np.asarray(trajectory["trial_ids"])
    if (trial_ids.ndim != 1 or not trial_ids.size or trial_ids.dtype.kind not in "iu"
            or np.unique(trial_ids).size != trial_ids.size):
        raise ValueError(f"L{layer} trial IDs must be a vector of unique integers.")

    purity_steps = np.asarray(trajectory.get("purity_steps", np.arange(num_steps)))
    if (purity_steps.ndim != 1 or not purity_steps.size or purity_steps.dtype.kind not in "iu"
            or purity_steps[0] < 0 or purity_steps[-1] >= num_steps
            or np.any(purity_steps[1:] <= purity_steps[:-1])):
        raise ValueError(f"L{layer} purity steps must be increasing indices into the energy history.")
    arrays = {}
    for key, count in (("purity", purity_steps.size), ("energy", num_steps)):
        shape = (trial_ids.size, count)
        values = np.asarray(trajectory[key])
        if values.shape != shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"L{layer} {key} must be a finite real array of shape {shape}.")
        arrays[key] = values.astype(np.float64, copy=False)

    purity = arrays["purity"]
    if np.any(purity < PURITY_MIN - 1e-8) or np.any(purity > 1 + 1e-8):
        raise ValueError(f"L{layer} contains purity outside the physical range [1/16, 1].")
    energy_error = np.abs(arrays["energy"] - ground_energy)
    if not np.isfinite(energy_error).all():
        raise ValueError(f"L{layer} contains nonfinite absolute energy errors.")

    best_step = np.argmin(energy_error, axis=1)
    best_error = energy_error[np.arange(trial_ids.size), best_step]
    # Break exact ties by original trial ID. Reuse this order for both figures.
    order = np.lexsort((trial_ids, best_error))
    return trial_ids, purity, energy_error, best_step, best_error, order, purity_steps


def _trial_and_layer_summaries(data, *, layer, success_tolerance):
    trial_ids, purity, error, best_step, best_error, order, purity_steps = data
    column_by_step = {step: column for column, step in enumerate(purity_steps)}
    below_unitary_bound = purity < UNITARY_PURITY_BOUND
    reaches_tolerance = error <= success_tolerance
    has_hit = np.any(reaches_tolerance, axis=1)
    first_hit = np.argmax(reaches_tolerance, axis=1)
    min_purity_column = np.argmin(purity, axis=1)
    below_bound_before_hit = has_hit & np.any(
        below_unitary_bound & (purity_steps < first_hit[:, None]), axis=1
    )
    final_success = reaches_tolerance[:, -1]
    ever_below = np.any(below_unitary_bound, axis=1)

    trials = []
    for rank, row in enumerate(order, start=1):
        best_column = column_by_step.get(best_step[row])
        trials.append({
            "layer": layer,
            "plot_row": rank,
            "original_trial_id": int(trial_ids[row]),
            "num_purity_evaluations": purity_steps.size,
            "initial_purity": purity[row, 0] if purity_steps[0] == 0 else "",
            "min_purity": purity[row, min_purity_column[row]],
            "min_purity_step": int(purity_steps[min_purity_column[row]]),
            "final_purity": purity[row, -1] if purity_steps[-1] == error.shape[1] - 1 else "",
            "num_evaluations_below_unitary_bound": int(np.count_nonzero(below_unitary_bound[row])),
            "initial_energy_error": error[row, 0],
            "best_energy_error": best_error[row],
            "best_energy_error_step": int(best_step[row]),
            "purity_at_best_energy_error": purity[row, best_column] if best_column is not None else "",
            "final_energy_error": error[row, -1],
            "energy_error_success_tolerance": success_tolerance,
            "first_step_within_tolerance": int(first_hit[row]) if has_hit[row] else "",
            "below_unitary_bound_before_first_hit": bool(below_bound_before_hit[row]),
            "final_step_within_tolerance": bool(final_success[row]),
        })

    summary = {
        "layer": layer,
        "num_trials": trial_ids.size,
        "num_purity_evaluations_per_trial": purity_steps.size,
        "purity_steps": ("all" if purity_steps.size == error.shape[1]
                         else " ".join(map(str, purity_steps))),
        "energy_error_success_tolerance": success_tolerance,
        "lowest_observed_purity": float(np.min(purity)),
        "num_trials_ever_below_unitary_bound": int(np.count_nonzero(ever_below)),
        "num_trials_ever_within_tolerance": int(np.count_nonzero(has_hit)),
        "num_trials_below_unitary_bound_before_first_hit": int(np.count_nonzero(below_bound_before_hit)),
        "num_trials_final_step_within_tolerance": int(np.count_nonzero(final_success)),
        "num_final_success_trials_ever_below_unitary_bound": int(np.count_nonzero(final_success & ever_below)),
        "num_final_failure_trials_ever_below_unitary_bound": int(np.count_nonzero(~final_success & ever_below)),
        "num_final_success_trials_below_unitary_bound_before_first_hit": int(
            np.count_nonzero(final_success & below_bound_before_hit)
        ),
    }
    return trials, summary


def _save_heatmap(values, *, metric, layer, h_param, energy_error_vmax, outpath,
                  checkpoint_steps=None):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator

    from common.plot import SAVE_DPI, apply_fontsizes, new_fig_ax, style_axes_for_prx

    is_purity = metric == "purity"
    if is_purity:
        display = values
        norm = Normalize(vmin=PURITY_MIN, vmax=1)
        cmap = "viridis"
        label = r"Purity $\mathrm{Tr}(\rho_S^2)$"
        title = "Reduced-system purity along trajectories"
    else:
        display = np.maximum(values, ENERGY_ERROR_FLOOR)
        norm = LogNorm(vmin=ENERGY_ERROR_FLOOR, vmax=energy_error_vmax)
        cmap = "inferno"
        label = r"Absolute energy error $|E-E_0|$"
        title = "Trial-wise energy error along optimization trajectories"

    num_trials, num_steps = values.shape
    last_step = num_steps - 1
    fig, ax = new_fig_ax(margins={"left": .085, "right": .20, "bottom": .17, "top": .11})
    # Uniform publication dimensions and fixed margins for every metric and depth.
    fig.set_size_inches(9.5, 3.25)
    box = ax.get_position()
    cax = fig.add_axes([.83, box.y0, .018, box.height])

    image = ax.imshow(
        display, norm=norm, cmap=cmap, origin="lower", aspect="auto",
        interpolation="none", extent=(-.5, last_step + .5, .5, num_trials + .5),
    )
    # Steps label cell centers, so the two outer half-cells are visible.
    if checkpoint_steps is None:
        step_ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, last_step)
        ax.set_xticks(step_ticks[(step_ticks >= 0) & (step_ticks <= last_step)])
        ax.set_xlabel("Optimization step")
    else:
        # Columns denote individual observations, never interpolated intervals.
        ticks = np.linspace(0, last_step, min(12, num_steps), dtype=int)
        ax.set_xticks(ticks, labels=checkpoint_steps[ticks])
        ax.set_xlabel("Optimization step (saved checkpoints)")
    trial_ticks = MaxNLocator(nbins=5, integer=True).tick_values(1, num_trials)
    ax.set_yticks(np.unique(np.r_[1, trial_ticks[(trial_ticks > 1) & (trial_ticks <= num_trials)]]))
    ax.set_ylabel("Trial (sorted by best error)")
    condition = rf"$L={layer}$" if h_param is None else rf"$L={layer},\ h={h_param:g}$"
    ax.set_title(f"{title} ({condition})")
    style_axes_for_prx(ax, use_minor_ticks=False, grid=False)
    apply_fontsizes(ax)

    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label(label)
    if is_purity:
        colorbar.set_ticks([PURITY_MIN, .25, UNITARY_PURITY_BOUND, .75, 1])
        colorbar.set_ticklabels(["1/16", "0.25", "0.5", "0.75", "1"])
        cax.axhline(UNITARY_PURITY_BOUND, color="white", linewidth=1.25)
        cax.axhline(UNITARY_PURITY_BOUND, color="black", linewidth=.6, linestyle="--")
    else:
        colorbar.locator = LogLocator(base=10, numticks=6)
        colorbar.minorlocator = NullLocator()
        colorbar.update_ticks()
    apply_fontsizes(cax)
    cax.tick_params(which="both", direction="out")

    # The PDF embeds the native array with no interpolation. Give the PNG at
    # least one rendered pixel per time-step cell, as well as standard text DPI.
    png_dpi = max(SAVE_DPI, math.ceil(num_steps / (box.width * fig.get_figwidth())))
    paths = {suffix: outpath.with_suffix(f".{suffix}") for suffix in ("pdf", "png")}
    try:
        with matplotlib.rc_context({"savefig.bbox": None}):
            fig.savefig(paths["pdf"], dpi=SAVE_DPI)
            fig.savefig(paths["png"], dpi=png_dpi, pil_kwargs={"compress_level": 3})
    finally:
        plt.close(fig)
    return paths


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_optimization_trajectory_heatmaps(
    trajectories, *, ground_energy, output_dir, step_indices, success_tolerance, h_param=None,
):
    """Save two heatmaps per depth and CSVs linking their rows to original trials.

    Supply a mapping of layer counts to dictionaries with ``trial_ids``,
    ``purity`` and ``energy``. Energy retains every step. If only selected
    states are available, ``purity_steps`` selects the matching columns for
    both plots. Sorting, first hits and best errors always use the full
    unfloored energy history.
    """
    step_indices = np.asarray(step_indices)
    if (step_indices.ndim != 1 or step_indices.size < 2 or step_indices.dtype.kind not in "iu"
            or not np.array_equal(step_indices, np.arange(step_indices.size))):
        raise ValueError("Supply consecutive step indices from initialization through the final update.")
    if (not trajectories or any(not isinstance(layer, (int, np.integer)) or layer < 1
                                for layer in trajectories)):
        raise ValueError("Supply trajectories at one or more positive integer depths.")
    ground_energy = float(ground_energy)
    success_tolerance = float(success_tolerance)
    if not np.isfinite(ground_energy) or not np.isfinite(success_tolerance) or success_tolerance <= 0:
        raise ValueError("Ground energy must be finite and the success tolerance must be finite and positive.")

    layer_data = {
        layer: _trajectory_data(
            trajectories[layer], layer=layer, num_steps=step_indices.size, ground_energy=ground_energy,
        )
        for layer in sorted(trajectories)
    }
    if len({data[0].size for data in layer_data.values()}) != 1:
        raise ValueError("Every layer must have the same number of trials.")
    energy_error_vmax = max(
        max(float(np.max(data[2])) for data in layer_data.values()),
        10 * ENERGY_ERROR_FLOOR,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_trials, all_summaries, figure_paths = [], [], {}
    for layer, data in layer_data.items():
        _, purity, energy_error, _, _, order, purity_steps = data
        trial_rows, summary = _trial_and_layer_summaries(data, layer=layer, success_tolerance=success_tolerance)
        summary.update({
            "ground_energy": ground_energy,
            "final_step": int(step_indices[-1]),
            "purity_color_min": PURITY_MIN,
            "purity_color_max": 1,
            "unitary_purity_bound": UNITARY_PURITY_BOUND,
            "energy_error_color_min": ENERGY_ERROR_FLOOR,
            "energy_error_color_max": energy_error_vmax,
        })
        all_trials.extend(trial_rows)
        all_summaries.append(summary)
        checkpoints = None
        if purity_steps.size != step_indices.size:
            checkpoints = purity_steps
            energy_error = energy_error[:, purity_steps]
        figure_paths[layer] = {
            metric: _save_heatmap(
                values[order], metric=metric, layer=layer, h_param=h_param,
                energy_error_vmax=energy_error_vmax,
                checkpoint_steps=checkpoints,
                outpath=output_dir / f"trajectory_{metric}_heatmap_L{layer:02d}",
            )
            for metric, values in (("purity", purity), ("energy_error", energy_error))
        }

    trial_csv = output_dir / "trajectory_trial_order.csv"
    summary_csv = output_dir / "trajectory_layer_summary.csv"
    _write_csv(trial_csv, all_trials)
    _write_csv(summary_csv, all_summaries)
    return {
        "figure_paths": figure_paths,
        "trial_csv": trial_csv,
        "summary_csv": summary_csv,
        "energy_error_vmax": energy_error_vmax,
    }
