"""Read and display optimizer stopping metadata without a quantum runtime."""

from pathlib import Path

import numpy as np


HISTORY_TAIL_NOTE = "Stopped runs retain their terminal values"


def load_stopping_metadata(archive, layers, *, num_runs, optimizer_steps):
    """Accept legacy fixed-budget archives and validate new per-run metadata.

    Stop steps count completed updates, so the legacy unitary pre-update
    history can have its final stored sample at ``optimizer_steps - 1``.
    A partial set of fields is an invalid archive, never a legacy fallback.
    """
    layers = tuple(int(layer) for layer in layers)
    fields = [f"L{layer}_{suffix}" for layer in layers
              for suffix in ("stop_steps", "stopped_early")]
    present = [field in archive for field in fields]
    has_metadata = any(present)
    if has_metadata and not all(present):
        missing = [field for field, exists in zip(fields, present) if not exists]
        raise ValueError("Incomplete VQE stopping metadata: " + ", ".join(missing))
    stops, early = {}, {}
    for layer in layers:
        if has_metadata:
            step_values = np.asarray(archive[f"L{layer}_stop_steps"])
            flags = np.asarray(archive[f"L{layer}_stopped_early"])
            if (step_values.shape != (num_runs,)
                    or step_values.dtype.kind not in "iu"
                    or np.any(step_values < 0)
                    or np.any(step_values > optimizer_steps)):
                raise ValueError(f"L{layer}_stop_steps must contain one integer in [0, steps] per run.")
            if flags.shape != (num_runs,) or flags.dtype.kind != "b":
                raise ValueError(f"L{layer}_stopped_early must contain one boolean per run.")
            if not np.array_equal(flags, step_values < optimizer_steps):
                raise ValueError(f"L{layer} stopping steps and early-stop flags disagree.")
            stops[layer] = step_values.astype(np.int64, copy=True)
            early[layer] = flags.copy()
        else:
            stops[layer] = np.full(num_runs, optimizer_steps, dtype=np.int64)
            early[layer] = np.zeros(num_runs, dtype=np.bool_)
    return {
        "has_metadata": has_metadata,
        "stop_steps_by_layer": stops,
        "stopped_early_by_layer": early,
        "has_early_stops": any(np.any(flags) for flags in early.values()),
        "optimizer_steps": int(optimizer_steps),
    }


def history_xlabel(stopping, label="Iterations"):
    """Keep the tail policy visible even when figure titles are disabled."""
    return label + ("\n" + HISTORY_TAIL_NOTE if stopping["has_early_stops"] else "")


def write_stopping_outputs(stopping, figure_dir, *, source_archive=None):
    """Save actual update counts and a mean/min/max figure for new archives."""
    if not stopping["has_metadata"]:
        return None
    from common.plot import new_fig_ax, save_fig
    layers = np.asarray(sorted(stopping["stop_steps_by_layer"]), dtype=np.int64)
    steps = np.stack([stopping["stop_steps_by_layer"][int(layer)] for layer in layers])
    early = np.stack([stopping["stopped_early_by_layer"][int(layer)] for layer in layers])
    counts = np.count_nonzero(early, axis=1)
    directory = Path(figure_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "vqe_stopping_statistics.npz"
    np.savez_compressed(
        output, layers=layers, stop_steps=steps, stopped_early=early,
        stopped_early_counts=counts, mean_stop_steps=steps.mean(axis=1),
        min_stop_steps=steps.min(axis=1), max_stop_steps=steps.max(axis=1),
        optimizer_steps=np.asarray(stopping["optimizer_steps"], dtype=np.int64),
        history_tail_policy=np.asarray("hold_terminal_state"),
        stop_steps_axis_order=np.asarray("layer,run"),
        source_archive=np.asarray("" if source_archive is None else str(source_archive)),
    )
    fig, ax = new_fig_ax(outside_legend=False, width="double")
    ax.plot(layers, steps.mean(axis=1), "o-", label="Mean")
    ax.plot(layers, steps.min(axis=1), "v--", label="Minimum")
    ax.plot(layers, steps.max(axis=1), "^--", label="Maximum")
    ax.axhline(stopping["optimizer_steps"], color="0.5", linestyle=":", label="Step budget")
    ax.set_xlabel("Number of layers (early stops / runs)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"{layer}\n({count}/{steps.shape[1]})" for layer, count in zip(layers, counts)])
    ax.set_ylabel("Completed optimization steps")
    ax.set_ylim(bottom=0)
    ax.legend()
    figure = directory / "vqe_stopping_steps.pdf"
    save_fig(fig, ax, str(figure), outside_legend=False)
    return {"statistics_path": output, "figure_path": figure}
