"""Render first-passage figures from saved VQE histories without a quantum runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.analysis.energy.convergence_time import generate_convergence_time_outputs
from common.analysis.energy.vqe_stopping_results import load_stopping_metadata


def _scalar(value, *, name: str, integer: bool = False):
    value = np.asarray(value)
    if (value.shape != () or value.dtype.kind not in "iuf"
            or not np.isfinite(value)):
        raise ValueError(f"{name} must be one finite real scalar.")
    if integer and (value.dtype.kind not in "iu" or value <= 0):
        raise ValueError(f"{name} must be a positive integer scalar.")
    return int(value.item()) if integer else float(value.item())


def _validate_model(family: str, h_root: Path, archive_path: Path, h_param: float):
    """Reuse the model checks used by the existing energy-only visualizers."""
    if family == "dpqc_reset":
        from dpqc.dpqc_reset_model import _validate_model_metadata
        _validate_model_metadata(h_root, h_param, require_vqe_archive=True)
        return

    from unitary_pqc.unitary_pqc_energy_results import load_unitary_final_energies
    load_unitary_final_energies(archive_path, expected_h_param=h_param)


def run_saved_convergence_visualization(
    *, family: str, h_param: float, tolerances=None, root=None,
) -> dict:
    """Save cumulative attainment figures for each energy-error tolerance.

    ``root`` is the project/output root and defaults to the working directory.
    Trial counts, step budgets, ground energies, and stopping times come from
    the archive, independently of the current optimization configuration.
    New Unitary-PQC archives contain a separately evaluated terminal energy;
    it is appended at the optimizer endpoint. Legacy archives retain their
    actual stored time range, without inferring an unobserved final update.
    """
    if family not in {"dpqc_reset", "unitary_pqc"}:
        raise ValueError("family must be 'dpqc_reset' or 'unitary_pqc'.")
    selected_h = _scalar(h_param, name="h_param")
    output_root = Path.cwd() if root is None else Path(root).expanduser().resolve()
    h_root = output_root / "figs" / family / "u3_cartan" / f"h_{selected_h}"
    results_dir = h_root / "numerical_results" / "energy"
    figure_dir = h_root / "figures" / "energy"
    filename = (
        "vqe_optimization_histories.npz" if family == "dpqc_reset"
        else "vqe_optimization_results.npz"
    )
    source_archive = results_dir / filename
    _validate_model(family, h_root, source_archive, selected_h)

    with np.load(source_archive, allow_pickle=False) as archive:
        saved_h = _scalar(archive["h_param"], name="VQE h_param")
        if saved_h != selected_h:
            raise ValueError(f"VQE h_param mismatch: {saved_h} != {selected_h}.")
        ground_energy = _scalar(archive["smallest_eigval"], name="VQE smallest_eigval")
        steps = _scalar(archive["steps"], name="VQE steps", integer=True)
        runs = _scalar(archive["num_runs"], name="VQE num_runs", integer=True)
        layers_key = "vqe_layers" if family == "dpqc_reset" else "layers"
        layers = np.asarray(archive[layers_key])
        if (layers.ndim != 1 or layers.size == 0 or layers.dtype.kind not in "iu"
                or np.any(layers <= 0) or np.unique(layers).size != layers.size):
            raise ValueError(f"VQE {layers_key} must contain unique positive integers.")
        stopping = load_stopping_metadata(
            archive, layers, num_runs=runs, optimizer_steps=steps,
        )
        final_fields = [f"L{int(layer)}_final_energies" in archive for layer in layers]
        if any(final_fields) and not all(final_fields):
            raise ValueError("VQE final-energy arrays must be present for all layers or none.")

        histories = {}
        history_length = None
        appended_endpoint = False
        for raw_layer in layers:
            layer = int(raw_layer)
            key = f"L{layer}_energy_traces"
            history = np.asarray(archive[key])
            if (history.ndim != 2 or history.shape[0] != runs
                    or history.shape[1] not in (steps, steps + 1)
                    or history.dtype.kind not in "iuf"):
                raise ValueError(
                    f"VQE {key} must be a real array with {runs} runs and "
                    f"{steps} or {steps + 1} stored energies per run."
                )
            if history_length is not None and history.shape[1] != history_length:
                raise ValueError("VQE energy history lengths must match across layers.")
            history_length = history.shape[1]
            history = np.asarray(history, dtype=np.float64)
            if family == "unitary_pqc" and all(final_fields):
                endpoint = np.asarray(archive[f"L{layer}_final_energies"], dtype=np.float64)
                if history.shape[1] == steps:
                    history = np.column_stack((history, endpoint))
                    appended_endpoint = True
                elif not np.array_equal(history[:, -1], endpoint):
                    raise ValueError(f"L{layer} final energy disagrees with its saved endpoint.")
            histories[layer] = history

    statistics_path = results_dir / "vqe_convergence_time_statistics.npz"
    statistics = generate_convergence_time_outputs(
        histories, layers, ground_energy=ground_energy, tolerances=tolerances,
        num_runs=runs, optimizer_steps=steps,
        stop_steps_by_layer=stopping["stop_steps_by_layer"],
        figure_dir=figure_dir, statistics_outpath=statistics_path,
        metadata={
            "h_param": selected_h,
            "architecture": family,
            "source_archive": str(source_archive.resolve()),
            "source_num_stored_energy_samples": history_length,
            "source_has_stopping_metadata": stopping["has_metadata"],
            "appended_saved_optimizer_endpoint": appended_endpoint,
        },
    )
    threshold_text = ", ".join(f"{float(value):g}" for value in statistics["tolerances"])
    print(f"Convergence energy-error thresholds: {threshold_text}")
    print(f"Saved convergence figures to: {figure_dir}")
    print(f"Saved convergence statistics to: {statistics_path}")
    return {
        "statistics": statistics,
        "figure_dir": figure_dir,
        "statistics_path": statistics_path,
        "source_archive": source_archive,
    }
