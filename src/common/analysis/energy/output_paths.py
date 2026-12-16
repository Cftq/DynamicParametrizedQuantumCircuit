"""Shared folders for energy figures and their companion statistics.

Numerical input archives under ``numerical_results/energy`` keep their original
locations. These rules apply to files written beneath ``figures/energy``.
"""

from pathlib import Path


def energy_output_category(filename):
    """Return a known energy output's folder, or ``None`` for an unknown name."""
    name = Path(filename).name
    if name.startswith(("best_energy_", "success_probability_multiple_tolerances_best_recorded_energy")):
        return "best_energy"
    if name.startswith(("gap_normalized_", "final_gap_normalized_", "success_probability_multiple_tolerances_gap_normalized")):
        return "gap_normalized"
    if name.startswith(("convergence_", "vqe_convergence_time_")):
        return "convergence"
    if name.startswith(("mean_energy_history_heatmap", "mean_energy_error_history_heatmap", "vqe_loss_heatmap_")):
        return "heatmap"
    if name.startswith("vqe_stopping_"):
        return "stopping"
    if name.startswith("final_theta_"):
        return "parameters"
    if name.startswith("final_energy_error"):
        return "final_energy"
    if name.startswith(("success_probability_", "success_rate")):
        return "success_probability"
    if name.startswith(("loss_history", "grad_norm_history", "energy_error_history_")):
        return "history"
    return None


def energy_output_path(energy_root, filename):
    """Create the category folder and return a path beneath an energy root."""
    if Path(filename).name != str(filename):
        raise ValueError("Energy output filenames must not contain a directory.")
    category = energy_output_category(filename)
    if category is None:
        raise ValueError(f"Unknown energy output filename: {filename!r}")
    path = Path(energy_root) / category / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
