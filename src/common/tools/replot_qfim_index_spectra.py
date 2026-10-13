"""Regenerate only saved reduced-QFIM eigenvalue-index spectra.

Load only the named plotting functions from the AST, and provide their existing
NumPy/Matplotlib style dependencies. This executes the production plotting
functions without importing a simulator, retraining, or rewriting diagnostics.
Every scatter coordinate is checked against the unmodified saved eigenvalues
before the PDF is saved. Existing all-layer spectrum overlays are also updated.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

# Support both direct script execution and package imports.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

COMMON = Path(__file__).resolve().parents[1]
from common import config_overparam as cfg
from common import plot as style
from common.analysis.qfim.qfim_logdet import load_random_qfim_spectra
from common.plot import (
    DISPLAY_MIN,
    mask_qfim_eigenvalues_for_display,
    set_qfim_eigenvalue_display_limits,
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plotting_namespace(repo_root, family):
    if family != "dpqc_reset":
        raise ValueError(f"Unsupported family: {family}")
    source = repo_root / "src/dpqc/dpqc_reset_visualize_runtime.py"
    names = {"eigenvalue_index_ticks", "save_qfim_eigs_by_index",
             "save_qfim_eigs_by_index_colored_by_layer"}
    tree = ast.parse(source.read_text(encoding="utf-8"))
    selected = [node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != names:
        raise RuntimeError(f"Plotting function interface changed: {source}")
    namespace = {
        "np": np, "matplotlib": matplotlib, "plt": plt, "Path": Path, "Patch": Patch,
        "NP_REAL_DTYPE": np.float64, "NP_INT_DTYPE": np.int64,
        "QFIM_EIG_PLOT_EPS": cfg.QFIM_EIG_PLOT_EPS,
        "QFIM_EIGENVALUE_PLOT_EPS": cfg.QFIM_EIG_PLOT_EPS,
        "QFIM_TRACE_EIGENVALUE_THRESHOLD": cfg.QFIM_EFFECTIVE_RANK_THRESHOLD,
        "METRIC_COLORS": {"qfim": "#0072B2"},
        "mask_qfim_eigenvalues_for_display": mask_qfim_eigenvalues_for_display,
        "set_qfim_eigenvalue_display_limits": set_qfim_eigenvalue_display_limits,
        "new_fig_ax": style.new_fig_ax,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def _coordinates(arrays):
    parts = []
    for raw in arrays:
        keep = np.isfinite(raw) & (raw >= DISPLAY_MIN)
        indices = np.broadcast_to(np.arange(1, raw.shape[1] + 1), raw.shape)
        parts.append(np.column_stack((indices[keep], raw[keep])))
    return np.concatenate(parts)


def _sort_coordinates(values):
    return values[np.lexsort((values[:, 1], values[:, 0]))]


def verify_scatter(ax, arrays):
    expected = _coordinates(arrays)
    parts = []
    for collection in ax.collections:
        offsets = np.ma.asarray(collection.get_offsets()).filled(np.nan)
        if offsets.size:
            parts.append(offsets[np.isfinite(offsets).all(axis=1)])
    actual = np.concatenate(parts) if parts else np.empty((0, 2))
    np.testing.assert_array_equal(_sort_coordinates(actual), _sort_coordinates(expected))
    assert ax.get_yscale() == "log"
    assert np.all(actual[:, 1] >= DISPLAY_MIN)
    return {"plotted_points": len(actual),
            "raw_entries": sum(values.size for values in arrays),
            "minimum_plotted_eigenvalue": float(actual[:, 1].min()) if len(actual) else None,
            "maximum_original_index": int(actual[:, 0].max()) if len(actual) else None,
            "exact_coordinate_match": True}


def prepare_cases(root, families, h_values):
    cases = []
    for family in families:
        if family != "dpqc_reset":
            raise ValueError(f"Unsupported family: {family}")
        for h in h_values:
            base = root / f"figs/{family}/u3_cartan/h_{h:g}"
            sys.path.insert(0, str(root / "src/dpqc"))
            from dpqc_reset_model import _validate_model_metadata
            _validate_model_metadata(base, h, require_vqe_archive=False)
            source = base / "numerical_results/qfim/qfim_random_points_keep0123.npz"
            data = load_random_qfim_spectra(source, expected_h_param=h,
                                          parameters_per_layer=60)
            eigs_dir = base / "figures/qfim/qfim_eigs"
            overlay = eigs_dir / "qfim_eigs_by_index_layers_reduced_keep_0123.pdf"
            cases.append({"family": family, "h": h, "source": source,
                          "source_sha256": sha256(source), "data": data["eigenvalues_by_layer"],
                          "output_dir": eigs_dir / "reduced_keep_0123",
                          "overlay": overlay if overlay.is_file() else None})
    return cases


def render_case(root, case):
    namespace = plotting_namespace(root, case["family"])
    audits, arrays = [], []

    def checked_save(fig, ax, output, **kwargs):
        record = verify_scatter(ax, arrays)
        record["path"] = Path(output).relative_to(root).as_posix()
        style.save_fig(fig, ax, output, **kwargs, save_png=False, save_pdf=True)
        record["sha256"] = sha256(output)
        audits.append(record)

    namespace["save_fig"] = checked_save
    layers = sorted(case["data"])
    for layer in layers:
        raw = case["data"][layer]
        original = raw.copy()
        arrays[:] = [raw]
        name = "save_qfim_eigs_by_index"
        namespace[name](raw, title=f"QFIM eigenvalues at {raw.shape[0]} random points (L={layer}, reduced keep=(0,1,2,3))",
                        outpath=str(case["output_dir"] / f"L{layer}_reduced_0123.pdf"))
        np.testing.assert_array_equal(raw, original)
    if case["overlay"] is not None:
        arrays[:] = [case["data"][layer] for layer in layers]
        name = "save_qfim_eigs_by_index_colored_by_layer"
        namespace[name](case["data"], layers, title="QFIM eigenvalues at random points (reduced keep=(0,1,2,3))",
                        outpath=str(case["overlay"]))
    assert sha256(case["source"]) == case["source_sha256"]
    return {"family": case["family"], "h": case["h"], "layers": layers,
            "source": case["source"].relative_to(root).as_posix(),
            "source_sha256": case["source_sha256"], "figures": audits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=COMMON.parents[1])
    parser.add_argument("--family", choices=("dpqc_reset",), default="dpqc_reset")
    parser.add_argument("--h-param", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    families = (args.family,)
    if not all(np.isfinite(h) for h in args.h_param):
        parser.error("h values must be finite")
    cases = prepare_cases(root, families, args.h_param)
    total = sum(len(case["data"]) + (case["overlay"] is not None) for case in cases)
    print(f"Validated inputs for {len(cases)} cases, {total} PDFs; display criterion lambda >= {DISPLAY_MIN:g}.", flush=True)
    if args.dry_run:
        return
    report = {"display_minimum": DISPLAY_MIN, "criterion": "finite eigenvalue >= display_minimum (inclusive)",
              "original_eigenvalue_indices_preserved": True,
              "rank_analysis_threshold_unchanged": float(cfg.QFIM_EFFECTIVE_RANK_THRESHOLD), "cases": []}
    for case in cases:
        report["cases"].append(render_case(root, case))
        print(f"{case['family']} h={case['h']:g}: {len(report['cases'][-1]['figures'])} PDFs verified and saved.", flush=True)
    report["figure_count"] = total
    destination = root / "tmp/qfim_display_cutoff/coordinate_validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("All rendered scatter coordinates match the original eigenvalue indices and retained raw values.")


if __name__ == "__main__":
    main()
