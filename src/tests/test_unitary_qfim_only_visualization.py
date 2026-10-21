"""Normal QFIM visualization needs no HS or Hessian inputs or output state."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def qfim_visualizer(monkeypatch, tmp_path):
    from unitary_pqc import unitary_pqc_overparam_visualize as visualize

    # Deliberately omit all HS/Hessian paths and arrays. The ordinary QFIM
    # loaders and renderers must work without those optional analyses.
    state = SimpleNamespace(
        h_param=0.1, qfim_results_dir=tmp_path / "numerical_results" / "qfim",
        qfim_fig_dir=tmp_path / "figures" / "qfim",
        qfim_eigs_dir=tmp_path / "figures" / "qfim" / "eigs",
        qfim_eigs_reduced_0123_dir=tmp_path / "figures" / "qfim" / "eigs" / "reduced",
        qfim_eigs_pure_dir=tmp_path / "figures" / "qfim" / "eigs" / "pure",
        layer_list=[1, 2], num_runs=2, sample_iters=np.array([0, 1000]),
    )
    monkeypatch.setattr(visualize, "upqc", state)

    def forbidden_hessian(*args, **kwargs):
        pytest.fail("Normal QFIM visualization must not load or render Hessian results")

    monkeypatch.setattr(visualize, "_load_random_hessian_results", forbidden_hessian)
    monkeypatch.setattr(visualize, "_plot_random_hessian_results", forbidden_hessian)
    return visualize, state


def _record_plots(monkeypatch, visualize, names):
    calls = []

    def recorder(name):
        def record(*args, **kwargs):
            calls.append((name, kwargs))
        return record

    for name in names:
        monkeypatch.setattr(visualize, name, recorder(name))
    return calls


def test_random_qfim_loads_and_plots_without_hs_or_hessian(monkeypatch, qfim_visualizer):
    visualize, state = qfim_visualizer
    metadata_reads, spectrum_reads = [], []

    def load_metadata(path):
        metadata_reads.append(Path(path).name)
        assert Path(path).name == "qfim_random_points_keep0123.npz"
        return {
            "layers": np.array([1, 2]), "num_qfim_samples": np.array(2),
            "qfim_sample_seed_base": np.array(47), "red_jvp_chunk": np.array(8),
        }

    spectra = {
        layer: np.tile(np.linspace(1.0, 0.01, 60 * layer), (2, 1))
        for layer in (1, 2)
    }

    def load_spectra(keep_key, *, expected_layers, expected_num_samples):
        spectrum_reads.append(keep_key)
        assert expected_layers == [1, 2]
        assert expected_num_samples == 2
        return spectra

    monkeypatch.setattr(visualize, "_load_required_result", load_metadata)
    monkeypatch.setattr(visualize, "_load_canonical_random_qfim_eigenvalues", load_spectra)
    rank_calls = []

    def plot_rank(**kwargs):
        rank_calls.append(kwargs)
        return {"rank_figures": "retained"}

    monkeypatch.setattr(visualize, "run_unitary_qfim_rank_visualization", plot_rank)
    calls = _record_plots(monkeypatch, visualize, (
        "_plot_qfim_eigenvalues_by_index", "_plot_qfim_eigenvalues_by_index_all_layers",
        "_plot_random_qfim_trace_by_layer", "_plot_random_qfim_shannon_entropy_by_layer",
        "_plot_spectral_count_by_layer",
    ))
    visualize._load_random_qfim_results()
    visualize._plot_random_qfim_results(rank_threshold=1e-10)

    assert metadata_reads == ["qfim_random_points_keep0123.npz"]
    assert spectrum_reads == ["keep0123", "keep01234"]
    assert rank_calls[0]["rank_threshold"] == 1e-10
    assert state.qfim_rank_result == {"rank_figures": "retained"}
    assert Counter(name for name, _ in calls) == {
        "_plot_qfim_eigenvalues_by_index": 4,
        "_plot_qfim_eigenvalues_by_index_all_layers": 2,
        "_plot_random_qfim_trace_by_layer": 2,
        "_plot_random_qfim_shannon_entropy_by_layer": 2,
        "_plot_spectral_count_by_layer": 2,
    }
    for keep_key in spectrum_reads:
        for layer in (1, 2):
            np.testing.assert_array_equal(state.qfim_eigs_by_keep[keep_key][layer], spectra[layer])
            np.testing.assert_allclose(
                state.qfim_trace_random_by_keep[keep_key][layer], spectra[layer].sum(axis=-1),
            )
    assert all(Path(kwargs["outpath"]).is_relative_to(state.qfim_fig_dir) for _, kwargs in calls)


def test_optimization_path_loads_and_plots_without_hs(monkeypatch, qfim_visualizer):
    visualize, state = qfim_visualizer
    spectrum_reads = []
    spectra = {
        layer: np.tile(np.linspace(1.0, 0.01, 60 * layer), (2, 2, 1))
        for layer in (1, 2)
    }

    def load_spectra(keep_key, *, expected_layers, expected_sample_iters, expected_num_runs):
        spectrum_reads.append(keep_key)
        assert expected_layers == [1, 2]
        assert expected_num_runs == 2
        np.testing.assert_array_equal(expected_sample_iters, [0, 1000])
        return spectra, np.array([0, 1000])

    monkeypatch.setattr(visualize, "_load_canonical_qfim_eigenvalue_history", load_spectra)
    monkeypatch.setattr(
        visualize, "_load_required_result",
        lambda *args, **kwargs: pytest.fail("Only canonical QFIM history archives are needed"),
    )
    names = (
        "_plot_qfim_trace_history_by_iteration", "_plot_flattened_qfim_trace_by_layer",
        "_plot_qfim_shannon_entropy_history_by_iteration",
        "_plot_flattened_qfim_shannon_entropy_by_layer", "_plot_spectral_count_by_layer",
    )
    calls = _record_plots(monkeypatch, visualize, names)
    visualize._load_optimization_path_results()
    visualize._plot_optimization_path_results()

    assert spectrum_reads == ["keep0123", "keep01234"]
    assert Counter(name for name, _ in calls) == {name: 2 for name in names}
    for keep_key in spectrum_reads:
        for layer in (1, 2):
            np.testing.assert_array_equal(
                state.qfim_eigs_history_by_keep[keep_key][layer], spectra[layer],
            )
            np.testing.assert_allclose(
                state.qfim_trace_history_by_keep[keep_key][layer], spectra[layer].sum(axis=-1),
            )
    assert all(Path(kwargs["outpath"]).is_relative_to(state.qfim_fig_dir) for _, kwargs in calls)


@pytest.mark.parametrize("family", ["unitary_pqc", "dpqc_reset"])
@pytest.mark.parametrize("selection,expected", [
    ({}, ["qfim"]), ({"metrics": ("hessian",)}, ["hessian"]),
    ({"metrics": ("qfim", "hessian")}, ["qfim", "hessian"]),
])
def test_path_rank_default_only_loads_qfim_and_explicit_hessian_still_works(
    monkeypatch, tmp_path, family, selection, expected,
):
    from common.optimization_path import plot_optimization_path_rank as ranks

    loaded, written = [], []

    def load(root, selected_family, h_param, metric, **kwargs):
        loaded.append(metric)
        assert selected_family == family
        assert metric in expected
        return {1: np.array([[1, 2]])}, np.array([0, 1000]), tmp_path / metric, {}

    def write(*args, metric, **kwargs):
        written.append(metric)
        # All selected data must be validated before writing any output.
        assert loaded == expected
        return {"figure": tmp_path / metric / "rank.pdf"}

    monkeypatch.setattr(ranks, "load_path_ranks", load)
    monkeypatch.setattr(ranks, "write_rank_outputs", write)
    result = ranks.render_optimization_path_ranks(
        family=family, h_param=0.1, repo_root=tmp_path, **selection,
    )
    assert loaded == written == expected
    assert list(result["outputs"]) == expected
    assert result["skipped"] == {}


@pytest.mark.parametrize("options,expected", [
    ([], ["qfim"]), (["--metric", "hessian"], ["hessian"]),
    (["--metric", "both"], ["qfim", "hessian"]),
])
def test_path_rank_cli_defaults_to_qfim(monkeypatch, tmp_path, options, expected):
    from common.optimization_path import plot_optimization_path_rank as ranks

    loaded = []

    def load(root, family, h_param, metric, **kwargs):
        loaded.append(metric)
        assert metric in expected
        return {1: np.array([[1, 2]])}, np.array([0, 1000]), tmp_path / metric, {}

    monkeypatch.setattr(ranks, "load_path_ranks", load)
    monkeypatch.setattr(ranks, "write_rank_outputs", lambda *args, **kwargs: {})
    ranks.main(["--h-param", "0.1", "--repo-root", str(tmp_path), *options])
    assert loaded == expected


def test_explicit_unitary_hessian_visualization_remains_independent(monkeypatch, tmp_path):
    from common.analysis.hessian import unitary_pqc_hessian_results as archives
    from unitary_pqc import unitary_pqc_overparam_visualize as visualize

    results_dir, figures_dir = tmp_path / "saved_hessian", tmp_path / "figures"
    args = visualize._parse_cli_args([
        "--hessian-only", "--h-param", "0.5",
        "--hessian-results-dir", str(results_dir),
        "--hessian-figures-dir", str(figures_dir),
    ])
    assert args.hessian_only
    loaded = []
    payload = {"saved_hessian": True}

    def load(directory, **kwargs):
        loaded.append(directory)
        assert kwargs["expected_h_param"] == 0.5
        return payload

    def render(result, **kwargs):
        assert result is payload
        assert kwargs["figures_dir"] == figures_dir.resolve()
        return {"statistics": "existing Hessian supported"}

    monkeypatch.setattr(archives, "load_unitary_hessian_result", load)
    monkeypatch.setattr(visualize, "_render_unitary_hessian_result", render)
    monkeypatch.setattr(
        visualize, "_load_random_qfim_results",
        lambda: pytest.fail("Explicit Hessian visualization must not need QFIM archives"),
    )
    output = visualize.run_unitary_hessian_visualization(
        h_param=args.h_param, results_dir=args.hessian_results_dir,
        figures_dir=args.hessian_figures_dir,
    )
    assert loaded == [results_dir.resolve()]
    assert output["statistics"] == "existing Hessian supported"
