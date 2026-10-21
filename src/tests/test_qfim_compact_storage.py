"""Compact random-point archives preserve exact spectra and existing plots."""

from pathlib import Path

import numpy as np
import pytest

from common.runtime.shared_parameters import ParameterBank


@pytest.mark.parametrize("legacy_parameter_copies,make_plots", [(False, False), (True, True)])
def test_qfim_roundtrip_without_combined_or_parameter_archives(
    monkeypatch, tmp_path, legacy_parameter_copies, make_plots,
):
    from unitary_pqc import unitary_pqc_overparam_common as common
    from unitary_pqc import unitary_pqc_overparam_qfim as qfim
    from unitary_pqc import unitary_pqc_overparam_visualize as visualize

    original_save_dir = common.save_dir
    for name, value in list(vars(common).items()):
        if name.endswith("_dir") and isinstance(value, str) and value.startswith(original_save_dir):
            monkeypatch.setattr(common, name, str(tmp_path / Path(value).relative_to(original_save_dir)))
    monkeypatch.setattr(common.cfg, "UNITARY_PQC_QFIM_MAX_LAYER", 2)
    monkeypatch.setattr(common.cfg, "UNITARY_PQC_QFIM_DENSE_UNTIL_LAYER", 2)
    monkeypatch.setattr(common.cfg, "NUM_QFIM_SAMPLES", 3)
    bank = ParameterBank(tmp_path / "bank", seed=47, parameters_per_layer=60)
    monkeypatch.setattr(common, "_parameter_bank", bank)
    monkeypatch.setattr(common, "_release_jax_compilation_cache", lambda: None)

    # Include a positive eigenvalue below the rank cutoff: compact output must
    # preserve it for log determinants even though a rank plot discards it.
    spectra = {
        layer: np.tile(np.geomspace(3.0, 1e-16, 60 * layer), (3, 1))
        for layer in (1, 2)
    }

    def make_runner(num_layers, **kwargs):
        def runner(theta):
            np.testing.assert_array_equal(theta, bank.get(num_layers, 3))
            raw = spectra[num_layers]
            thresholds = np.full(3, common.QFIM_EFFECTIVE_RANK_THRESHOLD)
            active = raw > thresholds[:, None]
            return active.sum(axis=1), np.where(active, raw, 0.0), raw, thresholds
        return runner

    monkeypatch.setattr(qfim, "make_qfim_analysis_batch_runner", make_runner)

    def reject_hs(*args, **kwargs):
        pytest.fail("The QFIM stage must not evaluate Hilbert-Schmidt metrics.")

    monkeypatch.setattr(qfim, "make_hs_analysis_batch_runner", reject_hs)
    monkeypatch.setattr(common, "_save_qfim_eigs_violinplot_by_index", reject_hs)
    monkeypatch.setattr(common.plot_style, "save_eigenvalue_histograms_by_trial", reject_hs)
    figure_paths = []

    def save_figure(path, **kwargs):
        figure_paths.append(Path(path))
        common.plt.close()

    monkeypatch.setattr(common, "save_current_figure", save_figure)
    monkeypatch.setattr(
        common, "plot_qfim_rank_max_by_layer",
        lambda *args, outpath, **kwargs: figure_paths.append(Path(outpath)),
    )
    monkeypatch.setattr(
        common, "_evaluate_analysis_in_batches",
        lambda theta, runner, **kwargs: runner(theta),
    )
    qfim.run_random_qfim_analysis(make_plots=make_plots, analysis_batch_size=2)
    assert len(figure_paths) == (3 if make_plots else 0)
    assert all(path.name.startswith("qfim_") for path in figure_paths)
    assert not (Path(common.qfim_results_dir) / "qfim_random_points.npz").exists()
    assert common.qfim_random_thetas_by_layer == {}
    for keep in ("keep0123", "keep01234"):
        path = Path(common.qfim_results_dir) / f"qfim_random_points_{keep}.npz"
        with np.load(path, allow_pickle=False) as archive:
            saved = {key: archive[key] for key in archive.files}
        assert not any(key.endswith("_theta") for key in saved)
        assert saved["parameter_seed"].item() == 47
        for layer in (1, 2):
            np.testing.assert_array_equal(saved[f"L{layer}_eigs_desc"], spectra[layer])
        if legacy_parameter_copies:
            # Old per-keep archives remain readable; embedded theta is optional.
            saved.update({f"L{layer}_theta": bank.get(layer, 3) for layer in (1, 2)})
            np.savez(path, **saved)
    assert not list(Path(common.hs_results_dir).glob("*.npz"))

    monkeypatch.setattr(
        visualize, "_load_random_hessian_results",
        lambda **kwargs: pytest.fail("QFIM loading must not require Hessian results."),
    )
    visualize._load_random_qfim_results()
    assert common.qfim_random_thetas_by_layer == {}
    for by_layer in common.qfim_eigs_by_keep.values():
        for layer in (1, 2):
            np.testing.assert_array_equal(by_layer[layer], spectra[layer])

    # Exercise the independent consumer used by the notebook's spectrum,
    # rank, and log-determinant plotting commands as well as the full loader.
    archives = visualize._load_unitary_random_qfim_spectra(
        h_param=common.h_param, results_dir=common.qfim_results_dir,
    )
    assert set(archives) == {"keep0123", "keep01234"}


def test_optimization_path_qfim_does_not_evaluate_or_save_hs(monkeypatch, tmp_path):
    from unitary_pqc import unitary_pqc_overparam_common as common
    from unitary_pqc import unitary_pqc_overparam_qfim as qfim

    monkeypatch.setattr(common, "qfim_results_dir", str(tmp_path / "qfim"))
    monkeypatch.setattr(common, "hs_results_dir", str(tmp_path / "hs"))
    monkeypatch.setattr(common, "layer_list", [1])
    monkeypatch.setattr(common, "sample_iters", np.asarray([0, 1]))
    monkeypatch.setattr(common, "theta_sample_traces_by_layer", {1: np.zeros((2, 2, 60))})
    expected = {
        "reduced": np.ones((2, 2, 60)),
        "pure_full": np.full((2, 2, 60), 2.0),
    }
    called = []

    def qfim_history(theta_by_layer, layers, *, representation="reduced", **kwargs):
        called.append(representation)
        return {1: expected[representation]}

    def reject_hs(*args, **kwargs):
        pytest.fail("The optimization-path QFIM stage must not evaluate HS metrics.")

    monkeypatch.setattr(qfim, "compute_qfim_eigenvalue_history_by_layer", qfim_history)
    monkeypatch.setattr(qfim, "compute_hs_eigenvalue_history_by_layer", reject_hs)
    qfim.run_optimization_path_qfim_analysis(analysis_batch_size=2)
    assert called == ["reduced", "pure_full"]
    assert not list((tmp_path / "hs").glob("*.npz"))
    for keep, representation in (("keep0123", "reduced"), ("keep01234", "pure_full")):
        path = tmp_path / "qfim" / f"qfim_eigs_history_optimization_path_{keep}.npz"
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["L1"], expected[representation])
