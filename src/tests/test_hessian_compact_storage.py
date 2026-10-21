"""Compact Hessian archives preserve all plots without retaining dense matrices."""

from types import SimpleNamespace
import os
import sys

import numpy as np
import pytest

from common.analysis.hessian.hessian_curvature import (
    curvature_metrics, curvature_metrics_from_statistics,
    save_hessian_curvature_figures,
)
from common.analysis.hessian.hessian_results import load_random_hessian_result
from common.analysis.hessian.hessian_storage import (
    load_compact_hessian_layer, rank_and_condition, summarize_hessian_matrices,
)
from common.analysis.hessian.unitary_pqc_hessian_results import (
    HESSIAN_CONDITION_NUMBER_DEFINITION, HESSIAN_RANK_DEFINITION,
    load_unitary_hessian_result,
)


def _matrices():
    values = np.random.default_rng(8).normal(size=(3, 60, 60))
    values = (values + values.swapaxes(-1, -2)) / 2
    values[1] *= 1e-16
    values[2] = 0
    return values


def _archive(family, *, compact):
    matrices = _matrices()
    eigenvalues = np.linalg.eigvalsh(matrices)
    arrays = dict(
        h_param=0.5, layers=np.array([1]), num_hessian_samples=3,
        hessian_sample_seed_base=12, output_family=family,
        hessian_rank_threshold=1e-12,
        hessian_rank_definition=HESSIAN_RANK_DEFINITION,
        hessian_condition_number_definition=HESSIAN_CONDITION_NUMBER_DEFINITION,
    )
    if family == "unitary_pqc":
        arrays.update(
            schema_version=2 if compact else 1, analysis_kind="random_points",
            ansatz=family, num_params_per_layer=60, analysis_batch_size=1,
        )
        if not compact:
            ranks, conditions = rank_and_condition(eigenvalues, 1e-12)
            arrays.update(L1_rank=ranks, L1_condition_number=conditions)
    else:
        arrays.update(
            schema_version=4 if compact else 3, parameters_per_layer=60,
            model_id="dpqc_reset_u3_cartan_fixed_rx_pi", hvp_chunk_size=8,
            parameter_distribution="test", hessian_method="test",
        )
    if compact:
        arrays["L1_eigvals"] = eigenvalues
        arrays.update({f"L1_{name}": values for name, values in summarize_hessian_matrices(matrices).items()})
    else:
        arrays.update(L1_hessian=matrices, L1_theta=np.zeros((3, 60)))
    return arrays


def _load(path, family, threshold=1e-12):
    if family == "unitary_pqc":
        return load_unitary_hessian_result(path, expected_h_param=0.5, rank_threshold=threshold)
    return load_random_hessian_result(
        path, expected_h_param=0.5, expected_output_family=family,
        rank_threshold=threshold,
    )


@pytest.mark.parametrize("family", ["unitary_pqc", "dpqc_reset"])
@pytest.mark.parametrize("threshold", [1e-12, 0.2])
def test_compact_and_old_archives_have_equivalent_metrics(tmp_path, family, threshold):
    results = []
    for compact in (False, True):
        directory = tmp_path / str(compact)
        directory.mkdir()
        np.savez_compressed(directory / "hessian_random_points.npz", **_archive(family, compact=compact))
        results.append(_load(directory, family, threshold))
    legacy, compact = results
    assert not compact["hessian_by_layer"]
    for key in ("rank_by_layer", "condition_by_layer", "eigenvalues_by_layer"):
        np.testing.assert_allclose(legacy[key][1], compact[key][1], equal_nan=True)
    original = curvature_metrics(legacy["hessian_by_layer"][1], 7.5)
    recovered = curvature_metrics_from_statistics(
        compact["eigenvalues_by_layer"][1], compact["matrix_statistics_by_layer"][1], 7.5,
    )
    for key in original:
        np.testing.assert_allclose(recovered[key], original[key], rtol=1e-12, atol=1e-60, equal_nan=True)
    assert np.isnan(recovered["curvature_effective_rank"][-1])
    assert np.isfinite(recovered["curvature_effective_rank"][1])


@pytest.mark.parametrize("failure", ["missing", "shape", "complex", "negative", "nan"])
def test_compact_layer_rejects_incomplete_or_malformed_data(failure):
    arrays = _archive("dpqc_reset", compact=True)
    key = "L1_abs_entry_sum"
    if failure == "missing":
        del arrays[key]
    elif failure == "shape":
        arrays[key] = np.ones(2)
    elif failure == "complex":
        arrays[key] = np.ones(3, dtype=complex)
    elif failure == "negative":
        arrays[key] = -np.ones(3)
    else:
        arrays[key] = np.full(3, np.nan)
    with pytest.raises((KeyError, ValueError)):
        load_compact_hessian_layer(arrays, 1, 3, 60)


def test_all_hessian_figures_render_from_compact_data(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from common.analysis.hessian.hessian_plot import save_hessian_statistic_figures
    from common.analysis.hessian.hessian_spectrum import (
        compute_hessian_spectrum_statistics, save_hessian_spectrum_outputs,
    )
    np.savez_compressed(tmp_path / "hessian_random_points.npz", **_archive("dpqc_reset", compact=True))
    result = _load(tmp_path, "dpqc_reset")
    stats = save_hessian_statistic_figures(
        result, figures_dir=tmp_path / "figures", count_thresholds=[0.1, 1], h_param=0.5,
    )
    curvature = save_hessian_curvature_figures(
        {}, h_param=0.5, figures_dir=tmp_path / "figures",
        eigenvalues_by_layer=result["eigenvalues_by_layer"],
        matrix_statistics_by_layer=result["matrix_statistics_by_layer"],
    )
    spectrum = save_hessian_spectrum_outputs(
        compute_hessian_spectrum_statistics(result["eigenvalues_by_layer"], threshold=1e-12, bins=5),
        output_dir=tmp_path / "figures",
    )
    for outputs in (stats, curvature, spectrum):
        for path in outputs["figure_paths"].values():
            assert path.is_file() and path.stat().st_size > 100
    np.testing.assert_allclose(
        stats["metrics_by_layer"][1]["abs_entry_sum"], np.abs(_matrices()).sum(axis=(1, 2)),
    )


def test_unitary_runner_does_not_return_dense_hessians(monkeypatch):
    import jax
    import jax.numpy as jnp
    import unitary_pqc
    from unitary_pqc import unitary_pqc_overparam_hessian as stage
    common = SimpleNamespace(jax=jax, jnp=jnp, hermitian_eigvals_desc=jnp.linalg.eigvalsh)
    monkeypatch.setitem(sys.modules, "unitary_pqc.unitary_pqc_overparam_common", common)
    monkeypatch.setattr(unitary_pqc, "unitary_pqc_overparam_common", common, raising=False)
    matrix = jnp.asarray([[2.0, 1.0], [1.0, -1.0]])
    monkeypatch.setattr(stage, "make_energy_hessian_fn_for_layer", lambda _: lambda theta: matrix * theta[0])
    outputs = stage.make_hessian_analysis_batch_runner(1)(jnp.asarray([[1.0], [2.0]]))
    assert [value.shape for value in outputs] == [(2, 2), (2,), (2,), (2,)]
    np.testing.assert_allclose(outputs[2], [7.0, 28.0])


def test_reset_producer_retains_only_spectra_and_sums(monkeypatch, tmp_path):
    monkeypatch.setenv("DPQC_DEVICE", "cpu")
    from dpqc import dpqc_reset_hessian_runtime as stage
    matrices = _matrices()
    cursor = iter(matrices)
    monkeypatch.setattr(stage, "make_energy_function", lambda *args, **kwargs: None)
    monkeypatch.setattr(stage, "make_hessian_vector_chunk_function", lambda _: None)
    monkeypatch.setattr(stage, "assemble_hessian_from_hvp_chunks", lambda *args, **kwargs: next(cursor))
    path = stage.run_hessian_analysis(
        output_dir=tmp_path / "results", layers=[1], num_samples=3,
        parameter_seed=12, parameter_bank_dir=tmp_path / "bank", h_param=0.5,
    )["random_points"]
    with np.load(path, allow_pickle=False) as arrays:
        assert int(arrays["schema_version"]) == 4
        assert "L1_hessian" not in arrays and "L1_theta" not in arrays
        assert arrays["L1_eigvals"].shape == (3, 60)
        assert sum(arrays[key].nbytes for key in arrays.files if key.startswith("L1_")) == 3 * 63 * 8
    result = _load(path.parent, "dpqc_reset")
    np.testing.assert_allclose(result["eigenvalues_by_layer"][1], np.linalg.eigvalsh(matrices))


def test_unitary_producer_writes_a_loadable_compact_archive(monkeypatch, tmp_path):
    import unitary_pqc
    from unitary_pqc import unitary_pqc_overparam_hessian as stage
    matrices = _matrices()
    common = SimpleNamespace(
        np=np, os=os, NP_REAL_DTYPE=np.float64, NP_INT_DTYPE=np.int64,
        cfg=SimpleNamespace(
            UNITARY_PQC_QFIM_DENSE_UNTIL_LAYER=1, UNITARY_PQC_QFIM_MAX_LAYER=1,
            UNITARY_PQC_QFIM_SPARSE_STEP=1, NUM_QFIM_SAMPLES=3,
            QFIM_EFFECTIVE_RANK_THRESHOLD=1e-12,
        ),
        _resolve_analysis_batch_size=lambda value: value or 1,
        build_layer_list=lambda *args: [1],
        get_parameter_bank=lambda: SimpleNamespace(seed=12, get=lambda *args: np.zeros((3, 60))),
        _ensure_unitary_result_dirs=lambda: None,
        _release_jax_compilation_cache=lambda: None,
        tqdm=lambda values, **kwargs: values,
        _evaluate_analysis_in_batches=lambda theta, fn, **kwargs: fn(theta),
        hessian_results_dir=str(tmp_path), parameter_metadata=lambda _: {},
        HESSIAN_RANDOM_SCHEMA_VERSION=2, ANSATZ_NAME="unitary_pqc", h_param=0.5,
        HESSIAN_RANK_DEFINITION=HESSIAN_RANK_DEFINITION,
        HESSIAN_CONDITION_NUMBER_DEFINITION=HESSIAN_CONDITION_NUMBER_DEFINITION,
        num_params_per_layer=60, save_npz_result=np.savez_compressed,
    )
    monkeypatch.setitem(sys.modules, "unitary_pqc.unitary_pqc_overparam_common", common)
    monkeypatch.setattr(unitary_pqc, "unitary_pqc_overparam_common", common, raising=False)
    monkeypatch.setattr(stage, "make_hessian_analysis_batch_runner", lambda _: lambda theta: (
        np.linalg.eigvalsh(matrices), *summarize_hessian_matrices(matrices).values(),
    ))
    path = stage.run_random_hessian_analysis()
    with np.load(path, allow_pickle=False) as arrays:
        assert "L1_hessian" not in arrays and "L1_theta" not in arrays
        assert "L1_rank" not in arrays and "L1_condition_number" not in arrays
        assert arrays["L1_eigvals"].shape == (3, 60)
    assert common.hessian_by_layer == {} and common.hessian_random_thetas_by_layer == {}
    result = _load(tmp_path, "unitary_pqc")
    np.testing.assert_allclose(result["eigenvalues_by_layer"][1], np.linalg.eigvalsh(matrices))
