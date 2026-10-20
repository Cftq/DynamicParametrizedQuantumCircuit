"""Numerical equivalence, conditioning, and cache semantics for accelerated QNG."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from common.numerics import qng


def _mixed_density(theta):
    probability = jax.nn.sigmoid(theta[0])
    return jnp.diag(jnp.array([probability, 1 - probability])).astype(jnp.complex128)


def _hermitian_derivatives(rng, count, dimension):
    raw = rng.normal(size=(count, dimension, dimension)) + 1j * rng.normal(
        size=(count, dimension, dimension),
    )
    derivatives = 0.5 * (raw + raw.conj().swapaxes(1, 2))
    derivatives -= np.trace(derivatives, axis1=1, axis2=2)[:, None, None] * (
        np.eye(dimension)[None] / dimension
    )
    return derivatives


@pytest.mark.parametrize("spectrum,tau", [
    ([0.12, 0.31, 0.57], 1e-12),
    ([0.25, 0.25, 0.25, 0.25], 1e-12),
    ([0.0, 0.0, 1.0], 0.0),
    ([0.0, 1e-14, 1 - 1e-14], 1e-12),
    ([1e-14, 1 - 1e-14], 0.0),
    ([0.0, 0.25, 0.75], 0.25),
])
def test_real_gram_matches_full_sld_with_support_and_degeneracy(spectrum, tau):
    rng = np.random.default_rng(891)
    dimension = len(spectrum)
    # Keep exact-zero and very small eigenvalues exact for threshold cases.
    rho = np.diag(spectrum).astype(np.complex128)
    derivatives = _hermitian_derivatives(rng, dimension**2 + 2, dimension)
    gram = qng.sld_qfim_gram(rho, derivatives, tau_rho=tau)
    dense = qng.sld_qfim(rho, derivatives, tau_rho=tau)
    assert gram.shape == (dimension**2, derivatives.shape[0])
    assert gram.dtype == np.float64
    assert np.isfinite(gram).all()
    reconstructed = gram.T @ gram
    np.testing.assert_allclose(reconstructed, dense, rtol=2e-13, atol=2e-12)
    np.testing.assert_allclose(reconstructed, reconstructed.T, atol=0)
    scale = max(np.linalg.norm(reconstructed, ord=2), 1)
    assert np.linalg.eigvalsh(reconstructed).min() >= -1e-13 * scale
    assert np.linalg.matrix_rank(reconstructed) <= dimension**2 - 1


def test_gram_handles_complex_basis_hermitization_and_negative_roundoff():
    rng = np.random.default_rng(772)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    rho = rotation @ np.diag([-2e-14, 0.3, 0.7 + 2e-14]) @ rotation.conj().T
    derivatives = _hermitian_derivatives(rng, 5, 3)
    antihermitian = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    antihermitian = 1e-8 * (antihermitian - antihermitian.conj().T)
    gram = qng.sld_qfim_gram(
        rho + antihermitian, derivatives, negative_eigenvalue_tolerance=1e-12,
    )
    np.testing.assert_allclose(
        gram.T @ gram, qng.sld_qfim(rho, derivatives), rtol=1e-12, atol=1e-11,
    )
    with pytest.raises(ValueError, match="negative"):
        qng.sld_qfim_gram(np.diag([-1e-4, 0.3, 0.7001]), derivatives)


@pytest.mark.parametrize("rows,parameters,rank", [
    (4, 9, None), (9, 4, None), (4, 4, None),
    (4, 9, 2), (9, 4, 2), (4, 9, 100), (9, 4, 100),
])
@pytest.mark.parametrize("regularization", [0.03, 1e-6])
def test_gram_solve_matches_dense_and_reports_actual_residual(
    monkeypatch, rows, parameters, rank, regularization,
):
    rng = np.random.default_rng(918)
    gram = rng.normal(size=(rows, parameters))
    gram[-1] = gram[0]  # Include a rank-deficient metric in both solve spaces.
    gradient = rng.normal(size=parameters)

    def forbidden_inverse(*args, **kwargs):
        raise AssertionError("QNG must use factorizations, never explicit inverses")

    monkeypatch.setattr(np.linalg, "inv", forbidden_inverse)
    monkeypatch.setattr(np.linalg, "pinv", forbidden_inverse)
    factor = qng.factor_qng_gram(gram, regularization=regularization, metric_rank=rank)
    effective = factor["gram"]
    expected_space = "primal" if parameters <= effective.shape[0] else "dual"
    assert factor["solve_space"] == expected_space
    system = effective.T @ effective + regularization * np.eye(parameters)
    expected = np.linalg.solve(system, gradient)
    solved = qng.solve_qng_gram(factor, gradient)
    np.testing.assert_allclose(solved["direction"], expected, rtol=2e-8, atol=2e-7)
    residual = system @ solved["direction"] - gradient
    assert np.linalg.norm(residual) / np.linalg.norm(gradient) < 1e-7
    np.testing.assert_allclose(solved["residual_norm"], np.linalg.norm(residual), atol=3e-8)
    assert np.isfinite(solved["direction"]).all()
    assert factor["cholesky"].shape == (min(effective.shape),) * 2


def test_truncated_svd_rank_bound_and_approximation_error():
    rng = np.random.default_rng(532)
    gram = rng.normal(size=(6, 10))
    singular = np.linalg.svd(gram, compute_uv=False)
    errors = []
    for rank in (1, 3, 6, 100):
        factor = qng.factor_qng_gram(gram, regularization=0.03, metric_rank=rank)
        effective = factor["gram"]
        retained = min(rank, *gram.shape)
        assert effective.shape == (retained, gram.shape[1])
        assert factor["retained_rank"] == retained
        metric = effective.T @ effective
        np.testing.assert_allclose(metric, metric.T, atol=0)
        assert np.linalg.eigvalsh(metric).min() > -1e-12
        error = np.linalg.norm(gram.T @ gram - metric, "fro")
        np.testing.assert_allclose(error, np.sqrt(np.sum(singular[retained:] ** 4)), atol=1e-12)
        errors.append(error)
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-12


@pytest.mark.parametrize("shape", [(4, 9), (9, 4)])
def test_zero_metric_and_zero_gradient_remain_finite(shape):
    factor = qng.factor_qng_gram(np.zeros(shape), regularization=0.03)
    gradient = np.arange(shape[1], dtype=float)
    solved = qng.solve_qng_gram(factor, gradient)
    np.testing.assert_allclose(solved["direction"], gradient / 0.03, atol=1e-12)
    zero = qng.solve_qng_gram(factor, np.zeros(shape[1]))
    np.testing.assert_array_equal(zero["direction"], np.zeros(shape[1]))
    assert zero["relative_residual"] == 0


@pytest.mark.parametrize("regularization", [0.0, -0.1, np.nan, np.inf])
def test_gram_factor_rejects_invalid_regularization(regularization):
    with pytest.raises(ValueError):
        qng.factor_qng_gram(np.ones((2, 3)), regularization=regularization)


@pytest.mark.parametrize("setting,value", [
    ("solver", "unknown"), ("metric_refresh", 0), ("metric_refresh", 1.5),
    ("metric_refresh", True), ("metric_rank", 0), ("metric_rank", -1),
    ("metric_rank", 1.5), ("metric_rank", True),
])
def test_fast_settings_are_validated_before_evaluation(setting, value):
    def forbidden_evaluation(theta):
        raise AssertionError("Invalid settings must fail before evaluation")

    options = {"solver": "cached_woodbury", setting: value}
    with pytest.raises(ValueError):
        qng.run_qng(
            [0.2], forbidden_evaluation, steps=1, learning_rate=0.1,
            regularization=0.03, **options,
        )


@pytest.mark.parametrize("solver,rank", [("cached_woodbury", None), ("cached_lowrank", 1)])
def test_metric_refresh_20_reuses_factor_but_uses_current_gradient(monkeypatch, solver, rank):
    evaluate = qng.make_qng_evaluator(_mixed_density, np.diag([1.0, -1.0]))
    gram_calls, gradient_calls, factor_calls, svd_calls = [], [], [], []
    original_gram, original_factor, original_svd = evaluate.gram, qng.factor_qng_gram, np.linalg.svd
    original_gradient = evaluate.value_and_grad

    def record_gram(theta):
        gram_calls.append(np.array(theta, copy=True))
        return original_gram(theta)

    def record_factor(*args, **kwargs):
        factor_calls.append(True)
        return original_factor(*args, **kwargs)

    def record_gradient(theta):
        gradient_calls.append(np.array(theta, copy=True))
        return original_gradient(theta)

    def record_svd(*args, **kwargs):
        svd_calls.append(True)
        return original_svd(*args, **kwargs)

    def forbidden_dense(*args, **kwargs):
        raise AssertionError("Fast QNG must not construct a dense QFIM")

    evaluate.gram = record_gram
    evaluate.value_and_grad = record_gradient
    monkeypatch.setattr(qng, "factor_qng_gram", record_factor)
    monkeypatch.setattr(qng, "_qfim_from_spectrum", forbidden_dense)
    monkeypatch.setattr(np.linalg, "svd", record_svd)
    result = qng.run_qng(
        [0.6], evaluate, steps=42, learning_rate=0.02, regularization=0.05,
        solver=solver, metric_refresh=20, metric_rank=rank,
    )
    np.testing.assert_array_equal(result["metric_update_steps"], [0, 20, 40])
    np.testing.assert_array_equal(result["metric_source_steps"], 20 * (np.arange(42) // 20))
    np.testing.assert_allclose(gram_calls, result["theta_history"][[0, 20, 40]], atol=0)
    np.testing.assert_allclose(
        gradient_calls, result["theta_history"][:-1][np.arange(42) % 20 != 0], atol=0,
    )
    assert len(factor_calls) == result["metric_update_count"] == 3
    assert len(svd_calls) == (3 if rank is not None else 0)
    theta = result["theta_history"][:, 0]
    probability = 1 / (1 + np.exp(-theta))
    metric = probability * (1 - probability)
    np.testing.assert_allclose(result["gradient_history"][:, 0], 2 * metric[:-1], atol=1e-13)
    np.testing.assert_allclose(result["energy_history"], 2 * probability - 1, atol=1e-13)
    np.testing.assert_allclose(
        result["direction_history"][:, 0],
        2 * metric[:-1] / (metric[result["metric_source_steps"]] + 0.05), atol=1e-12,
    )
    np.testing.assert_allclose(theta[1:], theta[:-1] - 0.02 * result["direction_history"][:, 0])
    assert np.ptp(metric[:20]) > 1e-3
    assert np.max(result["relative_residual_history"]) < 1e-12
    assert result["qfim_history"].shape == (0, 1, 1)


def test_woodbury_always_refreshes_and_zero_steps_need_no_metric():
    evaluate = qng.make_qng_evaluator(_mixed_density, np.diag([1.0, -1.0]))
    options = dict(learning_rate=0.02, regularization=0.03)
    exact = qng.run_qng([0.6], evaluate, steps=3, solver="exact", **options)
    actual = qng.run_qng(
        [0.6], evaluate, steps=3, solver="woodbury", metric_refresh=20, **options,
    )
    np.testing.assert_array_equal(actual["metric_update_steps"], [0, 1, 2])
    np.testing.assert_allclose(actual["theta_history"], exact["theta_history"], atol=1e-13)
    zero = qng.run_qng([0.6], evaluate, steps=0, solver="cached_woodbury", **options)
    np.testing.assert_array_equal(zero["theta_history"], [[0.6]])
    assert zero["energy_history"].shape == (1,)
    assert zero["gradient_history"].shape == (0, 1)
    assert zero["metric_update_count"] == 0


@pytest.mark.parametrize("circuit", ["reset", "unitary"])
def test_both_circuits_fast_refresh_one_matches_exact_trajectory(circuit):
    from common.numerics.hamiltonian import build_H_matrix_jax, hamiltonian_terms
    from common.runtime.qng_stage import make_circuit_density

    theta = np.random.default_rng(902).uniform(-1.4, 1.4, 120)
    hamiltonian = np.asarray(build_H_matrix_jax(hamiltonian_terms(0.37), 4))
    evaluate = qng.make_qng_evaluator(make_circuit_density(circuit, layers=2), hamiltonian)
    options = dict(steps=2, learning_rate=0.02, regularization=0.03)
    exact = qng.run_qng(theta, evaluate, solver="exact", **options)
    for solver in ("woodbury", "cached_woodbury", "cached_lowrank"):
        actual = qng.run_qng(
            theta, evaluate, solver=solver, metric_refresh=1, metric_rank=None, **options,
        )
        for name in ("theta_history", "energy_history", "gradient_history", "direction_history"):
            np.testing.assert_allclose(actual[name], exact[name], rtol=1e-9, atol=2e-10)
        np.testing.assert_array_equal(actual["metric_update_steps"], [0, 1])
        for step, gram in enumerate(actual["gram_history"]):
            np.testing.assert_allclose(gram.T @ gram, exact["qfim_history"][step], atol=1e-11)
        assert np.max(actual["relative_residual_history"]) < 1e-8
