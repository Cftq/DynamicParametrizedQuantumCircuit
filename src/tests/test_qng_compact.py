"""Compact archives preserve QNG updates without retaining metric histories."""

import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from common.numerics import qng


def _mixed_density(theta):
    probability = jax.nn.sigmoid(theta[0])
    state = jnp.array([
        jnp.sqrt(probability), jnp.sqrt(1 - probability) * jnp.exp(1j * theta[1]),
    ])
    return 0.8 * jnp.outer(state, state.conj()) + 0.1 * jnp.eye(2)


@pytest.mark.parametrize("solver,rank", [
    ("exact", None), ("woodbury", None), ("cached_woodbury", None),
    ("cached_lowrank", 1),
])
def test_compact_matches_full_trajectory_and_diagnostics(solver, rank):
    evaluate = qng.make_qng_evaluator(
        _mixed_density, np.array([[0.3, 0.2j], [-0.2j, -0.7]]),
    )
    options = dict(
        steps=7, learning_rate=0.03, regularization=0.05, solver=solver,
        metric_refresh=3, metric_rank=rank, sample_every=3,
    )
    full = qng.run_qng([0.3, -0.7], evaluate, **options)
    compact = qng.run_qng([0.3, -0.7], evaluate, history_mode="compact", **options)
    np.testing.assert_array_equal(compact["theta_history_steps"], [0, 3, 6, 7])
    np.testing.assert_array_equal(full["theta_history_steps"], np.arange(8))
    np.testing.assert_allclose(
        compact["theta_history"], full["theta_history"][[0, 3, 6, 7]], atol=0,
    )
    for key in (
        "energy_history", "gradient_norm_history", "rho_eigenvalue_history",
        "relative_residual_history", "residual_norm_history", "metric_source_steps",
        "refinement_steps_history", "metric_update_steps", "metric_retained_ranks",
    ):
        np.testing.assert_allclose(compact[key], full[key], atol=0)
    np.testing.assert_allclose(
        compact["gradient_norm_history"], np.linalg.norm(full["gradient_history"], axis=1),
    )
    assert compact["gradient_history"].shape == compact["direction_history"].shape == (0, 2)
    assert compact["qfim_history"].shape == (0, 2, 2)
    assert compact["gram_history"].shape == (0, 0, 2)
    assert compact["qfim_history_steps"].size == 0
    with pytest.raises(ValueError, match="Compact QNG history.*Recompute"):
        qng.reconstruct_qfim_history(compact)


def _quadratic_evaluator(count, dense_references):
    """Cheap deterministic evaluator, avoiding quantum/JAX workspace noise."""
    diagonal = np.linspace(0.2, 0.8, count)

    def value(theta):
        return {
            "energy": 0.5 * np.sum(diagonal * theta**2),
            "rho_eigenvalues": np.array([0.25, 0.75]),
        }

    def value_and_grad(theta):
        return {**value(theta), "gradient": diagonal * theta}

    def evaluate(theta):
        # Dense compact execution must release old QFIMs before evaluating
        # another iterate; checking only the returned result misses leaks.
        assert not any(reference() is not None for reference in dense_references)
        matrix = np.diag(diagonal)
        dense_references.append(weakref.ref(matrix))
        return {**value_and_grad(theta), "qfim": matrix}

    def gram(theta):
        return {**value_and_grad(theta), "gram": np.diag(np.sqrt(diagonal))}

    evaluate.value = value
    evaluate.value_and_grad = value_and_grad
    evaluate.gram = gram
    return evaluate


@pytest.mark.parametrize("solver", ["exact", "woodbury", "cached_woodbury"])
def test_compact_releases_metric_storage_and_bounds_returned_arrays(monkeypatch, solver):
    count, steps, sample_every = 96, 27, 10
    dense_references, factor_references = [], []
    evaluate = _quadratic_evaluator(count, dense_references)
    original_factor = qng.factor_qng_gram

    def track_factor(*args, **kwargs):
        # The most recent cache is needed until its replacement is built.
        assert sum(reference() is not None for reference in factor_references) <= 1
        factor = original_factor(*args, **kwargs)
        factor_references.append(weakref.ref(factor["gram"]))
        return factor

    monkeypatch.setattr(qng, "factor_qng_gram", track_factor)
    result = qng.run_qng(
        np.linspace(-0.5, 0.5, count), evaluate, steps=steps, learning_rate=0.1,
        regularization=0.05, solver=solver, metric_refresh=3,
        history_mode="compact", sample_every=sample_every,
    )
    np.testing.assert_array_equal(result["theta_history_steps"], [0, 10, 20, 27])
    assert not any(reference() is not None for reference in dense_references)
    assert not any(reference() is not None for reference in factor_references)
    assert not any(value.ndim >= 3 and value.size for value in result.values())
    # A single dense QFIM already exceeds every returned array combined.
    assert sum(value.nbytes for value in result.values()) < count * count * 8
    assert result["history_bytes"] < steps * count * 8


@pytest.mark.parametrize("steps,sample_every,expected", [
    (0, 3, [0]), (1, 10, [0, 1]), (6, 3, [0, 3, 6]),
])
def test_compact_snapshots_always_include_endpoints(steps, sample_every, expected):
    evaluate = _quadratic_evaluator(2, [])
    result = qng.run_qng(
        [0.3, 0.7], evaluate, steps=steps, learning_rate=0.1,
        regularization=0.05, history_mode="compact", sample_every=sample_every,
    )
    np.testing.assert_array_equal(result["theta_history_steps"], expected)
    np.testing.assert_array_equal(result["theta_history"][0], [0.3, 0.7])
    assert result["theta_history"].shape == (len(expected), 2)
    np.testing.assert_allclose(
        result["energy_history"][-1], evaluate.value(result["theta_history"][-1])["energy"],
    )


@pytest.mark.parametrize("options,match", [
    ({"history_mode": "unknown"}, "history_mode"),
    ({"history_mode": "compact", "store_qfim_history": True}, "requires history_mode='full'"),
    ({"sample_every": 0}, "sample_every"),
    ({"sample_every": 1.5}, "sample_every"),
    ({"sample_every": True}, "sample_every"),
])
def test_compact_settings_fail_before_evaluation(options, match):
    def forbidden_evaluation(theta):
        raise AssertionError("Invalid options must be rejected before evaluation")

    with pytest.raises(ValueError, match=match):
        qng.run_qng(
            [0.3], forbidden_evaluation, steps=2, learning_rate=0.1,
            regularization=0.05, **options,
        )
