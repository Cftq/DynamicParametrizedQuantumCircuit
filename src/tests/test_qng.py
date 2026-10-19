"""Independent normalization, SLD, and optimization checks for reduced-state QNG."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from common.numerics.qng import (
    make_qng_evaluator,
    qng_step,
    run_qng,
    sld_qfim,
)


jax.config.update("jax_enable_x64", True)


def _ry_density(theta):
    state = jnp.array([jnp.cos(theta[0] / 2), jnp.sin(theta[0] / 2)])
    return jnp.outer(state, state.conj()).astype(jnp.complex128)


def _explicit_sld_metric(rho, derivatives):
    """Solve the SLD defining equation directly, without a spectral formula."""
    dim = rho.shape[0]
    matrix_units = np.eye(dim * dim, dtype=np.complex128).reshape(
        dim * dim, dim, dim,
    )
    linear_map = np.column_stack([
        (0.5 * (rho @ basis + basis @ rho)).ravel()
        for basis in matrix_units
    ])
    slds = [
        np.linalg.solve(linear_map, derivative.ravel()).reshape(dim, dim)
        for derivative in derivatives
    ]
    for derivative, sld in zip(derivatives, slds):
        np.testing.assert_allclose(
            0.5 * (rho @ sld + sld @ rho), derivative, atol=2e-13,
        )
        np.testing.assert_allclose(sld, sld.conj().T, atol=2e-13)
    return np.array([
        [np.trace(rho @ left @ right).real for right in slds]
        for left in slds
    ])


@pytest.mark.parametrize("angle", [-0.8, 0.0, 0.7, 2.1])
def test_ry_normalization_gradient_and_update_sign(angle):
    evaluate = make_qng_evaluator(_ry_density, np.diag([1.0, -1.0]))
    theta = np.array([angle])
    evaluation = evaluate(theta)
    np.testing.assert_allclose(evaluation["energy"], np.cos(angle), atol=2e-13)
    np.testing.assert_allclose(evaluation["gradient"], [-np.sin(angle)], atol=2e-13)
    np.testing.assert_allclose(evaluation["qfim"], [[1.0]], atol=2e-13)

    eta, regularization = 0.13, 0.07
    update = qng_step(
        theta, evaluation, learning_rate=eta, regularization=regularization,
    )
    np.testing.assert_allclose(
        update["theta_next"],
        [angle + eta * np.sin(angle) / (1 + regularization)],
        atol=2e-13,
    )
    np.testing.assert_allclose(update["regularized_qfim"], [[1.07]], atol=2e-13)


def test_full_mixed_state_metric_matches_independent_sld_equations():
    rng = np.random.default_rng(482)
    raw = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rotation, _ = np.linalg.qr(raw)
    rho = rotation @ np.diag([0.12, 0.31, 0.57]) @ rotation.conj().T
    derivatives = rng.normal(size=(4, 3, 3)) + 1j * rng.normal(size=(4, 3, 3))
    derivatives = 0.5 * (derivatives + derivatives.conj().transpose(0, 2, 1))
    derivatives -= np.trace(derivatives, axis1=1, axis2=2)[:, None, None] * (
        np.eye(3)[None] / 3
    )
    # Nonorthogonal directions make dropping off-diagonal parameter entries fail.
    derivatives[3] = 0.4 * derivatives[0] - 0.8 * derivatives[1]
    expected = _explicit_sld_metric(rho, derivatives)
    actual = np.asarray(sld_qfim(rho, derivatives))
    np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=5e-13)
    np.testing.assert_allclose(actual, actual.T, atol=0)
    assert np.max(np.abs(actual - np.diag(np.diag(actual)))) > 0.1
    assert np.linalg.eigvalsh(actual).min() > -1e-12
    assert actual.dtype == np.float64


def test_rank_deficient_metric_includes_zero_nonzero_eigenvalue_pairs():
    rho = np.diag([1.0, 0.0, 0.0]).astype(np.complex128)
    derivatives = np.zeros((2, 3, 3), dtype=np.complex128)
    derivatives[0, 0, 1] = derivatives[0, 1, 0] = 0.5
    derivatives[1, 0, 2] = -0.5j
    derivatives[1, 2, 0] = 0.5j
    # Both tangent directions live wholly between support and nullspace.
    with np.errstate(divide="raise", invalid="raise"):
        actual = sld_qfim(rho, derivatives, tau_rho=0.0)
    np.testing.assert_allclose(actual, np.eye(2), atol=2e-13)
    assert np.isfinite(actual).all()


def test_density_eigenvalue_sum_cutoff_is_strict():
    rho = np.diag([0.0, 0.25, 0.75])
    derivatives = np.zeros((3, 3, 3), dtype=np.complex128)
    for index, (first, second) in enumerate([(0, 1), (0, 2), (1, 2)]):
        derivatives[index, first, second] = 0.5
        derivatives[index, second, first] = 0.5
    actual = sld_qfim(rho, derivatives, tau_rho=0.25)
    np.testing.assert_allclose(actual, np.diag([0.0, 4.0 / 3.0, 1.0]), atol=2e-13)
    uncut = sld_qfim(rho, derivatives, tau_rho=0.0)
    np.testing.assert_allclose(uncut, np.diag([4.0, 4.0 / 3.0, 1.0]), atol=2e-13)


def test_roundoff_negative_density_eigenvalues_are_clipped_but_errors_rejected():
    derivatives = np.array([[[0.0, 0.5], [0.5, 0.0]]])
    rho = np.diag([-2e-14, 1 + 2e-14])
    actual = sld_qfim(
        rho, derivatives, tau_rho=0.0, negative_eigenvalue_tolerance=1e-12,
    )
    np.testing.assert_allclose(actual, [[1.0]], atol=5e-14)
    with pytest.raises((ValueError, FloatingPointError)):
        sld_qfim(
            np.diag([-1e-4, 1.0001]), derivatives,
            negative_eigenvalue_tolerance=1e-12,
        )


def test_density_is_hermitized_before_spectral_calculation():
    rho = np.array([[0.7, 0.1j], [-0.1j, 0.3]], dtype=np.complex128)
    derivative = np.array([[[0.1, 0.2j], [-0.2j, -0.1]]])
    antihermitian_noise = np.array([[1e-7j, 2e-7], [-2e-7, -1e-7j]])
    np.testing.assert_allclose(
        sld_qfim(rho + antihermitian_noise, derivative),
        _explicit_sld_metric(rho, derivative),
        atol=2e-13,
    )


@pytest.mark.parametrize("chunk_size", [1, 2, 8])
def test_evaluator_differentiates_complex_density_in_parameter_order(chunk_size):
    def rho_fn(theta):
        amplitude = jnp.sqrt(jax.nn.sigmoid(theta[0]))
        remaining = jnp.sqrt(1 - jax.nn.sigmoid(theta[0]))
        state = jnp.array([amplitude, remaining * jnp.exp(1j * theta[1])])
        pure = jnp.outer(state, state.conj())
        return (1 - jax.nn.sigmoid(theta[2])) * pure + (
            jax.nn.sigmoid(theta[2]) * jnp.eye(2) / 2
        )

    hamiltonian = np.array([[0.7, 0.2 - 0.3j], [0.2 + 0.3j, -0.4]])
    theta = np.array([0.2, -0.4, 0.8], dtype=np.float32)
    evaluate = make_qng_evaluator(rho_fn, hamiltonian, jvp_chunk=chunk_size)
    evaluation = evaluate(theta)
    derivatives = np.asarray(evaluation["derivatives"])
    assert derivatives.shape == (3, 2, 2)
    assert derivatives.dtype == np.complex128
    assert np.asarray(evaluation["rho"]).dtype == np.complex128
    assert np.asarray(evaluation["gradient"]).dtype == np.float64
    assert np.asarray(evaluation["qfim"]).dtype == np.float64

    delta = 1e-5
    finite_differences = []
    for coordinate in range(len(theta)):
        tangent = np.eye(len(theta))[coordinate] * delta
        finite_differences.append(
            (np.asarray(rho_fn(theta.astype(np.float64) + tangent))
             - np.asarray(rho_fn(theta.astype(np.float64) - tangent))) / (2 * delta)
        )
    np.testing.assert_allclose(derivatives, finite_differences, rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(derivatives, derivatives.conj().transpose(0, 2, 1), atol=2e-13)
    np.testing.assert_allclose(np.trace(derivatives, axis1=1, axis2=2), 0, atol=2e-13)
    expected_gradient = np.array([np.trace(hamiltonian @ d).real for d in derivatives])
    np.testing.assert_allclose(evaluation["gradient"], expected_gradient, atol=2e-13)
    np.testing.assert_allclose(
        evaluation["qfim"],
        _explicit_sld_metric(np.asarray(evaluation["rho"]), derivatives),
        atol=2e-13,
    )


def test_update_uses_full_regularized_linear_solve(monkeypatch):
    theta = np.array([0.2, -0.7])
    qfim = np.array([[3.0, 1.2], [1.2, 2.0]])
    gradient = np.array([-1.0, 2.0])
    expected_direction = np.linalg.solve(qfim + 0.03 * np.eye(2), gradient)

    def no_inverse(*args, **kwargs):
        raise AssertionError("QNG must solve the linear system, not form an inverse")

    monkeypatch.setattr(np.linalg, "inv", no_inverse)
    monkeypatch.setattr(jnp.linalg, "inv", no_inverse)
    monkeypatch.setattr(np.linalg, "pinv", no_inverse)
    monkeypatch.setattr(jnp.linalg, "pinv", no_inverse)
    update = qng_step(
        theta, {"gradient": gradient, "qfim": qfim},
        learning_rate=0.1, regularization=0.03,
    )
    np.testing.assert_allclose(update["direction"], expected_direction, atol=2e-13)
    np.testing.assert_allclose(update["theta_next"], theta - 0.1 * expected_direction, atol=2e-13)
    np.testing.assert_array_equal(qfim, [[3.0, 1.2], [1.2, 2.0]])


def test_multistep_run_recomputes_current_state_gradient_and_metric():
    def rho_fn(theta):
        probability = jax.nn.sigmoid(theta[0])
        return jnp.diag(jnp.array([probability, 1 - probability])).astype(jnp.complex128)

    evaluate = make_qng_evaluator(rho_fn, np.diag([1.0, -1.0]))
    calls = []

    def record_evaluation(theta):
        calls.append(np.array(theta, copy=True))
        return evaluate(theta)

    result = run_qng(
        np.array([0.6]), record_evaluation,
        steps=3, learning_rate=0.2, regularization=0.05,
    )
    theta_history = np.asarray(result["theta_history"])
    assert theta_history.shape == (4, 1)
    assert np.asarray(result["energy_history"]).shape == (4,)
    assert np.asarray(result["gradient_history"]).shape == (3, 1)
    assert np.asarray(result["direction_history"]).shape == (3, 1)
    assert np.asarray(result["qfim_history"]).shape == (3, 1, 1)
    assert np.asarray(result["rho_eigenvalue_history"]).shape == (4, 2)
    np.testing.assert_allclose(calls, theta_history, atol=0)
    probability = 1 / (1 + np.exp(-theta_history[:, 0]))
    metric = probability * (1 - probability)
    np.testing.assert_allclose(result["qfim_history"], metric[:-1, None, None], atol=2e-13)
    np.testing.assert_allclose(result["gradient_history"], 2 * metric[:-1, None], atol=2e-13)
    np.testing.assert_allclose(result["energy_history"], 2 * probability - 1, atol=2e-13)
    np.testing.assert_allclose(
        theta_history[1:, 0],
        theta_history[:-1, 0] - 0.2 * 2 * metric[:-1] / (metric[:-1] + 0.05),
        atol=2e-13,
    )
    assert np.ptp(metric[:-1]) > 1e-3


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("setting", ["tau_rho", "negative_eigenvalue_tolerance"])
def test_invalid_density_thresholds_are_rejected(setting, value):
    kwargs = {setting: value}
    rho = np.diag([0.3, 0.7])
    derivatives = np.array([[[0.1, 0.0], [0.0, -0.1]]])
    with pytest.raises(ValueError):
        sld_qfim(rho, derivatives, **kwargs)
    with pytest.raises(ValueError):
        make_qng_evaluator(_ry_density, np.diag([1.0, -1.0]), **kwargs)


@pytest.mark.parametrize("value", [-1.0, 0.0, np.nan, np.inf])
@pytest.mark.parametrize("setting", ["learning_rate", "regularization"])
def test_invalid_update_hyperparameters_are_rejected(setting, value):
    kwargs = {"learning_rate": 0.1, "regularization": 0.01, setting: value}
    with pytest.raises(ValueError):
        qng_step(
            np.array([0.2]), {"gradient": np.array([0.3]), "qfim": np.ones((1, 1))},
            **kwargs,
        )


def test_zero_step_run_records_initial_point_and_empty_update_histories():
    evaluate = make_qng_evaluator(_ry_density, np.diag([1.0, -1.0]))
    result = run_qng(
        np.array([0.7]), evaluate, steps=0, learning_rate=0.1, regularization=0.01,
    )
    np.testing.assert_array_equal(result["theta_history"], [[0.7]])
    np.testing.assert_allclose(result["energy_history"], [np.cos(0.7)], atol=2e-13)
    assert np.asarray(result["gradient_history"]).shape == (0, 1)
    assert np.asarray(result["direction_history"]).shape == (0, 1)
    assert np.asarray(result["qfim_history"]).shape == (0, 1, 1)
    assert np.asarray(result["rho_eigenvalue_history"]).shape == (1, 2)


def _reference_pair_gate(block):
    """Build elementary rotations independently of the fused model kernels."""
    def ry(angle):
        cosine, sine = np.cos(angle / 2), np.sin(angle / 2)
        return np.array([[cosine, -sine], [sine, cosine]], dtype=np.complex128)

    def local(start):
        rz = np.diag(np.exp([-0.5j * block[start + 1], 0.5j * block[start + 1]]))
        return ry(block[start + 2]) @ rz @ ry(block[start])

    gate = np.kron(local(0), local(3))
    paulis = (
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    for angle, pauli in zip(block[6:9], paulis):
        gate = (
            np.cos(angle / 2) * np.eye(4)
            - 1j * np.sin(angle / 2) * np.kron(pauli, pauli)
        ) @ gate
    return np.kron(local(9), local(12)) @ gate


def _reference_full5_density(theta, *, reset):
    """Propagate full five-qubit matrices and average both reset outcomes."""
    pairs = ((1, 3), (2, 3), (0, 2), (0, 4))
    rho = np.zeros((32, 32), dtype=np.complex128)
    rho[0, 0] = 1
    for layer in np.asarray(theta).reshape(-1, 4, 15):
        for wires, block in zip(pairs, layer):
            gate = _reference_pair_gate(block)
            embedded = np.zeros((32, 32), dtype=np.complex128)
            for column in range(32):
                local_column = 2 * ((column >> (4 - wires[0])) & 1) + (
                    (column >> (4 - wires[1])) & 1
                )
                for local_row in range(4):
                    row = column
                    for position, wire in enumerate(wires):
                        mask = 1 << (4 - wire)
                        row &= ~mask
                        row |= ((local_row >> (1 - position)) & 1) << (4 - wire)
                    embedded[row, column] = gate[local_row, local_column]
            rho = embedded @ rho @ embedded.conj().T
        if reset:
            # Each branch keeps its actual probability: there is no postselection.
            blocks = rho.reshape(16, 2, 16, 2)
            reduced = blocks[:, 0, :, 0] + blocks[:, 1, :, 1]
            rho = np.kron(reduced, np.diag([1.0, 0.0]))
    return rho


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
@pytest.mark.parametrize("layers", [1, 2])
def test_circuit_reduction_derivatives_and_energy_match_full5_reference(circuit, layers):
    from common.numerics.hamiltonian import build_H_matrix_jax, hamiltonian_terms
    from common.runtime.qng_stage import make_circuit_density

    theta = np.random.default_rng(1804).uniform(-1.4, 1.4, 60 * layers)
    rho_fn = make_circuit_density(circuit, layers=layers)
    hamiltonian = np.asarray(build_H_matrix_jax(hamiltonian_terms(0.37), 4))
    evaluate = make_qng_evaluator(rho_fn, hamiltonian, jvp_chunk=8)
    evaluation = evaluate(theta)
    rho_full = _reference_full5_density(theta, reset=circuit == "reset")
    expected_rho = np.trace(rho_full.reshape(16, 2, 16, 2), axis1=1, axis2=3)
    actual_rho = np.asarray(evaluation["rho"])
    assert actual_rho.shape == (16, 16)
    assert np.asarray(evaluation["derivatives"]).shape == (60 * layers, 16, 16)
    assert np.asarray(evaluation["qfim"]).shape == (60 * layers, 60 * layers)
    np.testing.assert_allclose(actual_rho, expected_rho, atol=5e-14)
    np.testing.assert_allclose(np.trace(actual_rho), 1.0, atol=5e-14)
    assert np.linalg.eigvalsh(actual_rho).min() > -5e-14
    assert np.trace(actual_rho @ actual_rho).real < 0.99
    np.testing.assert_allclose(
        evaluation["energy"],
        np.trace(np.kron(hamiltonian, np.eye(2)) @ rho_full).real,
        atol=5e-13,
    )

    delta = 1e-5
    finite_differences = []
    for coordinate in range(theta.size):
        tangent = np.eye(theta.size)[coordinate] * delta
        density_plus = _reference_full5_density(theta + tangent, reset=circuit == "reset")
        density_minus = _reference_full5_density(theta - tangent, reset=circuit == "reset")
        derivative_full = (density_plus - density_minus) / (2 * delta)
        finite_differences.append(np.trace(
            derivative_full.reshape(16, 2, 16, 2), axis1=1, axis2=3,
        ))
    np.testing.assert_allclose(
        evaluation["derivatives"], finite_differences, rtol=5e-7, atol=5e-11,
    )
    expected_gradient = [np.trace(hamiltonian @ d).real for d in finite_differences]
    np.testing.assert_allclose(evaluation["gradient"], expected_gradient, rtol=1e-7, atol=2e-10)
    metric = np.asarray(evaluation["qfim"])
    np.testing.assert_allclose(metric, metric.T, atol=0)
    assert np.linalg.eigvalsh(metric).min() > -1e-10


def test_reset_matches_unitary_at_one_layer_and_changes_second_layer():
    from common.runtime.qng_stage import make_circuit_density

    theta = np.random.default_rng(1804).uniform(-1.4, 1.4, 120)
    unitary_one = make_circuit_density("unitary", layers=1)(theta[:60])
    reset_one = make_circuit_density("reset", layers=1)(theta[:60])
    np.testing.assert_allclose(unitary_one, reset_one, atol=5e-14)
    unitary_two = make_circuit_density("unitary", layers=2)(theta)
    reset_two = make_circuit_density("reset", layers=2)(theta)
    assert np.linalg.norm(np.asarray(unitary_two - reset_two)) > 1e-2
