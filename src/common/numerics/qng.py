"""Single-trial QNG with the full, unnormalised reduced-state SLD-QFIM.

Only the density-matrix function is differentiated by JAX. Spectral algebra
and the regularised solve use NumPy float64/complex128 on the host, outside
autodiff; neither the eigenvectors nor the QFIM are differentiated.
"""

from __future__ import annotations

import operator

import numpy as np

from common.runtime.dpqc_precision import ensure_jax_x64

ensure_jax_x64()

import jax
import jax.numpy as jnp


def _nonnegative(value, name, *, positive=False):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {qualifier}.")
    return value


def _integer(value, name, *, minimum):
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}.") from exc
    if isinstance(value, (bool, np.bool_)) or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return result


def _array(value, name, *, complex_value=False):
    raw = np.asarray(value)
    if not complex_value and np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real.")
    array = np.asarray(raw, dtype=np.complex128 if complex_value else np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _theta_array(theta):
    theta = _array(theta, "theta")
    if theta.ndim != 1 or theta.size == 0:
        raise ValueError("theta must have shape (P,) with P > 0.")
    return theta


def _density_spectrum(rho, negative_eigenvalue_tolerance):
    rho = _array(rho, "rho", complex_value=True)
    if rho.ndim != 2 or rho.shape[0] == 0 or rho.shape[0] != rho.shape[1]:
        raise ValueError("rho must have shape (d, d) with d > 0.")
    rho = 0.5 * (rho + rho.conj().T)
    if not np.isclose(np.trace(rho), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("rho must have unit trace.")
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    if eigenvalues[0] < -negative_eigenvalue_tolerance:
        raise ValueError(
            "rho has a negative eigenvalue beyond the allowed tolerance: "
            f"{eigenvalues[0]:.6g} < {-negative_eigenvalue_tolerance:.6g}."
        )
    # Clip negative roundoff only; positive eigenvalues are never truncated.
    return rho, np.maximum(eigenvalues, 0.0), eigenvectors


def _derivative_array(derivatives, dimension):
    derivatives = _array(derivatives, "derivatives", complex_value=True)
    if (
        derivatives.ndim != 3 or derivatives.shape[0] == 0
        or derivatives.shape[1:] != (dimension, dimension)
    ):
        raise ValueError("derivatives must have shape (P, d, d) with P > 0.")
    return 0.5 * (derivatives + derivatives.conj().swapaxes(1, 2))


def _qfim_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho):
    sums = eigenvalues[:, None] + eigenvalues[None, :]
    weights = np.zeros_like(sums)
    # np.where(1 / sums, ...) would still divide by excluded zero entries.
    np.divide(1.0, sums, out=weights, where=sums > tau_rho)
    in_eigenbasis = eigenvectors.conj().T @ derivatives @ eigenvectors
    weighted = (in_eigenbasis * np.sqrt(2.0 * weights)).reshape(
        derivatives.shape[0], -1,
    )
    qfim = np.real(weighted @ weighted.conj().T)
    qfim = np.asarray(0.5 * (qfim + qfim.T), dtype=np.float64)
    if not np.all(np.isfinite(qfim)):
        raise FloatingPointError("SLD-QFIM contains non-finite values.")
    return qfim


def sld_qfim(
    rho, derivatives, *, tau_rho=1e-12, negative_eigenvalue_tolerance=1e-12,
):
    """Return the full SLD-QFIM for ``D[i] = partial_i rho``.

    Include every pair with ``p[a] + p[b] > tau_rho``, including pairs
    with just one zero eigenvalue. For a pure output this is four times
    the Fubini--Study metric. No rank threshold or normalisation is used.
    """
    tau_rho = _nonnegative(tau_rho, "tau_rho")
    tolerance = _nonnegative(
        negative_eigenvalue_tolerance, "negative_eigenvalue_tolerance",
    )
    rho, eigenvalues, eigenvectors = _density_spectrum(rho, tolerance)
    derivatives = _derivative_array(derivatives, rho.shape[0])
    return _qfim_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho)


def make_qng_evaluator(
    rho_fn, hamiltonian, *, tau_rho=1e-12,
    negative_eigenvalue_tolerance=1e-12, jvp_chunk=8,
):
    """Evaluate rho, D, E, b and F at the same current parameter vector.

    ``rho_fn`` must be JAX differentiable and return the reduced state in
    the same computational basis as the fixed ``hamiltonian``. Derivative
    directions are processed in chunks, but the returned F contains all
    parameter correlations. The returned callable is deliberately not a
    JIT/autodiff target, so invalid density spectra raise normal exceptions.
    """
    ensure_jax_x64()
    tau_rho = _nonnegative(tau_rho, "tau_rho")
    tolerance = _nonnegative(
        negative_eigenvalue_tolerance, "negative_eigenvalue_tolerance",
    )
    jvp_chunk = _integer(jvp_chunk, "jvp_chunk", minimum=1)
    hamiltonian = _array(hamiltonian, "hamiltonian", complex_value=True).copy()
    if (
        hamiltonian.ndim != 2 or hamiltonian.shape[0] == 0
        or hamiltonian.shape[0] != hamiltonian.shape[1]
    ):
        raise ValueError("hamiltonian must have shape (d, d).")
    if not np.allclose(hamiltonian, hamiltonian.conj().T, rtol=0, atol=1e-12):
        raise ValueError("hamiltonian must be Hermitian.")

    def density(theta):
        return jnp.asarray(rho_fn(theta), dtype=jnp.complex128)

    @jax.jit
    def state_and_derivatives(theta):
        rho, rho_jvp = jax.linearize(density, theta)
        count = theta.shape[0]
        chunk = min(jvp_chunk, count)
        padding = (-count) % chunk
        directions = jnp.pad(jnp.eye(count, dtype=jnp.float64), ((0, padding), (0, 0)))
        blocks = directions.reshape((-1, chunk, count))
        derivatives = jax.lax.map(jax.vmap(rho_jvp), blocks)
        derivatives = derivatives.reshape((-1,) + rho.shape)[:count]
        return rho, derivatives

    def evaluate(theta):
        ensure_jax_x64()
        theta = _theta_array(theta)
        rho, derivatives = state_and_derivatives(jnp.asarray(theta, dtype=jnp.float64))
        rho, eigenvalues, eigenvectors = _density_spectrum(rho, tolerance)
        if rho.shape != hamiltonian.shape:
            raise ValueError("rho and hamiltonian must have the same shape and basis.")
        derivatives = _derivative_array(derivatives, rho.shape[0])
        energy = np.float64(np.real(np.einsum("ab,ba->", hamiltonian, rho)))
        gradient = np.asarray(
            np.real(np.einsum("ab,iba->i", hamiltonian, derivatives)), dtype=np.float64,
        )
        qfim = _qfim_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho)
        if not np.isfinite(energy) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Energy or energy gradient is non-finite.")
        return {
            "rho": rho, "derivatives": derivatives, "energy": energy,
            "gradient": gradient, "qfim": qfim, "rho_eigenvalues": eigenvalues,
        }

    return evaluate


def qng_step(theta, evaluation, *, learning_rate, regularization):
    """Solve ``(F + regularization I) v = b`` and return ``theta - eta v``.

    ``evaluation`` must have been computed at ``theta``. The unshifted F is
    never modified. No inverse, pseudoinverse, angle wrapping, or eigenvalue
    truncation is applied to the update.
    """
    theta = _theta_array(theta)
    learning_rate = _nonnegative(learning_rate, "learning_rate", positive=True)
    regularization = _nonnegative(regularization, "regularization", positive=True)
    gradient = _array(evaluation["gradient"], "gradient")
    qfim = _array(evaluation["qfim"], "qfim")
    if gradient.shape != theta.shape or qfim.shape != (theta.size, theta.size):
        raise ValueError("gradient and qfim must have shapes (P,) and (P, P).")
    regularized = qfim + regularization * np.eye(theta.size, dtype=np.float64)
    direction = np.linalg.solve(regularized, gradient)
    theta_next = theta - learning_rate * direction
    if not np.all(np.isfinite(direction)) or not np.all(np.isfinite(theta_next)):
        raise FloatingPointError("Regularised QNG update contains non-finite values.")
    return {
        "theta_next": theta_next, "direction": direction,
        "regularized_qfim": regularized,
    }


def run_qng(theta0, evaluate, *, steps, learning_rate, regularization):
    """Run one trial with fixed hyperparameters and reevaluate every step.

    State/energy histories include the final iterate (``steps + 1`` entries).
    Gradient, direction and *unregularised* full-QFIM histories describe the
    ``steps`` updates, with entry t evaluated at ``theta_history[t]``.
    """
    steps = _integer(steps, "steps", minimum=0)
    learning_rate = _nonnegative(learning_rate, "learning_rate", positive=True)
    regularization = _nonnegative(regularization, "regularization", positive=True)
    theta = _theta_array(theta0).copy()
    count = theta.size
    result = {
        "theta_history": np.empty((steps + 1, count), dtype=np.float64),
        "energy_history": np.empty(steps + 1, dtype=np.float64),
        "gradient_history": np.empty((steps, count), dtype=np.float64),
        "direction_history": np.empty((steps, count), dtype=np.float64),
        "qfim_history": np.empty((steps, count, count), dtype=np.float64),
    }
    for step in range(steps + 1):
        evaluation = evaluate(theta)
        result["theta_history"][step] = theta
        result["energy_history"][step] = evaluation["energy"]
        if step == 0:
            dimension = np.asarray(evaluation["rho_eigenvalues"]).size
            result["rho_eigenvalue_history"] = np.empty(
                (steps + 1, dimension), dtype=np.float64,
            )
        result["rho_eigenvalue_history"][step] = evaluation["rho_eigenvalues"]
        if step == steps:
            break
        update = qng_step(
            theta, evaluation, learning_rate=learning_rate, regularization=regularization,
        )
        result["gradient_history"][step] = evaluation["gradient"]
        result["direction_history"][step] = update["direction"]
        result["qfim_history"][step] = evaluation["qfim"]
        theta = update["theta_next"]
    return result
