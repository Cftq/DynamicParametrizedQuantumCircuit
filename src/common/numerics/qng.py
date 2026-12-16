"""Single-trial QNG with the unnormalised reduced-state SLD-QFIM.

Only the density-matrix function is differentiated by JAX. The density
eigendecomposition and regularised updates use NumPy float64/complex128 on
the host, outside autodiff. Diagonal tangent contractions run on the selected
JAX device; neither the eigenvectors nor the QFIM are differentiated.
"""

from __future__ import annotations

import operator
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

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


def _qfim_diagonal_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho):
    """Contract each tangent with itself, never forming parameter pairs."""
    sums = eigenvalues[:, None] + eigenvalues[None, :]
    weights = np.zeros_like(sums)
    np.divide(2.0, sums, out=weights, where=sums > tau_rho)
    in_eigenbasis = eigenvectors.conj().T @ derivatives @ eigenvectors
    diagonal = np.einsum(
        "iab,ab,iab->i", in_eigenbasis.conj(), weights, in_eigenbasis,
    ).real
    diagonal = np.asarray(diagonal, dtype=np.float64)
    if not np.all(np.isfinite(diagonal)):
        raise FloatingPointError("SLD-QFIM diagonal contains non-finite values.")
    return diagonal


def sld_qfim_diagonal(
    rho, derivatives, *, tau_rho=1e-12, negative_eigenvalue_tolerance=1e-12,
):
    """Return only F_ii, using the full SLD-QFIM's cutoff and normalization.

    Computes ``sum_ab 2*abs((U.H @ D_i @ U)[a,b])**2/(p[a]+p[b])``
    over included spectral pairs. No off-diagonal parameter pairs, Gram
    factor or P-by-P metric are constructed.
    """
    tau_rho = _nonnegative(tau_rho, "tau_rho")
    tolerance = _nonnegative(
        negative_eigenvalue_tolerance, "negative_eigenvalue_tolerance",
    )
    rho, eigenvalues, eigenvectors = _density_spectrum(rho, tolerance)
    derivatives = _derivative_array(derivatives, rho.shape[0])
    return _qfim_diagonal_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho)


def _gram_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho):
    """Pack Hermitian tangents into d**2 real rows, without forming F."""
    in_eigenbasis = eigenvectors.conj().T @ derivatives @ eigenvectors
    diagonal_weights = np.zeros_like(eigenvalues)
    # The dense implementation thresholds sums, including the diagonal 2*p.
    np.divide(
        1.0, np.sqrt(eigenvalues), out=diagonal_weights,
        where=2.0 * eigenvalues > tau_rho,
    )
    first, second = np.triu_indices(eigenvalues.size, k=1)
    sums = eigenvalues[first] + eigenvalues[second]
    offdiagonal_weights = np.zeros_like(sums)
    np.divide(2.0, np.sqrt(sums), out=offdiagonal_weights, where=sums > tau_rho)
    diagonal = np.real(np.diagonal(in_eigenbasis, axis1=1, axis2=2))
    offdiagonal = in_eigenbasis[:, first, second]
    gram = np.concatenate((
        diagonal * diagonal_weights,
        offdiagonal.real * offdiagonal_weights,
        offdiagonal.imag * offdiagonal_weights,
    ), axis=1).T.copy()
    if not np.all(np.isfinite(gram)):
        raise FloatingPointError("SLD-QFIM Gram factor contains non-finite values.")
    return gram


def sld_qfim_gram(
    rho, derivatives, *, tau_rho=1e-12, negative_eigenvalue_tolerance=1e-12,
):
    """Return real A of shape (d**2, P), with ``A.T @ A == sld_qfim(...)``.

    Excluded spectral pairs remain zero rows, keeping cache shapes fixed.
    The density eigenvalue sum cutoff is identical to the dense definition;
    it is unrelated to any optional approximation rank.
    """
    tau_rho = _nonnegative(tau_rho, "tau_rho")
    tolerance = _nonnegative(
        negative_eigenvalue_tolerance, "negative_eigenvalue_tolerance",
    )
    rho, eigenvalues, eigenvectors = _density_spectrum(rho, tolerance)
    derivatives = _derivative_array(derivatives, rho.shape[0])
    return _gram_from_spectrum(derivatives, eigenvalues, eigenvectors, tau_rho)


def factor_qng_gram(gram, *, regularization, metric_rank=None):
    """Cache A and Cholesky of the smaller regularized primal/dual system.

    ``metric_rank=None`` performs no SVD. A positive rank retains at most
    min(A.shape) singular directions, with effective A = Sigma_r V_r.T.
    No parameter-square array is formed when the dual system is smaller.
    """
    gram = _array(gram, "gram")
    if gram.ndim != 2 or min(gram.shape) == 0:
        raise ValueError("gram must have shape (M, P) with M, P > 0.")
    regularization = _nonnegative(regularization, "regularization", positive=True)
    singular_values = np.empty(0, dtype=np.float64)
    if metric_rank is not None:
        metric_rank = _integer(metric_rank, "metric_rank", minimum=1)
        _, singular_values, right = np.linalg.svd(gram, full_matrices=False)
        retained_rank = min(metric_rank, singular_values.size)
        gram = singular_values[:retained_rank, None] * right[:retained_rank]
    else:
        retained_rank = min(gram.shape)
        gram = gram.copy()
    solve_space = "primal" if gram.shape[1] <= gram.shape[0] else "dual"
    regularized = gram.T @ gram if solve_space == "primal" else gram @ gram.T
    regularized.flat[::regularized.shape[0] + 1] += regularization
    cholesky = np.linalg.cholesky(regularized)
    if not np.all(np.isfinite(cholesky)):
        raise FloatingPointError("Regularised Gram factorization is non-finite.")
    return {
        "gram": gram, "cholesky": cholesky, "solve_space": solve_space,
        "regularization": regularization, "retained_rank": retained_rank,
        "singular_values": singular_values,
        "cache_bytes": gram.nbytes + cholesky.nbytes + singular_values.nbytes,
    }


def _cholesky_solve(cholesky, right):
    intermediate = solve_triangular(cholesky, right, lower=True, check_finite=False)
    return solve_triangular(
        cholesky, intermediate, lower=True, trans="T", check_finite=False,
    )


def solve_qng_gram(factor, gradient, *, residual_tolerance=1e-7):
    """Solve with a cached factor and verify the residual against its metric.

    At most two iterative refinements reduce Woodbury cancellation error.
    Residuals use A.T@(A@v) + lambda*v, never a dense QFIM on the dual path.
    """
    gradient = _array(gradient, "gradient")
    gram = factor["gram"]
    if gradient.shape != (gram.shape[1],):
        raise ValueError("gradient must have shape (P,) matching gram.")
    residual_tolerance = _nonnegative(
        residual_tolerance, "residual_tolerance", positive=True,
    )
    regularization = factor["regularization"]

    def solve(right):
        if factor["solve_space"] == "primal":
            return _cholesky_solve(factor["cholesky"], right)
        projected = _cholesky_solve(factor["cholesky"], gram @ right)
        return (right - gram.T @ projected) / regularization

    direction = solve(gradient)
    gradient_norm = max(float(np.linalg.norm(gradient)), np.finfo(np.float64).tiny)
    refinement_steps = 0
    while True:
        residual = gradient - (gram.T @ (gram @ direction) + regularization * direction)
        residual_norm = float(np.linalg.norm(residual))
        relative_residual = residual_norm / gradient_norm
        if not np.all(np.isfinite(direction)) or not np.isfinite(relative_residual):
            raise FloatingPointError("Regularised QNG solve is non-finite.")
        if relative_residual <= residual_tolerance:
            break
        if refinement_steps == 2:
            raise FloatingPointError(
                f"QNG solve relative residual {relative_residual:.6g} exceeds "
                f"tolerance {residual_tolerance:.6g}."
            )
        direction += solve(residual)
        refinement_steps += 1
    return {
        "direction": direction, "residual_norm": residual_norm,
        "relative_residual": relative_residual, "refinement_steps": refinement_steps,
    }


def make_qng_evaluator(
    rho_fn, hamiltonian, *, tau_rho=1e-12,
    negative_eigenvalue_tolerance=1e-12, jvp_chunk=8,
):
    """Build reusable dense/Gram/diagonal and current-energy AD evaluators.

    ``rho_fn`` must be JAX differentiable and return the reduced state in
    the same computational basis as the fixed ``hamiltonian``. Derivative
    directions are processed in chunks without allocating a P-by-P identity.
    Calling the result preserves the original dense API; ``.gram(theta)``
    returns A instead of F, and ``.value_and_grad(theta)`` uses reverse-mode
    AD without density tangents or metric construction. ``.value(theta)``
    only evaluates the state/energy. The host density eigendecomposition is
    deliberately outside JIT/autodiff, so invalid spectra raise normal exceptions.
    ``.diagonal(theta)`` contracts each JVP chunk immediately into F_ii and
    the energy gradient, retaining neither all tangents nor a Gram factor.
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

    hamiltonian_jax = jnp.asarray(hamiltonian)

    def energy_with_state(theta):
        rho = density(theta)
        return jnp.real(jnp.einsum("ab,ba->", hamiltonian_jax, rho)), rho

    state_and_energy = jax.jit(energy_with_state)
    state_energy_gradient = jax.jit(jax.value_and_grad(energy_with_state, has_aux=True))

    @jax.jit
    def state_and_derivatives(theta):
        rho, rho_jvp = jax.linearize(density, theta)
        count = theta.shape[0]
        chunk = min(jvp_chunk, count)
        def derivative_block(block):
            indices = block * chunk + jnp.arange(chunk)
            directions = jax.nn.one_hot(indices, count, dtype=jnp.float64)
            return jax.vmap(rho_jvp)(directions)

        derivatives = jax.lax.map(derivative_block, jnp.arange((count + chunk - 1) // chunk))
        derivatives = derivatives.reshape((-1,) + rho.shape)[:count]
        return rho, derivatives

    @jax.jit
    def diagonal_and_gradient(theta, eigenvectors, weights):
        # Spectral data are supplied by the same host eigensolver as dense F;
        # only rho(theta) is differentiated. Map outputs contain two scalars
        # per parameter, rather than a density tangent for every parameter.
        _, rho_jvp = jax.linearize(density, theta)
        count = theta.shape[0]
        chunk = min(jvp_chunk, count)

        def contract_block(block):
            indices = block * chunk + jnp.arange(chunk)
            directions = jax.nn.one_hot(indices, count, dtype=jnp.float64)
            derivatives = jax.vmap(rho_jvp)(directions)
            derivatives = 0.5 * (
                derivatives + jnp.conjugate(jnp.swapaxes(derivatives, 1, 2))
            )
            in_eigenbasis = eigenvectors.conj().T @ derivatives @ eigenvectors
            diagonal = jnp.real(jnp.einsum(
                "iab,ab,iab->i", in_eigenbasis.conj(), weights, in_eigenbasis,
            ))
            gradient = jnp.real(jnp.einsum("ab,iba->i", hamiltonian_jax, derivatives))
            return diagonal, gradient

        diagonal, gradient = jax.lax.map(
            contract_block, jnp.arange((count + chunk - 1) // chunk),
        )
        return diagonal.reshape(-1)[:count], gradient.reshape(-1)[:count]

    def validate_state(rho):
        rho, eigenvalues, eigenvectors = _density_spectrum(rho, tolerance)
        if rho.shape != hamiltonian.shape:
            raise ValueError("rho and hamiltonian must have the same shape and basis.")
        return rho, eigenvalues, eigenvectors

    def evaluate_metric(theta, *, dense):
        ensure_jax_x64()
        theta = _theta_array(theta)
        started = perf_counter()
        rho, derivatives = state_and_derivatives(jnp.asarray(theta, dtype=jnp.float64))
        rho, eigenvalues, eigenvectors = validate_state(rho)
        derivatives = _derivative_array(derivatives, rho.shape[0])
        gradient_started = perf_counter()
        energy = np.float64(np.real(np.einsum("ab,ba->", hamiltonian, rho)))
        gradient = np.asarray(
            np.real(np.einsum("ab,iba->i", hamiltonian, derivatives)), dtype=np.float64,
        )
        gradient_seconds = perf_counter() - gradient_started
        metric_fn = _qfim_from_spectrum if dense else _gram_from_spectrum
        metric = metric_fn(derivatives, eigenvalues, eigenvectors, tau_rho)
        if not np.isfinite(energy) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Energy or energy gradient is non-finite.")
        return {
            "rho": rho, "derivatives": derivatives, "energy": energy,
            "gradient": gradient, "qfim" if dense else "gram": metric,
            "rho_eigenvalues": eigenvalues, "gradient_seconds": gradient_seconds,
            "metric_seconds": perf_counter() - started - gradient_seconds,
        }

    def evaluate(theta):
        return evaluate_metric(theta, dense=True)

    def gram(theta):
        return evaluate_metric(theta, dense=False)

    def diagonal(theta):
        ensure_jax_x64()
        theta = _theta_array(theta)
        started = perf_counter()
        # Evaluate/validate the state before constructing spectral weights.
        # Re-evaluating density inside the JVP runner keeps its linearization
        # local to one compiled call and its tangent storage bounded by chunk.
        energy, rho = state_and_energy(jnp.asarray(theta, dtype=jnp.float64))
        rho, eigenvalues, eigenvectors = validate_state(rho)
        sums = eigenvalues[:, None] + eigenvalues[None, :]
        weights = np.zeros_like(sums)
        np.divide(2.0, sums, out=weights, where=sums > tau_rho)
        qfim_diagonal, gradient = diagonal_and_gradient(
            jnp.asarray(theta, dtype=jnp.float64),
            jnp.asarray(eigenvectors), jnp.asarray(weights),
        )
        qfim_diagonal = _array(qfim_diagonal, "qfim_diagonal")
        gradient = _array(gradient, "gradient")
        energy = np.float64(energy)
        if not np.isfinite(energy):
            raise FloatingPointError("Energy is non-finite.")
        return {
            "rho": rho, "energy": energy, "gradient": gradient,
            "qfim_diagonal": qfim_diagonal, "rho_eigenvalues": eigenvalues,
            # The streamed contractions share their JVP execution; account
            # for that whole operation as metric time, as on refresh steps.
            "gradient_seconds": 0.0, "metric_seconds": perf_counter() - started,
        }

    def value_and_grad(theta):
        ensure_jax_x64()
        theta = _theta_array(theta)
        (energy, rho), gradient = state_energy_gradient(jnp.asarray(theta, dtype=jnp.float64))
        rho, eigenvalues, _ = validate_state(rho)
        energy = np.float64(energy)
        gradient = _array(gradient, "gradient")
        if not np.isfinite(energy):
            raise FloatingPointError("Energy is non-finite.")
        return {
            "rho": rho, "energy": energy, "gradient": gradient,
            "rho_eigenvalues": eigenvalues,
        }

    def value(theta):
        ensure_jax_x64()
        theta = _theta_array(theta)
        energy, rho = state_and_energy(jnp.asarray(theta, dtype=jnp.float64))
        rho, eigenvalues, _ = validate_state(rho)
        energy = np.float64(energy)
        if not np.isfinite(energy):
            raise FloatingPointError("Energy is non-finite.")
        return {"rho": rho, "energy": energy, "rho_eigenvalues": eigenvalues}

    warmed = set()

    def warmup(theta, *, metric=True, gradient=False, value=True, diagonal=False):
        """Compile once per shape and synchronize warmup outside timed updates."""
        theta = jnp.asarray(_theta_array(theta), dtype=jnp.float64)
        functions = []
        if metric and not diagonal:
            functions.append(("derivatives", state_and_derivatives))
        if gradient:
            functions.append(("gradient", state_energy_gradient))
        if value:
            functions.append(("value", state_and_energy))
        compile_seconds = warmup_seconds = 0.0
        for name, function in functions:
            signature = (name, theta.shape)
            if signature in warmed:
                continue
            started = perf_counter()
            compiled = function.lower(theta).compile()
            compile_seconds += perf_counter() - started
            started = perf_counter()
            jax.block_until_ready(compiled(theta))
            warmup_seconds += perf_counter() - started
            warmed.add(signature)
        if metric and diagonal:
            signature = ("diagonal", theta.shape)
            if signature not in warmed:
                dimension = hamiltonian.shape[0]
                arguments = (
                    theta, jnp.eye(dimension, dtype=jnp.complex128),
                    jnp.ones((dimension, dimension), dtype=jnp.float64),
                )
                started = perf_counter()
                compiled = diagonal_and_gradient.lower(*arguments).compile()
                compile_seconds += perf_counter() - started
                started = perf_counter()
                jax.block_until_ready(compiled(*arguments))
                warmup_seconds += perf_counter() - started
                warmed.add(signature)
        return {"compile_seconds": compile_seconds, "warmup_seconds": warmup_seconds}

    evaluate.gram = gram
    evaluate.diagonal = diagonal
    evaluate.value_and_grad = value_and_grad
    evaluate.value = value
    evaluate.warmup = warmup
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
    residual_norm = float(np.linalg.norm(regularized @ direction - gradient))
    relative_residual = residual_norm / max(
        float(np.linalg.norm(gradient)), np.finfo(np.float64).tiny,
    )
    if not np.isfinite(relative_residual) or relative_residual > 1e-7:
        raise FloatingPointError(
            f"Dense QNG solve relative residual {relative_residual:.6g} "
            "exceeds tolerance 1e-7."
        )
    return {
        "theta_next": theta_next, "direction": direction,
        "regularized_qfim": regularized, "residual_norm": residual_norm,
        "relative_residual": relative_residual, "refinement_steps": 0,
    }


def qng_diagonal_step(theta, evaluation, *, learning_rate, regularization):
    """Apply ``delta_i = -eta * gradient_i / (F_ii + lambda)`` in O(P).

    Accepts a vector ``evaluation['qfim_diagonal']``; no matrix or linear
    solve is used, including for zero diagonal entries.
    """
    theta = _theta_array(theta)
    learning_rate = _nonnegative(learning_rate, "learning_rate", positive=True)
    regularization = _nonnegative(regularization, "regularization", positive=True)
    gradient = _array(evaluation["gradient"], "gradient")
    diagonal = _array(evaluation["qfim_diagonal"], "qfim_diagonal")
    if gradient.shape != theta.shape or diagonal.shape != theta.shape:
        raise ValueError("gradient and qfim_diagonal must have shape (P,).")
    if np.any(diagonal < 0):
        raise ValueError("qfim_diagonal must be nonnegative.")
    regularized = diagonal + regularization
    direction = gradient / regularized
    theta_next = theta - learning_rate * direction
    if not np.all(np.isfinite(direction)) or not np.all(np.isfinite(theta_next)):
        raise FloatingPointError("Regularised QNG update contains non-finite values.")
    residual_norm = float(np.linalg.norm(regularized * direction - gradient))
    relative_residual = residual_norm / max(
        float(np.linalg.norm(gradient)), np.finfo(np.float64).tiny,
    )
    if not np.isfinite(relative_residual) or relative_residual > 1e-7:
        raise FloatingPointError(
            f"Diagonal QNG solve relative residual {relative_residual:.6g} "
            "exceeds tolerance 1e-7."
        )
    return {
        "theta_next": theta_next, "direction": direction,
        "regularized_qfim_diagonal": regularized, "residual_norm": residual_norm,
        "relative_residual": relative_residual, "refinement_steps": 0,
    }


def run_qng(
    theta0, evaluate, *, steps, learning_rate, regularization, solver="exact",
    metric_refresh=20, metric_rank=None, store_qfim_history=None,
    history_mode="full", sample_every=100,
):
    """Run one trial, keeping every gradient current and metric caches local.

    ``history_mode="full"`` preserves the original full update histories.
    Fast solvers require the extra methods from ``make_qng_evaluator`` and,
    in full history mode, store effective-Gram snapshots at metric refreshes.
    ``metric_source_steps[t]`` identifies the snapshot used for update t.
    Optional dense histories preserve one entry per update, repeating cached
    metrics. ``qfim_history_steps`` identifies their source refresh iterates.

    ``history_mode="compact"`` stores energy, gradient norm, density spectrum,
    and scalar diagnostics per step, and theta only every ``sample_every``
    steps, always including the initial and final iterate. Explicit
    ``theta_history_steps`` identifies the stored iterates in both modes.
    Gradient, direction, dense-QFIM and Gram histories are empty in compact
    mode; only the current metric cache is retained during optimization.
    This changes storage only, never the optimization updates.

    ``solver='diagonal'`` (alias ``'QNG'``/``'qng'``) recomputes only F_ii
    at each update and divides the gradient componentwise by F_ii + lambda.
    In full history mode the existing qfim_history stores diagonal matrices
    by default for compatibility; set store_qfim_history=False to omit these
    O(steps*P**2) archives. Compact mode never constructs these matrices.

    JAX compilation and first executions are measured before optimization.
    Metric timing includes density tangents and host spectral algebra. Refresh
    gradients reuse those current tangents; other updates use scalar-energy
    AD. Memory statistics
    count retained NumPy arrays, not process RSS or JAX/device workspaces.
    """
    total_started = perf_counter()
    steps = _integer(steps, "steps", minimum=0)
    learning_rate = _nonnegative(learning_rate, "learning_rate", positive=True)
    regularization = _nonnegative(regularization, "regularization", positive=True)
    if solver in ("QNG", "qng"):
        solver = "diagonal"
    choices = ("exact", "woodbury", "cached_woodbury", "cached_lowrank", "diagonal")
    if solver not in choices:
        raise ValueError(f"solver must be one of {choices}.")
    if history_mode not in ("full", "compact"):
        raise ValueError("history_mode must be 'full' or 'compact'.")
    compact = history_mode == "compact"
    sample_every = _integer(sample_every, "sample_every", minimum=1)
    metric_refresh = _integer(metric_refresh, "metric_refresh", minimum=1)
    if metric_rank is not None:
        metric_rank = _integer(metric_rank, "metric_rank", minimum=1)
        if solver != "cached_lowrank":
            raise ValueError("metric_rank is only supported by cached_lowrank.")
    if store_qfim_history is None:
        store_qfim_history = not compact and solver in ("exact", "diagonal")
    elif not isinstance(store_qfim_history, (bool, np.bool_)):
        raise ValueError("store_qfim_history must be a boolean or None.")
    if compact and store_qfim_history:
        raise ValueError("store_qfim_history=True requires history_mode='full'.")
    diagonal = solver == "diagonal"
    fast = solver not in ("exact", "diagonal")
    if diagonal and not all(callable(getattr(evaluate, name, None)) for name in (
        "diagonal", "value",
    )):
        raise ValueError("Diagonal QNG requires an evaluator with diagonal and value methods.")
    if fast and not all(callable(getattr(evaluate, name, None)) for name in (
        "gram", "value_and_grad", "value",
    )):
        raise ValueError("Fast QNG requires an evaluator with gram, value_and_grad and value methods.")
    refresh = 1 if solver in ("exact", "woodbury", "diagonal") else metric_refresh
    theta = _theta_array(theta0).copy()
    count = theta.size
    theta_steps = np.arange(0, steps + 1, sample_every if compact else 1, dtype=np.int64)
    if theta_steps[-1] != steps:
        theta_steps = np.append(theta_steps, steps)
    theta_index = 0
    result = {
        "history_mode": np.asarray(history_mode),
        "sample_every": np.asarray(sample_every, dtype=np.int64),
        "theta_history_steps": theta_steps,
        "theta_history": np.empty((theta_steps.size, count), dtype=np.float64),
        "energy_history": np.empty(steps + 1, dtype=np.float64),
        "gradient_history": np.empty((0 if compact else steps, count), dtype=np.float64),
        "direction_history": np.empty((0 if compact else steps, count), dtype=np.float64),
        "gradient_norm_history": np.empty(steps, dtype=np.float64),
        "metric_source_steps": np.empty(steps, dtype=np.int64),
        "residual_norm_history": np.empty(steps, dtype=np.float64),
        "relative_residual_history": np.empty(steps, dtype=np.float64),
        "refinement_steps_history": np.zeros(steps, dtype=np.int64),
        "elapsed_seconds_history": np.empty(steps + 1, dtype=np.float64),
    }
    for name in ("gradient", "metric", "factorization", "solve", "step"):
        result[f"{name}_seconds_history"] = np.zeros(steps, dtype=np.float64)
    qfim_history, gram_history, update_steps, qfim_steps = [], [], [], []
    solve_spaces, retained_ranks = [], []
    factor = None
    cached_dense = None
    cache_bytes_peak = 0
    warmup = {"compile_seconds": 0.0, "warmup_seconds": 0.0}
    if callable(getattr(evaluate, "warmup", None)):
        warmup_kwargs = {"diagonal": True} if diagonal else {}
        warmup = evaluate.warmup(
            theta, metric=steps > 0,
            gradient=fast and steps > 1 and refresh > 1, value=True,
            **warmup_kwargs,
        )
    optimization_started = perf_counter()
    for step in range(steps + 1):
        step_started = perf_counter()
        if step == steps and callable(getattr(evaluate, "value", None)):
            evaluation = evaluate.value(theta)
        elif diagonal:
            evaluation = evaluate.diagonal(theta)
            gradient_seconds = float(evaluation.get("gradient_seconds", 0.0))
            result["gradient_seconds_history"][step] = gradient_seconds
            result["metric_seconds_history"][step] = (
                perf_counter() - step_started - gradient_seconds
            )
        elif fast and step % refresh == 0:
            evaluation = evaluate.gram(theta)
            gradient_seconds = float(evaluation.get("gradient_seconds", 0.0))
            result["gradient_seconds_history"][step] = gradient_seconds
            result["metric_seconds_history"][step] = (
                perf_counter() - step_started - gradient_seconds
            )
        elif fast:
            evaluation = evaluate.value_and_grad(theta)
            result["gradient_seconds_history"][step] = perf_counter() - step_started
        else:
            evaluation = evaluate(theta)
            if step < steps:
                gradient_seconds = float(evaluation.get("gradient_seconds", 0.0))
                result["gradient_seconds_history"][step] = gradient_seconds
                result["metric_seconds_history"][step] = (
                    perf_counter() - step_started - gradient_seconds
                )
        if theta_index < theta_steps.size and step == theta_steps[theta_index]:
            result["theta_history"][theta_index] = theta
            theta_index += 1
        result["energy_history"][step] = evaluation["energy"]
        if step == 0:
            dimension = np.asarray(evaluation["rho_eigenvalues"]).size
            result["rho_eigenvalue_history"] = np.empty(
                (steps + 1, dimension), dtype=np.float64,
            )
        result["rho_eigenvalue_history"][step] = evaluation["rho_eigenvalues"]
        result["elapsed_seconds_history"][step] = perf_counter() - optimization_started
        if step == steps:
            break
        gradient = _array(evaluation["gradient"], "gradient")
        if gradient.shape != theta.shape:
            raise ValueError("gradient must have shape (P,).")
        if diagonal:
            qfim_diagonal = _array(evaluation["qfim_diagonal"], "qfim_diagonal")
            if qfim_diagonal.shape != (count,):
                raise ValueError("qfim_diagonal must have shape (P,).")
            update_steps.append(step)
            solve_spaces.append("diag")
            retained_ranks.append(count)
            cache_bytes_peak = max(cache_bytes_peak, 2 * qfim_diagonal.nbytes)
            if store_qfim_history:
                # Preserve the archived dense shape only when history was
                # requested. The optimization itself never needs a matrix.
                qfim_history.append(np.diag(qfim_diagonal))
                qfim_steps.append(step)
            started = perf_counter()
            update = qng_diagonal_step(
                theta, evaluation, learning_rate=learning_rate,
                regularization=regularization,
            )
        elif fast:
            if step % refresh == 0:
                started = perf_counter()
                factor = factor_qng_gram(
                    evaluation["gram"], regularization=regularization,
                    metric_rank=metric_rank if solver == "cached_lowrank" else None,
                )
                result["factorization_seconds_history"][step] = perf_counter() - started
                if not compact:
                    # The cache and its history snapshot share immutable storage.
                    gram_history.append(factor["gram"])
                if store_qfim_history:
                    cached_dense = factor["gram"].T @ factor["gram"]
                update_steps.append(step)
                solve_spaces.append(factor["solve_space"])
                retained_ranks.append(factor["retained_rank"])
                cache_bytes_peak = max(cache_bytes_peak, factor["cache_bytes"])
            if store_qfim_history:
                qfim_history.append(cached_dense)
                qfim_steps.append(update_steps[-1])
            started = perf_counter()
            update = solve_qng_gram(factor, gradient)
        else:
            qfim = _array(evaluation["qfim"], "qfim")
            if qfim.shape != (count, count):
                raise ValueError("qfim must have shape (P, P).")
            update_steps.append(step)
            solve_spaces.append("primal")
            retained_ranks.append(count)
            cache_bytes_peak = max(cache_bytes_peak, 2 * qfim.nbytes)
            if store_qfim_history:
                qfim_history.append(qfim)
                qfim_steps.append(step)
            started = perf_counter()
            update = qng_step(
                theta, evaluation, learning_rate=learning_rate,
                regularization=regularization,
            )
        result["solve_seconds_history"][step] = perf_counter() - started
        direction = update["direction"]
        theta = theta - learning_rate * direction
        if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(direction)):
            raise FloatingPointError("Regularised QNG update contains non-finite values.")
        if not compact:
            result["gradient_history"][step] = gradient
            result["direction_history"][step] = direction
        result["gradient_norm_history"][step] = np.linalg.norm(gradient)
        result["metric_source_steps"][step] = update_steps[-1]
        result["residual_norm_history"][step] = update["residual_norm"]
        result["relative_residual_history"][step] = update["relative_residual"]
        result["refinement_steps_history"][step] = update["refinement_steps"]
        result["step_seconds_history"][step] = perf_counter() - step_started
        # Do not keep density tangents or the dense regularized solve alive
        # while constructing the next evaluation. Fast caches remain in factor.
        del evaluation, update
        if diagonal:
            del qfim_diagonal
        elif not fast:
            del qfim
    optimization_seconds = perf_counter() - optimization_started
    result.update({
        "qfim_history": np.stack(qfim_history) if qfim_history else np.empty(
            (0, count, count), dtype=np.float64,
        ),
        "gram_history": np.stack(gram_history) if gram_history else np.empty(
            (0, 0, count), dtype=np.float64,
        ),
        "metric_update_steps": np.asarray(update_steps, dtype=np.int64),
        "qfim_history_steps": np.asarray(qfim_steps, dtype=np.int64),
        "metric_solve_spaces": np.asarray(solve_spaces, dtype="U6"),
        "metric_retained_ranks": np.asarray(retained_ranks, dtype=np.int64),
        "metric_update_count": np.asarray(len(update_steps), dtype=np.int64),
        "metric_cache_bytes_peak": np.asarray(cache_bytes_peak, dtype=np.int64),
        "memory_estimate_definition": np.asarray(
            "metric_cache_bytes_peak: retained metric factor + Cholesky + singular values "
            "(exact: QFIM + regularized QFIM; diagonal: F_ii + regularized F_ii); "
            "history_bytes: returned history arrays; "
            "excludes temporary workspaces, Python/JAX/device allocations and process RSS"
        ),
        "compile_seconds": np.asarray(warmup["compile_seconds"], dtype=np.float64),
        "warmup_seconds": np.asarray(warmup["warmup_seconds"], dtype=np.float64),
        "optimization_seconds": np.asarray(optimization_seconds, dtype=np.float64),
        "timing_definition": np.asarray(
            "compile/warmup excluded from optimization and per-step timings; "
            "metric includes density tangents and spectral algebra; "
            "refresh gradient is contraction of current metric tangents; "
            "other fast gradients use scalar-energy AD; "
            "factorization includes optional SVD; exact dense factorization is included in solve; "
            "elapsed includes state evaluation at each iterate"
            + ("; diagonal JVP contractions include the shared gradient in metric time"
               if diagonal else "")
        ),
    })
    result["history_bytes"] = np.asarray(sum(
        value.nbytes for key, value in result.items()
        if key.endswith("_history") or key.endswith("_steps")
    ), dtype=np.int64)
    result["total_seconds"] = np.asarray(perf_counter() - total_started, dtype=np.float64)
    return result


def reconstruct_qfim_history(result):
    """Explicitly expand archived snapshots to one effective dense F per update.

    This opt-in helper allocates O(steps*P**2) memory. For large runs, use
    ``gram_history`` and ``metric_source_steps`` directly instead. Compact
    histories cannot be expanded; evaluate metrics at their theta snapshots
    when a later analysis needs them.
    """
    if str(np.asarray(result.get("history_mode", "full")).item()) == "compact":
        raise ValueError(
            "Compact QNG history does not store metric snapshots. Recompute "
            "metrics at theta_history_steps from theta_history, or run with "
            "history_mode='full' to retain metric history."
        )
    sources = np.asarray(result["metric_source_steps"], dtype=np.int64)
    count = np.asarray(result["theta_history"]).shape[1]
    if sources.size == 0:
        return np.empty((0, count, count), dtype=np.float64)
    gram_history = np.asarray(result["gram_history"])
    if gram_history.shape[0]:
        snapshots = {int(step): gram for step, gram in zip(
            result["metric_update_steps"], gram_history,
        )}
        return np.stack([snapshots[int(step)].T @ snapshots[int(step)] for step in sources])
    dense = {int(step): qfim for step, qfim in zip(
        result["qfim_history_steps"], result["qfim_history"],
    )}
    if not dense:
        raise ValueError("No metric snapshots were stored for this run.")
    return np.stack([dense[int(step)] for step in sources])
