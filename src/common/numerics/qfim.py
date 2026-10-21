#!/usr/bin/env python
# coding: utf-8
"""QFIM algebra helpers shared by DPQC and Unitary-PQC scripts."""

from __future__ import annotations

from typing import Optional, Tuple

from common.runtime.dpqc_precision import COMPLEX_DTYPE, REAL_DTYPE, ensure_jax_x64

ensure_jax_x64()

from common import config_overparam as cfg
import jax
import jax.numpy as jnp


def _precision_array(value) -> jnp.ndarray:
    """Promote floating/complex inputs to the project precision contract."""
    ensure_jax_x64()
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        return array.astype(COMPLEX_DTYPE)
    if jnp.issubdtype(array.dtype, jnp.floating):
        return array.astype(REAL_DTYPE)
    return array


def hermitian(a: jnp.ndarray) -> jnp.ndarray:
    """Return the Hermitian part of a square matrix."""
    a = _precision_array(a)
    return 0.5 * (a + jnp.conjugate(a.T))


def _threshold_value(
    evals: jnp.ndarray,
    threshold: Optional[float] = None,
) -> jnp.ndarray:
    if threshold is None:
        threshold = cfg.QFIM_EFFECTIVE_RANK_THRESHOLD
    return jnp.asarray(threshold, dtype=evals.dtype)


@jax.jit
def _mask_psd_eigvals_default_threshold(evals: jnp.ndarray):
    threshold = jnp.asarray(cfg.QFIM_EFFECTIVE_RANK_THRESHOLD, dtype=evals.dtype)
    masked = jnp.where(evals > threshold, evals, jnp.zeros_like(evals))
    return masked, threshold


def mask_psd_eigvals_for_rank(
    evals: jnp.ndarray,
    *,
    threshold: Optional[float] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Zero eigenvalues that are not counted in the effective rank."""
    evals = _precision_array(evals)
    if threshold is None:
        return _mask_psd_eigvals_default_threshold(evals)

    threshold_jnp = rank_threshold_from_eigvals(evals, threshold=threshold)
    masked = jnp.where(evals > threshold_jnp, evals, jnp.zeros_like(evals))
    return masked, threshold_jnp


def rank_threshold_from_eigvals(
    evals: jnp.ndarray,
    *,
    threshold: Optional[float] = None,
) -> jnp.ndarray:
    """Return the effective-rank threshold for a PSD eigenvalue array."""
    evals = _precision_array(evals)
    return _threshold_value(evals, threshold)


def effective_rank_from_eigvals(
    evals: jnp.ndarray,
    *,
    threshold: Optional[float] = None,
) -> jnp.ndarray:
    """Count PSD eigenvalues strictly larger than the effective-rank threshold."""
    evals = _precision_array(evals)
    threshold_jnp = rank_threshold_from_eigvals(evals, threshold=threshold)
    return jnp.sum(evals > threshold_jnp)


def participation_effective_rank_from_eigvals(
    evals: jnp.ndarray,
    *,
    threshold: Optional[float] = None,
    eps: float = 1e-30,
    axis=None,
) -> jnp.ndarray:
    """Return participation rank for PSD eigenvalues above the rank threshold.

    Eigenvalues are first clipped at zero, then only values strictly larger
    than ``threshold`` contribute to ``(sum lambda)^2 / sum(lambda^2)``.  The
    project QFIM rank threshold is used when ``threshold`` is omitted.
    """
    evals = _precision_array(evals)
    evals = jnp.clip(jnp.real(evals), a_min=0.0)
    threshold_jnp = rank_threshold_from_eigvals(evals, threshold=threshold)
    evals = jnp.where(evals > threshold_jnp, evals, jnp.zeros_like(evals))
    eigsum = jnp.sum(evals, axis=axis)
    eigsq_sum = jnp.sum(evals**2, axis=axis)
    eps_jnp = jnp.asarray(eps, dtype=evals.dtype)
    safe_eigsq_sum = jnp.maximum(eigsq_sum, eps_jnp)
    return jnp.where(
        eigsq_sum > eps_jnp,
        (eigsum**2) / safe_eigsq_sum,
        0.0,
    )


def psd_eigvals(matrix: jnp.ndarray) -> jnp.ndarray:
    """Return clipped ascending eigenvalues of a Hermitian PSD matrix."""
    return jnp.clip(jnp.linalg.eigvalsh(hermitian(matrix)), a_min=0.0)


def psd_eigvals_desc(matrix: jnp.ndarray) -> jnp.ndarray:
    """Return clipped descending eigenvalues of a Hermitian PSD matrix."""
    return psd_eigvals(matrix)[::-1]


def matrix_rank_psd(
    matrix: jnp.ndarray,
    *,
    threshold: Optional[float] = None,
) -> jnp.ndarray:
    """Effective rank of a Hermitian PSD matrix."""
    return effective_rank_from_eigvals(psd_eigvals(matrix), threshold=threshold)


def pure_state_qfim_from_state_jacobian(
    psi: jnp.ndarray,
    jacobian: jnp.ndarray,
) -> jnp.ndarray:
    """Pure-state QFIM from |psi(theta)> and d|psi>/dtheta."""
    psi = _precision_array(psi)
    jacobian = _precision_array(jacobian)
    jtj = jnp.matmul(jnp.conjugate(jacobian).T, jacobian)
    b = jnp.matmul(jnp.conjugate(psi), jacobian)
    qfim_matrix = 4.0 * jnp.real(jtj - jnp.outer(jnp.conjugate(b), b))
    return 0.5 * (qfim_matrix + qfim_matrix.T)


def make_pure_state_qfim_fn(psi_fn):
    """Create a pure-state QFIM function from a state-vector function."""
    ensure_jax_x64()
    jac_psi = jax.jacfwd(psi_fn)

    @jax.jit
    def qfim_pure_impl(theta: jnp.ndarray) -> jnp.ndarray:
        psi = psi_fn(theta)
        jacobian = jac_psi(theta)
        return pure_state_qfim_from_state_jacobian(psi, jacobian)

    def qfim_pure(theta: jnp.ndarray) -> jnp.ndarray:
        ensure_jax_x64()
        theta = jnp.asarray(theta, dtype=REAL_DTYPE)
        return qfim_pure_impl(theta)

    return qfim_pure


def mixed_state_qfim_from_rho_jvp(
    rho: jnp.ndarray,
    rho_jvp,
    theta: jnp.ndarray,
    *,
    eig_sum_eps: float,
    jvp_chunk: int,
) -> jnp.ndarray:
    """
    Mixed-state SLD QFIM from rho(theta) and a JAX linearized JVP callable.

    rho_jvp is the second return value of jax.linearize(rho_fn, theta).
    """
    ensure_jax_x64()
    theta = jnp.asarray(theta)
    if theta.dtype != jnp.dtype(REAL_DTYPE):
        raise TypeError(
            "theta must use float64 before jax.linearize constructs rho_jvp."
        )
    rho = hermitian(rho)
    evals, evecs = jnp.linalg.eigh(rho)
    evals = jnp.clip(evals, a_min=0.0)

    eval_sum = evals[:, None] + evals[None, :]
    sqrt_weight = jnp.sqrt(
        jnp.where(
            eval_sum > eig_sum_eps,
            2.0 / eval_sum,
            0.0,
        )
    )

    evecs_dag = jnp.conjugate(evecs).T
    num_params = int(theta.shape[0])
    dim_vec = int(rho.shape[0] * rho.shape[1])
    eye = jnp.eye(num_params, dtype=theta.dtype)

    def to_eig_basis(drho: jnp.ndarray) -> jnp.ndarray:
        return evecs_dag @ drho @ evecs

    blocks = []
    for start in range(0, num_params, int(jvp_chunk)):
        basis_block = eye[start : min(start + int(jvp_chunk), num_params), :]
        drho_block = jax.vmap(rho_jvp)(basis_block)
        drho_block = 0.5 * (
            drho_block + jnp.conjugate(jnp.swapaxes(drho_block, 1, 2))
        )

        coeff_block = jax.vmap(to_eig_basis)(drho_block)
        flat_block = jnp.reshape(
            coeff_block * sqrt_weight[None, :, :],
            (basis_block.shape[0], dim_vec),
        )
        blocks.append(flat_block)

    coeffs_flat = jnp.concatenate(blocks, axis=0)
    qfim_matrix = jnp.real(coeffs_flat @ jnp.conjugate(coeffs_flat).T)
    return 0.5 * (qfim_matrix + qfim_matrix.T)


def make_mixed_state_qfim_fn(
    rho_fn,
    *,
    eig_sum_eps: float,
    jvp_chunk: int,
):
    """Create a mixed-state SLD-QFIM function from rho(theta)."""
    ensure_jax_x64()

    def qfim_mixed(theta: jnp.ndarray) -> jnp.ndarray:
        ensure_jax_x64()
        theta = jnp.asarray(theta, dtype=REAL_DTYPE)
        rho, rho_jvp = jax.linearize(rho_fn, theta)
        return mixed_state_qfim_from_rho_jvp(
            rho,
            rho_jvp,
            theta,
            eig_sum_eps=eig_sum_eps,
            jvp_chunk=jvp_chunk,
        )

    return qfim_mixed
