"""NumPy-only Hamiltonian construction and energy width for saved-data plots."""

from __future__ import annotations

import math

import numpy as np


def _positive_width(value):
    width = float(value)
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("Hamiltonian energy width must be finite and positive.")
    return width


def energy_width_from_hamiltonian(hamiltonian_matrix):
    """Return lambda_max(H) - lambda_min(H), accepting H_S or H_S tensor I."""
    matrix = np.asarray(hamiltonian_matrix)
    if (
        matrix.ndim != 2 or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or not np.issubdtype(matrix.dtype, np.number)
        or not np.all(np.isfinite(matrix))
        or not np.allclose(matrix, matrix.conj().T, rtol=1e-12, atol=1e-14)
    ):
        raise ValueError("Hamiltonian must be a finite Hermitian square matrix.")
    eigenvalues = np.linalg.eigvalsh(matrix)
    return _positive_width(eigenvalues[-1] - eigenvalues[0])


def hamiltonian_matrix_numpy(h_param):
    """Dense matrix of the project's four-qubit H_S(h), without importing JAX.

    This matches the Reset DPQC Hamiltonian for arbitrary finite h, without
    assuming h lies in [0, 1].
    """
    h_param = float(h_param)
    if not math.isfinite(h_param):
        raise ValueError("h_param must be finite.")
    identity = np.eye(2)
    x = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])

    def pauli_product(operators):
        matrix = np.ones((1, 1))
        for wire in range(4):
            matrix = np.kron(matrix, operators.get(wire, identity))
        return matrix

    matrix = np.zeros((16, 16))
    for u, v in ((0, 1), (0, 2), (1, 3), (2, 3)):
        matrix -= (1.0 - h_param) * pauli_product({u: z, v: z})
    matrix -= (1.0 - h_param) * pauli_product(dict.fromkeys(range(4), x))
    for wire in range(4):
        matrix -= h_param * pauli_product({wire: z})
    return matrix


def hamiltonian_energy_width(h_param):
    """Width of the project's four-qubit H_S(h), without importing JAX."""
    return energy_width_from_hamiltonian(hamiltonian_matrix_numpy(h_param))
