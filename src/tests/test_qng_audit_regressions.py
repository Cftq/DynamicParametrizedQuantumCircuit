"""Regression checks for QNG archive isolation and public API configuration."""

from pathlib import Path

import numpy as np
import pytest

from common import config_overparam as cfg
from common.numerics import qng
from common.runtime import qng_stage


def _read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def _quadratic_factory(*args, **kwargs):
    # A known trajectory makes orchestration tests independent of circuit AD.
    return lambda theta: {
        "energy": np.dot(theta, theta), "gradient": 2 * theta,
        "qfim": 2 * np.eye(theta.size), "rho_eigenvalues": np.ones(16) / 16,
    }


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
def test_standalone_trial_preserves_default_sweep(monkeypatch, tmp_path, circuit):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(qng, "make_qng_evaluator", _quadratic_factory)
    common = dict(
        layers=1, steps=1, regularization=0.03, device="cpu", h_param=0.25, solver="exact",
        parameter_seed=31, parameter_bank_dir=tmp_path / "bank", history_mode="full",
    )
    summary_path = qng_stage.run_qng_stage(circuit, num_runs=2, learning_rate=0.01, **common)
    summary = _read_archive(summary_path)
    trial_paths = [
        summary_path.parent / str(name) for name in summary["trial_archive_paths"].ravel()
    ]
    before = {path: path.read_bytes() for path in [summary_path, *trial_paths]}

    standalone = qng_stage.run_qng_stage(circuit, trial_id=1, learning_rate=0.1, **common)
    assert standalone.name == "qng_L1_trial_1.npz"
    assert standalone.parent == summary_path.parent
    assert standalone not in trial_paths
    assert all(path.parent.name == "qng_sweep_results_trials" for path in trial_paths)
    assert {path: path.read_bytes() for path in before} == before
    assert summary["status"].item() == "complete"
    for index, path in enumerate(trial_paths):
        archive = _read_archive(path)
        np.testing.assert_array_equal(summary["energy_history"][0, index], archive["energy_history"])
        assert archive["learning_rate"].item() == 0.01
    assert not np.isclose(
        _read_archive(standalone)["energy_history"][-1], summary["final_energies"][0, 0],
    )


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
@pytest.mark.parametrize("explicit", [False, True])
def test_public_api_uses_config_with_explicit_overrides(monkeypatch, tmp_path, circuit, explicit):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    settings = {
        "steps": 2, "learning_rate": 0.125, "regularization": 0.5,
        "tau_rho": 1e-9, "negative_eigenvalue_tolerance": 1e-8, "jvp_chunk": 3,
    }
    for name, value in settings.items():
        monkeypatch.setattr(cfg, "QNG_" + name.upper(), value)
    overrides = {
        "steps": 3, "learning_rate": 0.2, "regularization": 1.0,
        "tau_rho": 0.0, "negative_eigenvalue_tolerance": 0.0, "jvp_chunk": 5,
    } if explicit else {}
    expected = {**settings, **overrides}
    factory_calls = []

    def capture_factory(*args, **kwargs):
        factory_calls.append(kwargs)
        return _quadratic_factory()

    monkeypatch.setattr(qng, "make_qng_evaluator", capture_factory)
    if circuit == "unitary":
        from unitary_pqc.unitary_pqc_overparam_qng import run_unitary_pqc_qng_stage as run
    else:
        from dpqc.DPQC_overparam_reset_qng import run_reset_qng_stage as run
    path = run(
        layers=1, trial_id=1, device="cpu", h_param=0.25,
        parameter_seed=31, parameter_bank_dir=tmp_path / "bank", solver="exact", history_mode="full", **overrides,
    )
    assert isinstance(path, Path)
    archive = _read_archive(path)
    for name, value in expected.items():
        assert archive[name].item() == value
    assert factory_calls == [{
        name: expected[name] for name in ("tau_rho", "negative_eigenvalue_tolerance", "jvp_chunk")
    }]
    # With F = 2I and gradient = 2 theta, every step has this exact scale.
    scale = 1 - 2 * expected["learning_rate"] / (2 + expected["regularization"])
    theta0 = archive["theta_history"][0]
    expected_theta = np.stack([theta0 * scale**step for step in range(expected["steps"] + 1)])
    np.testing.assert_allclose(archive["theta_history"], expected_theta, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(archive["energy_history"], (expected_theta**2).sum(axis=1))
