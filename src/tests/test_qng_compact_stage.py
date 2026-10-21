"""Compact defaults preserve learning curves without duplicating sweep histories."""

import argparse

import numpy as np
import pytest

from common import config_overparam as cfg
from common.numerics import qng
from common.runtime import qng_cli, qng_stage


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


@pytest.fixture
def small_stage(monkeypatch, tmp_path):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(qng_stage, "make_circuit_density", lambda *args, **kwargs: None)

    def factory(*args, **kwargs):
        return lambda theta: {
            "energy": np.dot(theta, theta), "gradient": 2 * theta,
            "qfim": 2 * np.eye(theta.size), "rho_eigenvalues": np.ones(16) / 16,
        }

    monkeypatch.setattr(qng, "make_qng_evaluator", factory)
    return dict(
        layers=[1, 2], num_runs=3, steps=5, solver="exact", device="cpu",
        history_sample_every=2, parameter_bank_dir=tmp_path / "bank",
        learning_rate=0.02, regularization=0.03,
    )


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
def test_default_compact_sweep_matches_full_curves(tmp_path, small_stage, circuit):
    assert cfg.QNG_HISTORY_MODE == "compact"
    compact = _read(qng_stage.run_qng_stage(circuit, **small_stage, output=tmp_path / "compact.npz"))
    full = _read(qng_stage.run_qng_stage(
        circuit, **small_stage, history_mode="full", output=tmp_path / "full.npz",
    ))
    assert compact["schema_version"] == 3
    assert "energy_history" not in compact
    np.testing.assert_array_equal(compact["energy_curve_count"], [3, 3])
    for key in ("initial_energies", "final_energies", "energy_mean_history", "energy_std_history"):
        np.testing.assert_allclose(compact[key], full[key], atol=1e-12)
    for ci, fi in zip(compact["trial_archive_paths"].flat, full["trial_archive_paths"].flat):
        reduced, complete = _read(tmp_path / str(ci)), _read(tmp_path / str(fi))
        assert reduced["history_mode"] == "compact"
        np.testing.assert_array_equal(reduced["theta_history_steps"], [0, 2, 4, 5])
        np.testing.assert_allclose(reduced["theta_history"], complete["theta_history"][[0, 2, 4, 5]])
        np.testing.assert_array_equal(reduced["energy_history"], complete["energy_history"])
        assert "energy_error_history" not in reduced
        assert all(reduced[key].size == 0 for key in (
            "qfim_history", "gram_history", "gradient_history", "direction_history",
        ))


def test_interrupted_compact_summary_only_counts_saved_trials(monkeypatch, tmp_path, small_stage):
    run = qng.run_qng
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("test interruption")
        return run(*args, **kwargs)

    monkeypatch.setattr(qng, "run_qng", fail_second)
    output = tmp_path / "interrupted.npz"
    with pytest.raises(RuntimeError, match="test interruption"):
        qng_stage.run_qng_stage("unitary", **small_stage, output=output)
    data = _read(output)
    assert data["status"] == "failed"
    np.testing.assert_array_equal(data["energy_curve_count"], [1, 0])
    saved = _read(tmp_path / str(data["trial_archive_paths"][0, 0]))
    np.testing.assert_array_equal(data["energy_mean_history"][0], saved["energy_history"])
    np.testing.assert_array_equal(data["energy_std_history"][0], 0)
    assert np.all(np.isnan(data["energy_mean_history"][1]))


@pytest.mark.parametrize("options", [
    ["--history-mode", "invalid"], ["--history-sample-every", "0"],
    ["--history-sample-every", "1.5"], ["--store-qfim-history"],
])
def test_invalid_storage_cli_options_fail_early(options):
    parser = argparse.ArgumentParser()
    qng_cli.add_qng_arguments(parser)
    with pytest.raises(SystemExit):
        qng_cli.finalize_qng_arguments(parser, parser.parse_args(options))


@pytest.mark.parametrize("overrides", [
    {"history_mode": "invalid"}, {"history_sample_every": 0},
    {"history_sample_every": True}, {"history_sample_every": 1.5},
    {"store_qfim_history": True},
])
def test_invalid_storage_api_options_fail_before_writes(tmp_path, overrides):
    with pytest.raises(ValueError):
        qng_stage.run_qng_stage(
            "unitary", layers=1, trial_id=1, output=tmp_path / "result.npz",
            parameter_bank_dir=tmp_path / "bank", **overrides,
        )
    assert list(tmp_path.iterdir()) == []
