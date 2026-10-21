"""Fast-QNG settings, saved-factor reconstruction, and independent sweep caches."""

import argparse
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from common import config_overparam as cfg
from common.numerics import qng
from common.runtime import qng_cli, qng_stage


def _read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


@pytest.fixture
def small_evaluators(monkeypatch):
    """Exercise real differentiation and solves while keeping stage tests small."""
    factory = qng.make_qng_evaluator
    records = []

    def density(theta):
        probability = jax.nn.sigmoid(theta[0] + 0.5 * theta[-1])
        return jnp.diag(jnp.array([probability, 1 - probability])).astype(jnp.complex128)

    def make(*args, **kwargs):
        evaluate = factory(density, np.diag([1.0, -1.0]), **kwargs)
        gram = evaluate.gram
        record = {"calls": [], "evaluate": evaluate}
        records.append(record)

        def tracked(theta):
            record["calls"].append(np.array(theta, copy=True))
            return gram(theta)

        evaluate.gram = tracked
        return evaluate

    monkeypatch.setattr(qng, "make_qng_evaluator", make)
    return records


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
def test_fast_sweep_saves_reconstructable_snapshots_and_resets_each_cache(
    monkeypatch, tmp_path, small_evaluators, circuit,
):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    path = qng_stage.run_qng_stage(
        circuit, layers=[1, 2], trial_ids=[1, 2], steps=3,
        solver="cached_woodbury", metric_refresh=20, metric_rank=None, history_mode="full",
        learning_rate=0.02, regularization=0.03, h_param=0.25, device="cpu",
        parameter_bank_dir=tmp_path / "bank", parameter_seed=31,
    )
    assert path.parent.name == "cached_woodbury_refresh_20_rank_full"
    assert path.parent.parent.name == "qng"
    summary = _read_archive(path)
    assert summary["solver"].item() == "cached_woodbury"
    assert summary["metric_refresh"].item() == 20
    assert summary["metric_rank"].item() == -1
    assert summary["regularization"].item() == 0.03
    assert summary["status"].item() == "complete"
    assert len(small_evaluators) == 2
    assert [len(record["calls"]) for record in small_evaluators] == [2, 2]
    for depth_index, depth in enumerate([1, 2]):
        for trial_index, trial in enumerate([1, 2]):
            trial_path = path.parent / str(summary["trial_archive_paths"][depth_index, trial_index])
            saved = _read_archive(trial_path)
            assert saved["qfim_history"].shape == (0, 60 * depth, 60 * depth)
            np.testing.assert_array_equal(saved["qfim_history_steps"], [])
            np.testing.assert_array_equal(saved["metric_update_steps"], [0])
            np.testing.assert_array_equal(saved["metric_source_steps"], [0, 0, 0])
            assert saved["metric_update_count"].item() == 1
            assert saved["gram_history"].shape == (1, 4, 60 * depth)
            np.testing.assert_array_equal(
                small_evaluators[depth_index]["calls"][trial_index], saved["theta_history"][0],
            )
            gram = saved["gram_history"][0]
            np.testing.assert_allclose(
                qng.reconstruct_qfim_history(saved),
                np.repeat((gram.T @ gram)[None], 3, axis=0), atol=1e-14,
            )
            matrix = gram.T @ gram + 0.03 * np.eye(60 * depth)
            directions = np.linalg.solve(matrix, saved["gradient_history"].T).T
            np.testing.assert_allclose(saved["direction_history"], directions, atol=1e-12)
            np.testing.assert_allclose(
                saved["theta_history"][1:],
                saved["theta_history"][:-1] - 0.02 * directions, atol=1e-12,
            )
            isolated = qng.run_qng(
                saved["theta_history"][0], small_evaluators[depth_index]["evaluate"],
                steps=3, learning_rate=0.02, regularization=0.03,
                solver="cached_woodbury", metric_refresh=20,
            )
            for name in ("theta_history", "energy_history", "gradient_history", "direction_history"):
                np.testing.assert_allclose(saved[name], isolated[name], atol=1e-12)


def test_opt_in_dense_history_preserves_each_updates_cached_metric(
    monkeypatch, tmp_path, small_evaluators,
):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    path = qng_stage.run_qng_stage(
        "unitary", layers=1, trial_id=1, steps=5, device="cpu",
        solver="cached_lowrank", metric_refresh=2, metric_rank=1,
        store_qfim_history=True, history_mode="full", parameter_bank_dir=tmp_path / "bank",
    )
    saved = _read_archive(path)
    assert path.parent.name == "cached_lowrank_refresh_2_rank_1"
    assert saved["gram_history"].shape == (3, 1, 60)
    assert saved["qfim_history"].shape == (5, 60, 60)
    np.testing.assert_array_equal(saved["qfim_history_steps"], [0, 0, 2, 2, 4])
    np.testing.assert_array_equal(saved["metric_source_steps"], [0, 0, 2, 2, 4])
    for step, metric in enumerate(saved["qfim_history"]):
        gram = saved["gram_history"][step // 2]
        np.testing.assert_allclose(metric, gram.T @ gram, atol=1e-14)
    np.testing.assert_array_equal(qng.reconstruct_qfim_history(saved), saved["qfim_history"])


@pytest.mark.parametrize("overrides", [
    {"solver": "cached_woodbury", "metric_rank": None},
    {"metric_refresh": 4}, {"metric_rank": 1}, {"regularization": 0.5},
])
def test_explicit_output_rejects_incompatible_existing_archive_before_writes(
    monkeypatch, tmp_path, small_evaluators, overrides,
):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    settings = dict(
        layers=1, trial_id=1, steps=1, device="cpu", solver="cached_lowrank",
        metric_refresh=3, metric_rank=2, regularization=0.03,
        output=tmp_path / "custom.npz", parameter_bank_dir=tmp_path / "bank",
    )
    path = qng_stage.run_qng_stage("unitary", **settings)
    before = path.read_bytes()
    settings.update(overrides)
    settings["parameter_bank_dir"] = tmp_path / "unused_bank"
    with pytest.raises(ValueError):
        qng_stage.run_qng_stage("unitary", **settings)
    assert path.read_bytes() == before
    assert not (tmp_path / "unused_bank").exists()


@pytest.mark.parametrize("settings", [
    {"solver": "wrong"}, {"metric_refresh": 0}, {"metric_refresh": 1.5},
    {"metric_refresh": True}, {"metric_rank": 0}, {"metric_rank": 1.5},
    {"solver": "exact", "metric_rank": 2},
    {"solver": "woodbury", "metric_rank": 2},
    {"solver": "cached_woodbury", "metric_rank": 2},
    {"regularization": 0.0}, {"regularization": np.nan},
])
def test_invalid_fast_stage_settings_fail_before_writes(monkeypatch, tmp_path, settings):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError):
        qng_stage.run_qng_stage(
            "reset", layers=1, trial_id=1, steps=1, device="cpu",
            parameter_bank_dir=tmp_path / "bank", **settings,
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
@pytest.mark.parametrize("arguments", [
    [],
    ["--solver", "cached_lowrank", "--metric-refresh", "10", "--metric-rank", "32",
     "--store-qfim-history", "--history-mode", "full"],
    ["--solver", "woodbury", "--metric-rank", "none", "--no-store-qfim-history"],
])
def test_compute_forwards_fast_options_and_defaults(monkeypatch, circuit, arguments):
    if circuit == "unitary":
        from unitary_pqc import unitary_pqc_overparam_compute as compute
    else:
        from dpqc import DPQC_overparam_reset_compute as compute
    args = compute._parse_cli_args(["--layers", "1", "--trial-id", "1", *arguments])
    captured = []

    def capture(command, **kwargs):
        captured.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(compute.subprocess, "run", capture)
    assert compute._launch_stage_subprocess("qng", args) == 0
    parser = argparse.ArgumentParser()
    qng_cli.add_qng_arguments(parser)
    forwarded, _ = parser.parse_known_args(captured[0][2:])
    forwarded = qng_cli.finalize_qng_arguments(parser, forwarded)
    assert qng_cli.qng_stage_kwargs(forwarded) == qng_cli.qng_stage_kwargs(args)
    if not arguments:
        assert args.solver == "cached_woodbury"
        assert args.metric_refresh == 20
        assert args.metric_rank is None
        assert args.store_qfim_history is None


@pytest.mark.parametrize("explicit_none", [False, True])
def test_stage_uses_fast_config_and_allows_explicit_full_rank_override(
    monkeypatch, tmp_path, small_evaluators, explicit_none,
):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cfg, "QNG_SOLVER", "cached_lowrank")
    monkeypatch.setattr(cfg, "QNG_METRIC_REFRESH", 3)
    monkeypatch.setattr(cfg, "QNG_METRIC_RANK", 1)
    settings = {"metric_rank": None} if explicit_none else {}
    path = qng_stage.run_qng_stage(
        "unitary", layers=1, trial_id=1, steps=2, device="cpu",
        parameter_bank_dir=tmp_path / "bank", **settings,
    )
    saved = _read_archive(path)
    assert saved["solver"].item() == "cached_lowrank"
    assert saved["metric_refresh"].item() == 3
    assert saved["metric_rank"].item() == (-1 if explicit_none else 1)


@pytest.mark.parametrize("arguments", [
    ["--solver", "wrong"], ["--metric-refresh", "0"], ["--metric-refresh", "1.5"],
    ["--metric-rank", "0"], ["--metric-rank", "-1"], ["--metric-rank", "1.5"],
    ["--solver", "woodbury", "--metric-rank", "2"],
])
def test_cli_rejects_invalid_fast_settings(arguments):
    parser = argparse.ArgumentParser()
    qng_cli.add_qng_arguments(parser)
    with pytest.raises(SystemExit):
        args = parser.parse_args(arguments)
        qng_cli.finalize_qng_arguments(parser, args)
