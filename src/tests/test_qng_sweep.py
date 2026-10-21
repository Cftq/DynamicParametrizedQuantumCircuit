"""QNG depth/trial sweeps preserve independent metrics and parameter provenance."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from common import config_overparam as cfg
from common.numerics import qng
from common.runtime import qng_cli, qng_stage
from common.runtime.shared_parameters import ParameterBank


def _read_archive(path):
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


@pytest.mark.parametrize("circuit,family", [("unitary", "unitary_pqc"), ("reset", "dpqc_reset")])
def test_sweep_runs_every_depth_trial_with_independent_qfim(
    monkeypatch, tmp_path, circuit, family,
):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    real_factory = qng.make_qng_evaluator
    evaluators = []

    def tracked_factory(*args, **kwargs):
        evaluate = real_factory(*args, **kwargs)
        record = {"evaluate": evaluate, "calls": []}
        evaluators.append(record)

        def tracked(theta):
            result = evaluate(theta)
            record["calls"].append((np.array(theta), result["qfim"].copy()))
            return result

        return tracked

    monkeypatch.setattr(qng, "make_qng_evaluator", tracked_factory)
    depths, trials = [2, 1], [4, 2]
    eta, regularization = 0.02, 0.03
    bank_path = tmp_path / "bank"
    path = qng_stage.run_qng_stage(
        circuit, layers=depths, trial_ids=trials, steps=1, solver="exact", history_mode="full",
        learning_rate=eta, regularization=regularization, h_param=0.25,
        parameter_seed=31, parameter_bank_dir=bank_path, device="cpu",
    )
    model_directory = tmp_path / "figs" / family / "u3_cartan" / "h_0.25"
    assert path == model_directory / "numerical_results" / "qng" / "qng_sweep_results.npz"
    summary = _read_archive(path)
    np.testing.assert_array_equal(summary["layers"], depths)
    np.testing.assert_array_equal(summary["trial_ids"], trials)
    assert summary["status"].item() == "complete"
    np.testing.assert_array_equal(summary["completed"], np.ones((2, 2), dtype=bool))
    assert summary["energy_history"].shape == (2, 2, 2)
    assert summary["initial_energies"].shape == (2, 2)
    assert summary["final_energies"].shape == (2, 2)
    assert summary["trial_archive_paths"].shape == (2, 2)
    assert summary["trial_archive_paths"].dtype.kind == "U"
    np.testing.assert_allclose(
        summary["energy_mean_history"], summary["energy_history"].mean(axis=1),
    )
    np.testing.assert_allclose(
        summary["energy_std_history"], summary["energy_history"].std(axis=1),
    )
    assert "qfim_history" not in summary  # Full metrics remain in each trial's archive.
    assert len(evaluators) == 2  # Compile once per depth, then reuse across trials.
    assert [len(record["calls"]) for record in evaluators] == [4, 4]

    bank = ParameterBank(bank_path, seed=31)
    saved_trials = {}
    for layer_index, depth in enumerate(depths):
        for trial_index, trial in enumerate(trials):
            relative = Path(str(summary["trial_archive_paths"][layer_index, trial_index]))
            assert not relative.is_absolute()
            assert relative.name == f"qng_L{depth}_trial_{trial}.npz"
            archive = _read_archive(path.parent / relative)
            saved_trials[depth, trial] = archive
            count = 60 * depth
            assert archive["layers"].item() == depth
            assert archive["trial_id"].item() == trial
            np.testing.assert_array_equal(archive["trial_ids"], [trial])
            assert archive["theta_history"].shape == (2, count)
            assert archive["qfim_history"].shape == (1, count, count)
            assert archive["gradient_history"].shape == (1, count)
            assert archive["direction_history"].shape == (1, count)
            assert archive["parameter_names"].shape == (count,)
            initial = bank.get(depth, trial_ids=[trial])[0]
            np.testing.assert_array_equal(archive["theta_history"][0], initial)
            calls = evaluators[layer_index]["calls"]
            np.testing.assert_array_equal(calls[trial_index * 2][0], initial)
            np.testing.assert_array_equal(
                archive["qfim_history"][0], calls[trial_index * 2][1],
            )
            np.testing.assert_array_equal(
                calls[trial_index * 2 + 1][0], archive["theta_history"][1],
            )
            # Reconstruct the update from the full, unregularized saved metric.
            direction = np.linalg.solve(
                archive["qfim_history"][0] + regularization * np.eye(count),
                archive["gradient_history"][0],
            )
            np.testing.assert_allclose(archive["direction_history"][0], direction, atol=1e-13)
            np.testing.assert_allclose(
                archive["theta_history"][1], initial - eta * direction, atol=1e-13,
            )
            np.testing.assert_array_equal(
                summary["energy_history"][layer_index, trial_index], archive["energy_history"],
            )
            assert summary["initial_energies"][layer_index, trial_index] == archive["energy_history"][0]
            assert summary["final_energies"][layer_index, trial_index] == archive["energy_history"][-1]

    for trial in trials:
        np.testing.assert_array_equal(
            saved_trials[2, trial]["theta_history"][0, :60],
            saved_trials[1, trial]["theta_history"][0],
        )
    assert not np.allclose(
        saved_trials[2, 4]["qfim_history"], saved_trials[2, 2]["qfim_history"],
    )
    # A later trial follows exactly the isolated optimizer trajectory; it does
    # not inherit the previous trial's theta, metric, or direction.
    isolated = qng.run_qng(
        bank.get(2, trial_ids=[2])[0], evaluators[0]["evaluate"],
        steps=1, learning_rate=eta, regularization=regularization,
    )
    for name in (
        "theta_history", "energy_history", "gradient_history",
        "direction_history", "qfim_history", "rho_eigenvalue_history",
    ):
        np.testing.assert_allclose(saved_trials[2, 2][name], isolated[name], atol=1e-13)

    if circuit == "reset":
        from dpqc import dpqc_reset_model

        marker = model_directory / "reset_model_metadata.json"
        assert marker.is_file()
        before = marker.read_bytes()
        dpqc_reset_model._validate_model_metadata(model_directory, 0.25)
        assert dpqc_reset_model._ensure_model_metadata(model_directory, 0.25) == marker
        assert marker.read_bytes() == before


def test_failure_keeps_completed_trials_and_marks_summary(monkeypatch, tmp_path):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)

    def simple_factory(*args, **kwargs):
        def evaluate(theta):
            return {
                "energy": np.dot(theta, theta), "gradient": 2 * theta,
                "qfim": 2 * np.eye(theta.size), "rho_eigenvalues": np.ones(16) / 16,
            }

        return evaluate

    real_run = qng.run_qng
    calls = []
    metric_references = []

    def fail_second(theta, evaluate, **kwargs):
        # Completed quadratic-size histories must be released before the next
        # trial, rather than retained by a sweep-wide collection of results.
        assert all(reference() is None for reference in metric_references)
        calls.append(theta.copy())
        if len(calls) == 2:
            raise RuntimeError("injected second-trial failure")
        history = real_run(theta, evaluate, **kwargs)
        metric_references.append(weakref.ref(history["qfim_history"]))
        return history

    monkeypatch.setattr(qng, "make_qng_evaluator", simple_factory)
    monkeypatch.setattr(qng, "run_qng", fail_second)
    output = tmp_path / "custom" / "experiment.npz"
    with pytest.raises(RuntimeError, match="injected second-trial failure"):
        qng_stage.run_qng_stage(
            "unitary", layers=[1], num_runs=2, steps=1, device="cpu", solver="exact", history_mode="full",
            parameter_bank_dir=tmp_path / "bank", output=output,
        )
    summary = _read_archive(output)
    assert summary["status"].item() == "failed"
    assert summary["failed_layer"].item() == 1
    assert summary["failed_trial_id"].item() == 2
    assert "injected second-trial failure" in summary["error"].item()
    np.testing.assert_array_equal(summary["completed"], [[True, False]])
    assert np.all(np.isfinite(summary["energy_history"][0, 0]))
    assert np.all(np.isnan(summary["energy_history"][0, 1]))
    assert (output.parent / str(summary["trial_archive_paths"][0, 0])).is_file()
    assert not (output.parent / str(summary["trial_archive_paths"][0, 1])).exists()


def test_custom_summaries_do_not_overwrite_other_sweeps(monkeypatch, tmp_path):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)

    def simple_factory(*args, **kwargs):
        return lambda theta: {
            "energy": np.dot(theta, theta), "gradient": 2 * theta,
            "qfim": 2 * np.eye(theta.size), "rho_eigenvalues": np.ones(16) / 16,
        }

    monkeypatch.setattr(qng, "make_qng_evaluator", simple_factory)
    first = qng_stage.run_qng_stage(
        "unitary", layers=1, num_runs=2, steps=1, device="cpu", solver="exact",
        parameter_bank_dir=tmp_path / "bank", output=tmp_path / "unitary.npz",
    )
    first_summary = _read_archive(first)
    first_paths = [first.parent / str(name) for name in first_summary["trial_archive_paths"].ravel()]
    before = [archive.read_bytes() for archive in first_paths]
    second = qng_stage.run_qng_stage(
        "reset", layers=1, num_runs=2, steps=1, device="cpu", solver="exact",
        parameter_bank_dir=tmp_path / "bank", output=tmp_path / "reset.npz",
    )
    second_summary = _read_archive(second)
    second_paths = [second.parent / str(name) for name in second_summary["trial_archive_paths"].ravel()]
    assert set(first_paths).isdisjoint(second_paths)
    assert [archive.read_bytes() for archive in first_paths] == before
    assert all(_read_archive(archive)["circuit"].item() == "unitary" for archive in first_paths)
    assert all(_read_archive(archive)["circuit"].item() == "reset" for archive in second_paths)


@pytest.mark.parametrize("selection", [
    {"layers": []}, {"layers": [1, 1]}, {"layers": [True]},
    {"layers": [1.5]}, {"layers": [[1]]}, {"layers": [2**32]},
    {"layers": [1], "trial_ids": []}, {"layers": [1], "trial_ids": [2, 2]},
    {"layers": [1], "trial_ids": [False]}, {"layers": [1], "trial_ids": [1.5]},
    {"layers": [1], "num_runs": 0},
    {"layers": [1], "num_runs": 2, "trial_id": 1},
    {"layers": [1], "trial_ids": [1], "trial_id": 1},
    {"layers": [1], "trial_ids": [1], "num_runs": 2},
])
def test_invalid_sweep_selection_fails_before_writes(monkeypatch, tmp_path, selection):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError):
        qng_stage.run_qng_stage(
            "unitary", **selection, device="cpu", parameter_bank_dir=tmp_path / "bank",
        )
    assert list(tmp_path.iterdir()) == []


def test_summary_cannot_overwrite_a_trial_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError):
        qng_stage.run_qng_stage(
            "unitary", layers=[1, 2], num_runs=2, device="cpu",
            parameter_bank_dir=tmp_path / "bank", output=tmp_path / "qng_L1_trial_1.npz",
        )
    assert list(tmp_path.iterdir()) == []


def test_selection_defaults_share_schedule_and_trial_count(monkeypatch):
    monkeypatch.setattr(cfg, "QNG_LAYERS", None)
    monkeypatch.setattr(cfg, "QNG_NUM_RUNS", None)
    monkeypatch.setattr(cfg, "QNG_TRIAL_IDS", None)
    monkeypatch.setattr(cfg, "QNG_TRIAL_ID", None)
    monkeypatch.setattr(cfg, "MAX_LAYER", 7)
    monkeypatch.setattr(cfg, "DENSE_UNTIL_LAYER", 3)
    monkeypatch.setattr(cfg, "SPARSE_STEP", 2)
    monkeypatch.setattr(cfg, "NUM_RUNS", 3)
    assert qng_cli.resolve_qng_selection() == ((1, 2, 3, 5, 7), (1, 2, 3))
    monkeypatch.setattr(cfg, "QNG_LAYERS", (4, 2))
    monkeypatch.setattr(cfg, "QNG_NUM_RUNS", 2)
    assert qng_cli.resolve_qng_selection() == ((4, 2), (1, 2))
    assert qng_cli.resolve_qng_selection([2, 1], trial_ids=[4, 2]) == ((2, 1), (4, 2))
    assert qng_cli.resolve_qng_selection(3, trial_id=5) == ((3,), (5,))


@pytest.mark.parametrize("circuit", ["unitary", "reset"])
@pytest.mark.parametrize("selector", [
    ["--trial-ids", "4", "2"], ["--num-runs", "2"], ["--trial-id", "4"],
])
def test_compute_forwards_expanded_selection_to_stage(monkeypatch, tmp_path, circuit, selector):
    if circuit == "unitary":
        from unitary_pqc import unitary_pqc_overparam_compute as compute
    else:
        from dpqc import DPQC_overparam_reset_compute as compute

    arguments = [
        "--layers", "2", "1", *selector, "--steps", "3", "--device", "cpu",
        "--output", str(tmp_path / "custom.npz"),
    ]
    args = compute._parse_cli_args(arguments)
    assert args.stage == "qng"
    captured = []

    def capture(command, **kwargs):
        captured.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(compute.subprocess, "run", capture)
    assert compute._launch_stage_subprocess("qng", args) == 0
    assert len(captured) == 1
    parser = argparse.ArgumentParser()
    qng_cli.add_qng_arguments(parser)
    forwarded, unused = parser.parse_known_args(captured[0][2:])
    forwarded = qng_cli.finalize_qng_arguments(parser, forwarded)
    assert qng_cli.qng_stage_kwargs(forwarded) == qng_cli.qng_stage_kwargs(args)
    assert forwarded.layers == (2, 1)
    expected_trials = (1, 2) if selector[0] == "--num-runs" else tuple(map(int, selector[1:]))
    assert forwarded.trial_ids == expected_trials
    assert unused == ["--h-param", str(args.h_param), "--device", "cpu"]


@pytest.mark.parametrize("arguments", [
    ["--layers", "1", "1"], ["--trial-ids", "2", "2"],
    ["--num-runs", "2", "--trial-id", "1"],
    ["--trial-ids", "1", "2", "--num-runs", "2"],
])
def test_cli_rejects_ambiguous_or_duplicate_selections(arguments):
    parser = argparse.ArgumentParser()
    qng_cli.add_qng_arguments(parser)
    with pytest.raises(SystemExit):
        args = parser.parse_args(arguments)
        qng_cli.finalize_qng_arguments(parser, args)
