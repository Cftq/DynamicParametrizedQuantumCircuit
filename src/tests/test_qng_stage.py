"""Archive interoperability and parameter provenance for the QNG stages."""

import numpy as np
import pytest

from common.numerics.qng import make_qng_evaluator
from common.runtime import qng_stage
from common.runtime.shared_parameters import ParameterBank
from dpqc import dpqc_reset_model


@pytest.mark.parametrize("circuit,family", [("unitary", "unitary_pqc"), ("reset", "dpqc_reset")])
def test_default_archive_preserves_trial_metric_and_stage_compatibility(
    monkeypatch, tmp_path, circuit, family,
):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    bank_path = tmp_path / "shared_bank"
    h_param, eta, regularization = 0.25, 0.02, 0.03
    path = qng_stage.run_qng_stage(
        circuit, layers=1, steps=1, learning_rate=eta, solver="exact", history_mode="full",
        regularization=regularization, h_param=h_param, trial_id=2,
        parameter_seed=31, parameter_bank_dir=bank_path, device="cpu",
        tau_rho=1e-11, negative_eigenvalue_tolerance=1e-10, jvp_chunk=7,
    )
    model_directory = tmp_path / "figs" / family / "u3_cartan" / "h_0.25"
    assert path == model_directory / "numerical_results" / "qng" / "qng_L1_trial_2.npz"
    assert not (model_directory / "numerical_results" / "energy").exists()
    if circuit == "reset":
        marker = model_directory / "reset_model_metadata.json"
        assert marker.is_file()
        before = marker.read_bytes()
        # Existing later stages must accept a tree that initially contains
        # only a QNG result, without requiring a VQE archive.
        assert dpqc_reset_model._ensure_model_metadata(model_directory, h_param) == marker
        dpqc_reset_model._validate_model_metadata(model_directory, h_param)
        assert marker.read_bytes() == before

    with np.load(path, allow_pickle=False) as saved:
        assert saved["theta_history"].shape == (2, 60)
        assert saved["energy_history"].shape == (2,)
        assert saved["gradient_history"].shape == (1, 60)
        assert saved["direction_history"].shape == (1, 60)
        assert saved["qfim_history"].shape == (1, 60, 60)
        assert saved["rho_eigenvalue_history"].shape == (2, 16)
        assert saved["metric"].item() == "SLD-QFIM"
        assert saved["learning_rate"].item() == eta
        assert saved["regularization"].item() == regularization
        assert saved["tau_rho"].item() == 1e-11
        assert saved["negative_eigenvalue_tolerance"].item() == 1e-10
        assert saved["h_param"].item() == h_param
        assert saved["trial_id"].item() == 2
        assert saved["parameter_seed"].item() == 31
        assert saved["parameter_names"].shape == (60,)
        np.testing.assert_array_equal(saved["keep_wires"], [0, 1, 2, 3])
        np.testing.assert_array_equal(saved["trial_ids"], [2])
        initial = ParameterBank(bank_path, seed=31).get(1, trial_ids=[2])[0]
        np.testing.assert_array_equal(saved["theta_history"][0], initial)
        evaluate = make_qng_evaluator(
            qng_stage.make_circuit_density(circuit, layers=1), saved["hamiltonian"],
            tau_rho=1e-11, negative_eigenvalue_tolerance=1e-10, jvp_chunk=7,
        )
        evaluation = evaluate(initial)
        # The diagnostic matrix is F, not F + lambda I; reconstruct the
        # actual saved update using the independently reevaluated metric.
        np.testing.assert_allclose(saved["qfim_history"][0], evaluation["qfim"], atol=1e-13)
        np.testing.assert_allclose(saved["gradient_history"][0], evaluation["gradient"], atol=1e-13)
        direction = np.linalg.solve(evaluation["qfim"] + regularization * np.eye(60), evaluation["gradient"])
        np.testing.assert_allclose(saved["direction_history"][0], direction, atol=1e-13)
        np.testing.assert_allclose(saved["theta_history"][1], initial - eta * direction, atol=1e-13)
        for name in ("theta_history", "energy_history", "gradient_history", "qfim_history"):
            assert saved[name].dtype == np.float64
        assert saved["hamiltonian"].dtype == np.complex128


def test_reset_does_not_stamp_unidentified_results(monkeypatch, tmp_path):
    monkeypatch.setattr(qng_stage, "_PROJECT_ROOT", tmp_path)
    model_directory = dpqc_reset_model.reset_output_dir(0.25, root=tmp_path)
    unidentified = model_directory / "numerical_results" / "qfim" / "old_result.npz"
    unidentified.parent.mkdir(parents=True)
    np.savez(unidentified, unknown_model=np.asarray(True))
    bank_path = tmp_path / "unused_bank"
    with pytest.raises(FileNotFoundError, match="existing numerical results"):
        qng_stage.run_qng_stage(
            "reset", layers=1, steps=1, h_param=0.25, device="cpu",
            parameter_bank_dir=bank_path,
        )
    assert not (model_directory / "reset_model_metadata.json").exists()
    assert not bank_path.exists()
    assert not (model_directory / "numerical_results" / "qng").exists()
