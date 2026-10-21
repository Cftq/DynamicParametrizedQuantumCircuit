"""Launchers run QFIM-only analyses and keep QNG/training dispatch intact."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


LAUNCHERS = (
    "unitary_pqc.unitary_pqc_overparam_compute",
    "dpqc.DPQC_overparam_reset_compute",
)


@pytest.mark.parametrize("module_name", LAUNCHERS)
@pytest.mark.parametrize("stage,expected", [
    ("analysis", ["qfim"]), ("all", ["vqe", "qfim"]),
    ("vqe", ["vqe"]), ("qfim", ["qfim"]), ("qng", ["qng"]),
])
def test_selected_stage_dispatches_only_requested_work(monkeypatch, module_name, stage, expected):
    launcher = importlib.import_module(module_name)
    launched = []
    monkeypatch.setattr(launcher.dpqc_wsl, "maybe_relaunch_in_wsl", lambda *args, **kwargs: None)
    monkeypatch.setattr(launcher, "_launch_stage_subprocess", lambda name, args: launched.append(name) or 0)
    assert launcher.main(["--stage", stage, "--device", "cpu"]) == 0
    assert launched == expected


@pytest.mark.parametrize("module_name", LAUNCHERS)
def test_hessian_is_not_a_compute_stage(module_name, capsys):
    launcher = importlib.import_module(module_name)
    with pytest.raises(SystemExit) as exc_info:
        launcher._parse_cli_args(["--stage", "hessian"])
    assert exc_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Unsupported"):
        launcher._launch_stage_subprocess("hessian", SimpleNamespace())


@pytest.mark.parametrize("module_name", LAUNCHERS)
def test_failed_training_does_not_launch_analysis(monkeypatch, module_name):
    launcher = importlib.import_module(module_name)
    launched = []
    monkeypatch.setattr(launcher.dpqc_wsl, "maybe_relaunch_in_wsl", lambda *args, **kwargs: None)
    monkeypatch.setattr(launcher, "_launch_stage_subprocess", lambda name, args: launched.append(name) or 7)
    assert launcher.main(["--stage", "all", "--device", "cpu"]) == 7
    assert launched == ["vqe"]


def test_unitary_random_only_reaches_qfim_subprocess(monkeypatch):
    from unitary_pqc import unitary_pqc_overparam_compute as launcher
    commands = []
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )
    args = launcher._parse_cli_args([
        "--stage", "analysis", "--random-only", "--device", "cpu",
        "--analysis-batch-size", "1", "--parameter-seed", "42",
    ])
    assert launcher._run_split_cli_pipeline(args) == 0
    assert len(commands) == 1
    command = commands[0]
    assert Path(command[1]).name == "unitary_pqc_overparam_qfim.py"
    assert "--random-only" in command
    assert command[command.index("--analysis-batch-size") + 1] == "1"
    assert command[command.index("--parameter-seed") + 1] == "42"


def test_legacy_unitary_api_only_trains_and_computes_qfim(monkeypatch):
    from unitary_pqc import unitary_pqc_overparam_compute as launcher
    calls = []
    modules = {
        "cli": SimpleNamespace(load_stage_common=lambda *args: calls.append("initialize")),
        "vqe": SimpleNamespace(run_unitary_pqc_vqe_stage=lambda **kwargs: calls.append("vqe")),
        "qfim": SimpleNamespace(run_unitary_pqc_qfim_stage=lambda **kwargs: calls.append("qfim") or {"analysis_batch_size": 1}),
        "common": SimpleNamespace(collect_unitary_pqc_result=lambda: {"h_param": 0.1}),
    }
    monkeypatch.setattr(launcher, "_stage_module", modules.__getitem__)
    result = launcher.run_unitary_pqc_overparam(h_param=0.1)
    assert calls == ["initialize", "vqe", "qfim"]
    assert result == {"h_param": 0.1, "analysis_batch_size": 1}


@pytest.mark.parametrize("module_name", LAUNCHERS)
def test_compute_help_describes_qfim_without_hessian_or_hs(module_name, capsys):
    launcher = importlib.import_module(module_name)
    with pytest.raises(SystemExit) as exc_info:
        launcher._parse_cli_args(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "QFIM only" in help_text
    assert "QFIM/HS" not in help_text
    assert "Hessian" not in launcher.__doc__
