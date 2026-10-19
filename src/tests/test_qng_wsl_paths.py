"""QNG path options retain their destination when a Windows CLI enters WSL."""

import pytest

from common.runtime.dpqc_wsl import _forward_arguments


@pytest.mark.parametrize("option", ["--output", "--parameter-bank-dir"])
@pytest.mark.parametrize("equals_form", [False, True])
@pytest.mark.parametrize("windows_path,linux_path", [
    (r".\output\trial.npz", "./output/trial.npz"),
    (r"..\shared bank\trial 2.npz", "../shared bank/trial 2.npz"),
    (r"output\試行結果.npz", "output/試行結果.npz"),
    (r"C:\Users\Example User\output\trial.npz", "/mnt/c/Users/Example User/output/trial.npz"),
    ("D:/results/trial.npz", "/mnt/d/results/trial.npz"),
    ("output/trial.npz", "output/trial.npz"),
    ("/tmp/shared bank/trial.npz", "/tmp/shared bank/trial.npz"),
    (r"/tmp/literal\backslash.npz", r"/tmp/literal\backslash.npz"),
])
def test_path_options_translate_both_argument_forms(option, equals_form, windows_path, linux_path):
    supplied = [f"{option}={windows_path}"] if equals_form else [option, windows_path]
    expected = [f"{option}={linux_path}"] if equals_form else [option, linux_path]
    assert _forward_arguments(supplied, "cpu") == expected + ["--device", "cpu"]


@pytest.mark.parametrize("device,preserve_auto,expected_device", [
    ("auto", False, "gpu"),
    ("auto", True, "auto"),
    ("cpu", False, "cpu"),
    ("gpu", True, "gpu"),
])
def test_path_translation_preserves_device_policy_and_unrelated_arguments(
    device, preserve_auto, expected_device,
):
    supplied = [
        "--layers", "2", "1", "--trial-ids", "4", "2",
        "--output", r".\output dir\results.npz",
        r"--parameter-bank-dir=..\shared bank",
        r"--label=unchanged\text", r"unrelated\positional",
        "--device", "cpu", "--device=gpu", "--steps", "3",
    ]
    expected = [
        "--layers", "2", "1", "--trial-ids", "4", "2",
        "--output", "./output dir/results.npz",
        "--parameter-bank-dir=../shared bank",
        r"--label=unchanged\text", r"unrelated\positional",
        "--steps", "3", "--device", expected_device,
    ]
    assert _forward_arguments(supplied, device, preserve_auto=preserve_auto) == expected
