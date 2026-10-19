"""Resolve shared QNG depth/trial selections without numerical dependencies."""

from __future__ import annotations

from collections.abc import Mapping, Set
from numbers import Integral

from common import config_overparam as cfg


_MAX_BANK_INDEX = 2**32 - 1


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer.")
    parsed = int(value)
    if parsed <= 0 or parsed > _MAX_BANK_INDEX:
        raise ValueError(f"{name} must be between 1 and {_MAX_BANK_INDEX}.")
    return parsed


def _integer_sequence(values, name: str, *, allow_scalar: bool = False) -> tuple[int, ...]:
    if allow_scalar and isinstance(values, Integral):
        selected = (_positive_integer(values, name),)
    else:
        if isinstance(values, (str, bytes, Mapping, Set)):
            raise ValueError(f"{name} must be a nonempty sequence of positive integers.")
        try:
            selected = tuple(_positive_integer(value, name) for value in values)
        except TypeError as exc:
            raise ValueError(f"{name} must be a nonempty sequence of positive integers.") from exc
    if not selected:
        raise ValueError(f"{name} must not be empty.")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{name} must not contain duplicates.")
    return selected


def _configured_layers() -> tuple[int, ...]:
    maximum = _positive_integer(cfg.MAX_LAYER, "MAX_LAYER")
    dense_until = _positive_integer(cfg.DENSE_UNTIL_LAYER, "DENSE_UNTIL_LAYER")
    sparse_step = _positive_integer(cfg.SPARSE_STEP, "SPARSE_STEP")
    dense_end = min(maximum, dense_until)
    return tuple(range(1, dense_end + 1)) + tuple(
        range(dense_end + sparse_step, maximum + 1, sparse_step)
    )


def resolve_qng_selection(
    layers=None, *, num_runs=None, trial_id=None, trial_ids=None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return depths and one-based trial IDs, preserving the requested order.

    Explicit trial selectors are mutually exclusive and override all configured
    trial selectors. With no selector, configured QNG_TRIAL_IDS takes precedence
    over the legacy QNG_TRIAL_ID, then QNG_NUM_RUNS (or shared NUM_RUNS).
    QNG_LAYERS=None follows the shared dense/sparse layer schedule.
    """
    if sum(value is not None for value in (num_runs, trial_id, trial_ids)) > 1:
        raise ValueError("Specify only one of num_runs, trial_id, or trial_ids.")

    if layers is None:
        layers = cfg.QNG_LAYERS
    layer_values = _configured_layers() if layers is None else _integer_sequence(
        layers, "layers", allow_scalar=True,
    )

    if num_runs is None and trial_id is None and trial_ids is None:
        trial_ids = cfg.QNG_TRIAL_IDS
        if trial_ids is None:
            trial_id = cfg.QNG_TRIAL_ID
        if trial_ids is None and trial_id is None:
            num_runs = cfg.QNG_NUM_RUNS
            if num_runs is None:
                num_runs = cfg.NUM_RUNS

    if trial_ids is not None:
        trial_values = _integer_sequence(trial_ids, "trial_ids")
    elif trial_id is not None:
        trial_values = (_positive_integer(trial_id, "trial_id"),)
    else:
        count = _positive_integer(num_runs, "num_runs")
        trial_values = tuple(range(1, count + 1))
    return layer_values, trial_values
