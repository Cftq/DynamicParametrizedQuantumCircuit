"""Plot QFIM/Hessian ranks versus depth from saved optimization checkpoints.

Saved Reset DPQC spectra are read directly. Missing diagnostics must be
computed with optimization_path_compute.py; random-point data are never used
as a substitute. Default coverage is all saved depths, trials and checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import warnings

# Support both direct script execution and package imports.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from common.optimization_path.optimization_path_rank import ranks_from_eigenvalues, write_rank_outputs
from common.analysis.energy.vqe_stopping_results import load_stopping_metadata


class StaleOptimizationPathError(ValueError):
    """Saved trajectory diagnostics belong to another VQE history."""


def _indices(value):
    try:
        result = [int(item) for item in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use comma-separated integers.') from exc
    if not result or min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError('Indices must be distinct nonnegative integers.')
    return result


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_path_ranks(root, family, h, metric, *, threshold=1e-12, layers=None, run_indices=None):
    base = Path(root) / 'figs' / family / 'u3_cartan' / f'h_{h:g}'
    filename = ('vqe_optimization_results.npz' if family == 'unitary_pqc'
                else 'vqe_optimization_histories.npz')
    history = base / 'numerical_results' / 'energy' / filename
    if family == 'dpqc_reset':
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'dpqc'))
        from dpqc_reset_model import _validate_model_metadata
        _validate_model_metadata(base, h, require_vqe_archive=True)
    with np.load(history, allow_pickle=False) as data:
        layer_key = 'layers' if family == 'unitary_pqc' else 'vqe_layers'
        available_layers = data[layer_key].astype(int)
        steps = data['sample_iters'].astype(int)
        n_runs = int(data['num_runs'])
        stopping = load_stopping_metadata(
            data, available_layers, num_runs=n_runs,
            optimizer_steps=int(data['steps']) if 'steps' in data else int(steps[-1]),
        )
        if not np.isclose(float(data['h_param']), h, rtol=0, atol=1e-15):
            raise ValueError('VQE history has a different h_param.')
        if family == 'unitary_pqc' and (
            str(data['ansatz'].item()) != 'unitary_pqc'
            or int(data['num_params_per_layer']) != 60
            or str(data['output_variant'].item()) != 'u3_cartan'
        ):
            raise ValueError('Not a 60-parameter Cartan U3 Unitary history.')
    selected_layers = available_layers if layers is None else np.asarray(layers, dtype=int)
    selected_runs = np.arange(n_runs) if run_indices is None else np.asarray(run_indices, dtype=int)
    if not set(selected_layers) <= set(available_layers) or not len(selected_layers):
        raise ValueError('Requested layer is absent from the saved history.')
    if not len(selected_runs) or np.any(selected_runs < 0) or np.any(selected_runs >= n_runs):
        raise ValueError('Requested trial is absent from the saved history.')
    canonical = base / 'numerical_results' / 'qfim' / 'qfim_eigs_history_optimization_path_keep0123.npz'
    ranks, sources = {}, []
    if metric == 'qfim' and canonical.is_file():
        with np.load(canonical, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['sample_iters'], steps)
            if 'analysis_kind' in data and str(data['analysis_kind'].item()) != 'optimization_path':
                raise ValueError('Input is not an optimization-path archive.')
            if 'ansatz' in data and str(data['ansatz'].item()) != family:
                raise ValueError('QFIM archive has a different circuit family.')
            if 'qfim_definition' in data and str(data['qfim_definition'].item()) != 'SLD_QFIM':
                raise ValueError('QFIM archive does not contain the SLD metric.')
            if 'keep_wires' in data:
                np.testing.assert_array_equal(data['keep_wires'], [0, 1, 2, 3])
            if 'h_param' in data and not np.isclose(float(data['h_param']), h, rtol=0, atol=1e-15):
                raise ValueError('QFIM archive has a different h_param.')
            for layer in selected_layers:
                values = data[f'L{layer}']
                if values.shape != (n_runs, len(steps), 60 * layer):
                    raise ValueError(f'L{layer}: unexpected QFIM array shape {values.shape}.')
                ranks[int(layer)] = ranks_from_eigenvalues(values[selected_runs], metric=metric, threshold=threshold)
        sources.append(canonical)
    else:
        source_hash = _sha(history)
        for layer in selected_layers:
            source = base / 'numerical_results' / metric / 'optimization_path' / f'{metric}_optimization_path_L{layer}.npz'
            if not source.is_file():
                raise FileNotFoundError(f'Optimization-path {metric} has not been computed: {source}')
            with np.load(source, allow_pickle=False) as data:
                if str(data['source_sha256'].item()) != source_hash:
                    raise StaleOptimizationPathError(
                        f'Checkpoint uses a different VQE history: {source}'
                    )
                np.testing.assert_array_equal(data['sample_iters'], steps)
                if str(data['family'].item()) != family or str(data['metric'].item()) != metric:
                    raise ValueError(f'Checkpoint model/metric mismatch: {source}')
                if int(data['layer']) != layer or int(data['num_params_per_layer']) != 60:
                    raise ValueError(f'Checkpoint parameter count mismatch: {source}')
                if not np.isclose(float(data['h_param']), h, rtol=0, atol=1e-15):
                    raise ValueError(f'Checkpoint field mismatch: {source}')
                expected_shape = (n_runs, len(steps), 60 * layer)
                if data['eigenvalues'].shape != expected_shape or data['completed'].shape != expected_shape[:2]:
                    raise ValueError(f'Checkpoint array shape mismatch: {source}')
                if metric == 'qfim':
                    np.testing.assert_array_equal(data['kept_wires'], [0, 1, 2, 3])
                if not np.all(data['completed'][selected_runs]):
                    raise ValueError(f'Not all requested trial/checkpoint calculations are complete: {source}')
                ranks[int(layer)] = ranks_from_eigenvalues(data['eigenvalues'][selected_runs], metric=metric, threshold=threshold)
            sources.append(source)
    metadata = {
        'paths': np.asarray([str(p.resolve()) for p in sources]),
        'sha256': np.asarray([_sha(p) for p in sources]),
        'vqe_history': str(history.resolve()),
        'vqe_history_sha256': _sha(history),
        'run_indices': selected_runs,
        'coverage': 'all saved trials' if len(selected_runs) == n_runs else 'explicit trial subset',
        'full_history_trial_count': n_runs,
        'state': 'reduced keep0123' if metric == 'qfim' else 'energy Hessian in all 60L angles',
        'has_early_stops': any(
            np.any(stopping['stopped_early_by_layer'][int(layer)][selected_runs])
            for layer in selected_layers
        ),
        'history_tail_policy': 'hold_terminal_state',
    }
    if stopping['has_metadata']:
        for layer in selected_layers:
            metadata[f'L{layer}_stop_steps'] = stopping['stop_steps_by_layer'][int(layer)][selected_runs]
    output_dir = base / 'figures' / metric
    if metric == 'qfim':
        output_dir /= 'rank'
    output_dir /= 'optimization_path'
    if threshold != 1e-12:
        output_dir /= f'threshold_{threshold:g}'
    if run_indices is not None:
        output_dir /= 'runs_' + '_'.join(str(i) for i in selected_runs)
    if layers is not None:
        output_dir /= 'layers_' + '_'.join(str(i) for i in selected_layers)
    return ranks, steps, output_dir, metadata


def render_optimization_path_ranks(
    *, family, h_param, repo_root=None, allow_missing=False,
    allow_stale=False, metrics=('qfim',),
):
    """Render selected saved trajectory ranks (QFIM only by default).

    The visualizers use their working directory as the result-tree root.
    Both metrics use the established absolute cutoff 1e-12; QFIM is the
    reduced keep0123 SLD metric. No training or matrix calculation runs here.
    Validate selected inputs before writing figures so that an explicit rank-only
    request cannot leave partial output when a selected metric is missing or invalid.

    Normal visualization may opt into skipping missing or stale archives with
    a warning. Stale spectra are never plotted. Incomplete or otherwise
    inconsistent archives remain errors in either mode.
    """
    if family not in ('unitary_pqc', 'dpqc_reset'):
        raise ValueError('Optimization-path ranks require Cartan U3 Unitary or Reset DPQC.')
    selected_h = float(h_param)
    if not np.isfinite(selected_h):
        raise ValueError('h_param must be finite.')
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or any(
        metric not in ('qfim', 'hessian') for metric in metrics
    ):
        raise ValueError('metrics must select distinct qfim/hessian values.')
    root = Path.cwd() if repo_root is None else Path(repo_root)
    threshold = 1e-12
    prepared, skipped = {}, {}
    for metric in metrics:
        try:
            prepared[metric] = load_path_ranks(
                root, family, selected_h, metric, threshold=threshold,
            )
        except StaleOptimizationPathError as exc:
            if not allow_stale:
                raise
            message = (
                f'Skipped optimization-path {metric} rank figures for '
                f'{family}, h={selected_h:g}: {exc}. '
                'Recompute the optimization-path spectra from the current saved '
                'VQE history to update these figures. No optimization rerun is needed. '
                'Existing optimization-path figures have not been updated.'
            )
            skipped[metric] = message
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        except FileNotFoundError as exc:
            message = (
                f'Missing saved optimization-path {metric} data for '
                f'{family}, h={selected_h:g}: {exc}. '
                'With the VQE history available, compute the saved spectra first: '
                'python src/common/optimization_path/optimization_path_compute.py '
                f'--family {family} --h-param {selected_h:g} --metric {metric}'
            )
            if not allow_missing:
                raise FileNotFoundError(message) from exc
            skipped[metric] = message
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    outputs = {}
    for metric, (ranks, steps, directory, metadata) in prepared.items():
        outputs[metric] = write_rank_outputs(
            ranks, steps, directory, metric=metric, family=family,
            h_param=selected_h, threshold=threshold, metadata=metadata,
        )
    return {'outputs': outputs, 'skipped': skipped}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['dpqc_reset'], default='dpqc_reset')
    parser.add_argument('--metric', choices=['both', 'qfim', 'hessian'], default='qfim')
    parser.add_argument('--h-param', nargs='+', type=float, default=[0.1, 0.5, 0.9])
    parser.add_argument('--threshold', type=float, default=1e-12)
    parser.add_argument('--layers', type=_indices)
    parser.add_argument('--run-indices', type=_indices)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args(argv)
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error('--threshold must be finite and positive.')
    if not all(np.isfinite(h) for h in args.h_param):
        parser.error('--h-param must contain finite values.')
    families = [args.family]
    metrics = ['qfim', 'hessian'] if args.metric == 'both' else [args.metric]
    for family in families:
        for h in args.h_param:
            for metric in metrics:
                ranks, steps, directory, metadata = load_path_ranks(
                    args.repo_root, family, h, metric, threshold=args.threshold,
                    layers=args.layers, run_indices=args.run_indices,
                )
                paths = write_rank_outputs(ranks, steps, directory, metric=metric,
                    family=family, h_param=h, threshold=args.threshold, metadata=metadata)
                for key, path in paths.items():
                    print(f'{key}: {path}', flush=True)


if __name__ == '__main__':
    main()
