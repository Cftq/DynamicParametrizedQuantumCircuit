"""Plot VQE gradients evaluated at the exact points stored in random QFIM archives."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.analysis.energy.random_point_gradients import (
    compute_gradient_distributions, make_qfim_projection_batch, save_gradient_distribution_figures,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS = ('unitary_pqc', 'dpqc_reset')


def _parameter_metadata(archive):
    """Keep the source points' seed and generation rule, even if today's defaults differ."""
    keys = ('parameter_seed', 'parameter_generation_rule', 'parameter_bank_id',
            'parameter_bank_schema_version', 'parameter_bank_parameters_per_layer', 'qfim_sample_seed_base')
    return {key: archive[key] for key in keys if key in archive}


def plot_qfim_projections(path, args, *, expected_h=None):
    from common.tools.plot_random_point_kde import save_projection_scatter_comparisons

    output = args.output_dir or (path.parents[2] / 'figures' / 'qfim' / 'gradient_projections'
                                 if path.parent.parent.name == 'numerical_results'
                                 else path.parent / 'gradient_projections')
    numerical = path.parent / 'gradient_projections'
    field_sweep = expected_h is not None
    scatter_sources = []
    with np.load(path, allow_pickle=False) as archive:
        keep = str(archive['keep_key'].item()) if 'keep_key' in archive else path.stem.removeprefix('qfim_random_points_')
        if keep not in ('keep0123', 'keep01234'):
            raise ValueError(f'{path}: use qfim_random_points_keep0123.npz or qfim_random_points_keep01234.npz.')
        if 'ansatz' in archive and archive['ansatz'].item() != args.model:
            raise ValueError(f'{path}: archive does not match {args.model}.')
        h_value = float(archive['h_param'])
        if expected_h is not None and h_value != expected_h:
            raise ValueError(f'{path}: archived h={h_value:g} does not match requested h={expected_h:g}.')
        sample_count = int(archive['num_qfim_samples'])
        trial_ids = archive.get('trial_ids', np.arange(sample_count))
        parameter_metadata = _parameter_metadata(archive)
        keep_wires = np.arange(4 if keep == 'keep0123' else 5)
        if 'keep_wires' in archive and not np.array_equal(archive['keep_wires'], keep_wires):
            raise ValueError(f'{path}: kept wires do not match {keep}.')
        eig_sum_eps = float(archive['eig_sum_eps'])
        saved_layers = archive['layers'].tolist()
        layers = args.layers if args.layers is not None else saved_layers
        if set(layers) - set(saved_layers) or len(layers) != len(set(layers)):
            raise ValueError(f'{path}: expected distinct depths from {saved_layers}.')
        for depth in layers:
            theta_key = f'L{depth}_theta'
            theta = archive[theta_key]
            reference = archive[f'L{depth}_eigs_desc']
            if (theta.ndim != 2 or not theta.size or theta.dtype != np.float64 or len(theta) != sample_count
                    or theta.shape != reference.shape or not np.isfinite(theta).all()):
                raise ValueError(f'{path}: invalid saved QFIM points or spectra for depth {depth}.')
            name = f'qfim_gradient_projections_{args.model}_h{h_value:g}_{keep}_L{depth}_n{sample_count}'
            theta_hash = hashlib.sha256(theta.tobytes()).hexdigest()
            result_path = (args.output_dir or numerical) / f'{name}.npz'
            pairs_path = result_path if result_path.is_file() else numerical / result_path.name
            use_saved = args.replot or (field_sweep and pairs_path.is_file())
            if use_saved:
                print(f'Loading saved projections: {pairs_path}', flush=True)
                with np.load(pairs_path, allow_pickle=False) as pairs:
                    source = Path(str(pairs['source_archive'].item()).replace('\\', '/'))
                    source = PROJECT_ROOT / source
                    if (source.resolve() != path or pairs['model'].item() != args.model
                            or float(pairs['h_param']) != h_value or int(pairs['layer']) != depth
                            or float(pairs['eig_sum_eps']) != eig_sum_eps
                            or not np.array_equal(pairs['keep_wires'], keep_wires)
                            or not np.array_equal(pairs['trial_ids'], trial_ids)
                            or ('theta_sha256' in pairs and pairs['theta_sha256'].item() != theta_hash)):
                        raise ValueError(f'{name}: saved projections do not match the requested QFIM points.')
                    eigenvalues, components = pairs['eigenvalues'], pairs['abs_projections']
            else:
                print(f'{args.model} {keep} h={h_value:g} L={depth}: projecting all {sample_count} points', flush=True)
                evaluate = make_qfim_projection_batch(args.model, keep, depth, h_value,
                                                      eig_sum_eps=eig_sum_eps, jvp_chunk=int(archive['red_jvp_chunk']))
                eigenvalues, components = np.empty_like(theta), np.empty_like(theta)
                for start in range(0, sample_count, args.batch_size):
                    rows = slice(start, start + args.batch_size)
                    eigenvalues[rows], components[rows] = evaluate(theta[rows])
                import jax
                jax.clear_caches()
            if eigenvalues.shape != reference.shape or not np.allclose(eigenvalues, reference, rtol=1e-7, atol=1e-11):
                raise ValueError(f'{path}: L{depth} projection spectrum disagrees with the QFIM archive.')
            if (components.shape != eigenvalues.shape
                    or any(not np.isfinite(a).all() or np.any(a < 0) for a in (eigenvalues, components))):
                raise ValueError(f'{path}: invalid eigenvalue/gradient pairs at depth {depth}.')
            if not use_saved:
                pairs_path = result_path
                pairs_path.parent.mkdir(parents=True, exist_ok=True)
                source = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
                np.savez_compressed(pairs_path, eigenvalues=eigenvalues, linear_threshold=1e-12,
                                    abs_projections=components, gradient_norm=np.linalg.norm(components, axis=1),
                                    source_archive=source.as_posix(), source_theta_key=theta_key, theta_sha256=theta_hash,
                                    model=args.model, keep_wires=keep_wires, layer=depth, h_param=h_value,
                                    eig_sum_eps=eig_sum_eps, trial_ids=trial_ids, **parameter_metadata)
            scatter_sources.append(pairs_path)
    for figure in save_projection_scatter_comparisons(scatter_sources, output_dir=output):
        print(figure, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, help='Required with explicit archives; --h-params defaults to both circuits.')
    parser.add_argument('--h-params', nargs='+', type=float, metavar='H',
                        help='Plot depth-colored projection scatter plots for these h values (keep0123). Reuse saved pairs and compute only missing layers.')
    parser.add_argument('archives', nargs='*', type=Path)
    parser.add_argument('--bins', type=int, default=50, help='Bin count for ordinary gradient distributions only.')
    parser.add_argument('--batch-size', type=int, default=5)
    parser.add_argument('--qfim-eigenbasis', action='store_true',
                        help='Plot QFIM eigenvalues and absolute projected gradients as a scatter plot.')
    parser.add_argument('--replot', action='store_true',
                        help='Redraw the scatter plot from saved QFIM projections without recomputing them.')
    parser.add_argument('--layers', nargs='+', type=int, help='Depths for --qfim-eigenbasis or --h-params (default: all saved depths).')
    parser.add_argument('--output-dir', type=Path, help='Output directory for a single archive.')
    args = parser.parse_args()
    if args.h_params is not None:
        if args.archives:
            parser.error('Choose either --h-params or explicit archive paths.')
        if not np.isfinite(args.h_params).all() or len(set(args.h_params)) != len(args.h_params):
            parser.error('--h-params requires distinct finite values.')
        models = (args.model,) if args.model else MODELS
        jobs = [(model, h_value, PROJECT_ROOT / 'figs' / model / 'u3_cartan' / f'h_{h_value:g}'
                 / 'numerical_results' / 'qfim' / 'qfim_random_points_keep0123.npz')
                for model in models for h_value in args.h_params]
    else:
        if not args.model or not args.archives:
            parser.error('Provide --h-params, or both --model and one or more archive paths.')
        jobs = [(args.model, None, path.resolve()) for path in args.archives]
    if min(args.bins, args.batch_size) < 1 or (args.output_dir and len(jobs) != 1):
        parser.error('Positive bins/batch size required; --output-dir requires a single archive.')
    projection_mode = args.qfim_eigenbasis or args.h_params is not None
    if (args.layers is not None or args.replot) and not projection_mode:
        parser.error('--layers and --replot require --qfim-eigenbasis or --h-params.')

    import matplotlib
    matplotlib.use('Agg')
    if projection_mode:
        for _, _, path in jobs:
            if not path.is_file():
                parser.error(f'Missing random-point QFIM archive: {path}')
        for model, h_value, path in jobs:
            model_args = argparse.Namespace(**{**vars(args), 'model': model})
            plot_qfim_projections(path, model_args, expected_h=h_value)
        return
    if args.model == 'unitary_pqc':
        from unitary_pqc import unitary_pqc_overparam_common as runtime
        with np.load(args.archives[0]) as source:
            runtime.configure_unitary_pqc_overparam(h_value=float(source['h_param']))
        factory = runtime.make_energy_fn_for_layer
        qubits = runtime.num_total_qubits
        title = 'Unitary PQC'
    else:
        from dpqc import dpqc_reset_vqe_runtime as runtime
        factory = runtime.make_vqe_energy_function
        qubits = runtime.num_system_qubits
        title = 'Reset DPQC'

    import jax

    def loss(theta, matrix, depth):
        return factory(depth, hamiltonian_matrix=matrix)(theta)

    batch_gradient = jax.jit(jax.vmap(jax.grad(loss), in_axes=(0, None, None)), static_argnums=2)
    for path in args.archives:
        path = path.resolve()
        with np.load(path, allow_pickle=False) as archive:
            if 'ansatz' in archive and archive['ansatz'].item() != args.model:
                raise ValueError(f'{path}: archive does not match {args.model}.')
            h_value = float(archive['h_param'])
            matrix = runtime.build_H_matrix_jax(runtime.hamiltonian_terms(h_value), qubits)
            keep = path.stem.removeprefix('qfim_random_points_')
            gradients = {}
            for depth in archive['layers'].tolist():
                theta = archive[f'L{depth}_theta']
                if theta.ndim != 2 or len(theta) != int(archive['num_qfim_samples']) or not np.isfinite(theta).all():
                    raise ValueError(f'{path}: invalid parameter points for depth {depth}.')
                gradients[depth] = np.concatenate([
                    np.asarray(batch_gradient(theta[start:start + args.batch_size], matrix, depth))
                    for start in range(0, len(theta), args.batch_size)
                ])
            stats = compute_gradient_distributions(gradients, bins=args.bins)
            stats.update(_parameter_metadata(archive))
            if 'trial_ids' in archive:
                stats['trial_ids'] = archive['trial_ids']
        output = args.output_dir or (path.parents[2] / 'figures' / 'energy' / 'random_point_gradients'
                                     if path.parent.parent.name == 'numerical_results'
                                     else path.parent / 'random_point_gradients')
        save_gradient_distribution_figures(stats, output, keep_key=keep, title=rf'{title}, $h={h_value:g}$')
        np.savez_compressed(output / f'gradient_distributions_random_points_{keep}.npz', **stats,
                            source_qfim_archive=str(path), ansatz=args.model, h_param=h_value,
                            keep_key=keep, log_base=10, zero_policy='Exact zeros retain separate mass.')
        print(output, flush=True)


if __name__ == '__main__':
    main()
