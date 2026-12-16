"""Conservative, device-side stopping shared by both VQE optimizers.

JAX is imported only when a runner is constructed. Active trials run in parallel
between convergence checks. Stopped trials are removed before the next interval
and retain their terminal state without further optimization evaluations.
"""

from dataclasses import dataclass, fields
import math
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class EarlyStoppingConfig:
    enabled: bool = True
    min_steps: int = 2000
    window: int = 200
    patience: int = 3
    rtol: float = 1e-7
    gradient_tolerance: float = 1e-4

    def __post_init__(self):
        if not isinstance(self.enabled, (bool, np.bool_)):
            raise ValueError("early stopping enabled must be a boolean")
        for name in ("min_steps", "window", "patience"):
            value = getattr(self, name)
            lower = 0 if name == "min_steps" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f"early stopping {name} must be an integer >= {lower}")
        for name in ("rtol", "gradient_tolerance"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"early stopping {name} must be finite and nonnegative")

    @classmethod
    def from_config(cls, config):
        defaults = cls()
        return cls(**{
            field.name: getattr(
                config, "VQE_EARLY_STOPPING_" + field.name.upper(),
                getattr(defaults, field.name),
            )
            for field in fields(cls)
        })

    def metadata(self):
        return {
            **{
                "early_stopping_" + field.name: np.asarray(getattr(self, field.name))
                for field in fields(self)
            },
            "early_stopping_method": np.asarray("endpoint_relative_change_mean_gradient_v2"),
            "history_tail_policy": np.asarray("hold_terminal_state"),
            "vqe_execution_mode": np.asarray(self.execution_mode),
        }

    @property
    def execution_mode(self):
        return "parallel_active_trials" if self.enabled else "vectorized_fixed_steps"


def make_early_stopping_batch_runner(
    *, energy_fn, wrap_fn, optimizer, num_steps, sample_iterations,
    config, history_includes_endpoint=True, return_stop_info=False,
    record_auxiliary=False,
):
    """Build a parallel optimizer with independent stopping for every trial.

    At t = K, 2K, ... with K = ``window``, a window is quiet exactly when
    abs(E_t - E_(t-K)) / max(1, abs(E_t)) < ``rtol`` and the mean gradient
    norm over updates t-K+1 through t is < ``gradient_tolerance``. The
    gradient at t-K is excluded and the one at t is included. ``patience``
    consecutive quiet windows and ``min_steps`` updates are required.

    Outputs are theta_final, energy_trace, gradient_norm_trace, theta_samples;
    optionally followed by stop_steps and stopped_early. If record_auxiliary
    is enabled, energy_fn returns (energy, scalar) and the scalar trace is
    appended after all other outputs. Trace index t always refers to theta_t.
    The unitary legacy convention omits index num_steps.
    With stopping enabled, a host loop dispatches compiled vmap intervals up
    to each check boundary. It reads only stop flags, removes finished trials,
    and carries the remaining optimizer state into the next interval. Changed
    active counts can require a new JAX compilation. Full traces stay on the
    device until the caller requests them. This returned callable must not be
    wrapped in another jit: active-count changes are managed on the host.
    Disabled stopping uses one compiled vmap loop for the full step budget.
    """
    import jax
    import jax.numpy as jnp

    if not isinstance(config, EarlyStoppingConfig):
        raise TypeError("config must be an EarlyStoppingConfig")
    if isinstance(num_steps, bool) or not isinstance(num_steps, Integral) or num_steps < 0:
        raise ValueError("num_steps must be a nonnegative integer")
    num_steps = int(num_steps)
    sample_iterations = np.asarray(sample_iterations)
    if (sample_iterations.ndim != 1
            or (sample_iterations.size and sample_iterations.dtype.kind not in "iu")
            or np.unique(sample_iterations).size != sample_iterations.size
            or np.any(sample_iterations < 0)
            or np.any(sample_iterations > num_steps)):
        raise ValueError("sample_iterations must be unique integer coordinates in [0, num_steps]")
    if not history_includes_endpoint and np.any(sample_iterations >= num_steps):
        raise ValueError("pre-update sample_iterations must be less than num_steps")
    slots = np.full(num_steps + 1, -1, dtype=np.int32)
    slots[sample_iterations.astype(np.int64)] = np.arange(sample_iterations.size)
    slots = jnp.asarray(slots)
    sample_times = jnp.asarray(sample_iterations, dtype=jnp.int32)
    value_and_grad = jax.value_and_grad(energy_fn, has_aux=record_auxiliary)

    def evaluate(theta):
        value, gradient = value_and_grad(theta)
        if record_auxiliary:
            energy, auxiliary = value
            return energy, gradient, auxiliary
        return value, gradient, ()

    def record_sample(buffer, step, parameters):
        if sample_iterations.size == 0:
            return buffer
        slot = slots[step]
        return jax.lax.cond(
            slot >= 0, lambda b: b.at[slot].set(parameters), lambda b: b, buffer,
        )

    def initialize_one(theta):
        # Both numerical pipelines promise float64 optimizer state, including
        # when a caller supplies float32 starting parameters.
        theta = jnp.asarray(theta, dtype=jnp.float64)
        energy, grad, auxiliary = evaluate(theta)
        initial_norm = jnp.linalg.norm(grad)
        opt_state = optimizer.init(theta)
        energies = jnp.zeros((num_steps + 1,), dtype=energy.dtype).at[0].set(energy)
        norms = jnp.zeros_like(energies).at[0].set(initial_norm)
        samples = jnp.zeros((sample_iterations.size, theta.size), dtype=theta.dtype)

        samples = record_sample(samples, 0, theta)
        auxiliary_trace = ()
        if record_auxiliary:
            auxiliary = jnp.asarray(auxiliary)
            if auxiliary.ndim != 0:
                raise ValueError("energy_fn must return a scalar auxiliary value")
            auxiliary_trace = jnp.zeros_like(energies, dtype=auxiliary.dtype).at[0].set(auxiliary)
        initial_finite = jnp.isfinite(energy) & jnp.isfinite(initial_norm)
        return (
            jnp.int32(0), theta, opt_state, energy, grad, energies, norms, samples,
            energy, jnp.zeros_like(energy), initial_finite, jnp.int32(0),
            auxiliary_trace, jnp.bool_(False),
        )

    def step(state):
        (iteration, theta_old, opt_old, _, grad_old, energy_trace, norm_trace,
         theta_samples, window_energy, gradient_norm_sum, finite, quiet,
         auxiliary_trace, _) = state
        updates, opt_new = optimizer.update(grad_old, opt_old, theta_old)
        theta_new = wrap_fn(theta_old + updates)
        energy_new, grad_new, auxiliary_new = evaluate(theta_new)
        norm_new = jnp.linalg.norm(grad_new)
        iteration = iteration + 1
        energy_trace = energy_trace.at[iteration].set(energy_new)
        norm_trace = norm_trace.at[iteration].set(norm_new)
        theta_samples = record_sample(theta_samples, iteration, theta_new)
        if record_auxiliary:
            auxiliary_trace = auxiliary_trace.at[iteration].set(auxiliary_new)

        stopped = jnp.bool_(False)
        if config.enabled:
            # Add only gradients at newly reached states, so the K-step
            # mean excludes the boundary gradient retained from last time.
            gradient_norm_sum = gradient_norm_sum + norm_new
            finite = finite & jnp.isfinite(energy_new) & jnp.isfinite(norm_new)
            check = (iteration % config.window) == 0
            relative_change = jnp.abs(energy_new - window_energy) / jnp.maximum(
                1.0, jnp.abs(energy_new),
            )
            mean_gradient_norm = gradient_norm_sum / config.window
            is_quiet = (
                finite & (relative_change < config.rtol)
                & (mean_gradient_norm < config.gradient_tolerance)
            )
            quiet = jnp.where(check, jnp.where(is_quiet, quiet + 1, 0), quiet)
            window_energy = jnp.where(check, energy_new, window_energy)
            gradient_norm_sum = jnp.where(check, 0.0, gradient_norm_sum)
            # Keep nonfinite trials ineligible for convergence throughout.
            stopped = check & (iteration >= config.min_steps) & (quiet >= config.patience)
        return (iteration, theta_new, opt_new, energy_new, grad_new,
                energy_trace, norm_trace, theta_samples, window_energy,
                gradient_norm_sum, finite, quiet, auxiliary_trace, stopped)

    def advance_one(state, target_iteration):
        return jax.lax.while_loop(
            lambda current: (current[0] < target_iteration) & ~current[-1],
            step, state,
        )

    def finalize_one(result):
        stop_step, theta_final = result[:2]
        # Retain legacy rectangular archives without inventing new evaluations.
        # The stop metadata distinguishes terminal carry-forward values.
        trace_length = num_steps + int(history_includes_endpoint)
        indices = jnp.minimum(jnp.arange(trace_length), stop_step)
        energy_trace = result[5][indices]
        norm_trace = result[6][indices]
        samples = jnp.where((sample_times > stop_step)[:, None], theta_final[None, :], result[7])
        output = (theta_final, energy_trace, norm_trace, samples)
        if return_stop_info:
            output += (stop_step, stop_step < num_steps)
        if record_auxiliary:
            output += (result[-2][indices],)
        return output

    if not config.enabled:
        def optimize_one(theta):
            return finalize_one(advance_one(initialize_one(theta), num_steps))
        return jax.jit(jax.vmap(optimize_one))

    initialize_batch = jax.jit(jax.vmap(initialize_one))
    advance_batch = jax.jit(jax.vmap(advance_one, in_axes=(0, None)))
    finalize_batch = jax.jit(jax.vmap(finalize_one))

    def take_trials(state, indices):
        # vmap gives every optimizer leaf a leading trial axis, including
        # Adam's scalar update counter; empty states remain empty pytrees.
        indices = jnp.asarray(indices, dtype=jnp.int32)
        return jax.tree_util.tree_map(lambda value: value[indices], state)

    def run_active_batch(theta_batch):
        theta_batch = jnp.asarray(theta_batch, dtype=jnp.float64)
        if theta_batch.ndim != 2 or theta_batch.shape[0] == 0:
            raise ValueError("theta_batch must have shape (positive number of trials, parameters)")
        active_ids = np.arange(theta_batch.shape[0])
        state = initialize_batch(theta_batch)
        if num_steps == 0:
            return finalize_batch(state)
        finished_ids, finished_outputs = [], []
        boundaries = list(range(config.window, num_steps, config.window)) + [num_steps]
        for target in boundaries:
            # Every active trial starts at the same iteration, and no stop
            # check occurs before this interval's end. vmap therefore does
            # useful work for every lane throughout the interval.
            state = advance_batch(state, jnp.asarray(target, dtype=jnp.int32))
            if target == num_steps:
                finished = np.ones(active_ids.size, dtype=bool)
            else:
                # Only these few booleans cross to the host at each check.
                finished = np.asarray(jax.device_get(state[-1]), dtype=bool)
            if not np.any(finished):
                continue
            finished_ids.append(active_ids[finished])
            finished_state = state if np.all(finished) else take_trials(state, np.flatnonzero(finished))
            finished_outputs.append(finalize_batch(finished_state))
            if np.all(finished):
                break
            survivors = np.flatnonzero(~finished)
            state = take_trials(state, survivors)
            active_ids = active_ids[survivors]

        # Trials can finish in any order; restore the input order and the
        # historical rectangular output arrays without reevaluating energies.
        order = jnp.asarray(np.argsort(np.concatenate(finished_ids)), dtype=jnp.int32)
        return jax.tree_util.tree_map(
            lambda *parts: jnp.concatenate(parts, axis=0)[order], *finished_outputs,
        )

    return run_active_batch
