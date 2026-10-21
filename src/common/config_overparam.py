#!/usr/bin/env python
# coding: utf-8
"""Configuration for DPQC and Unitary-PQC computations and plots."""


# ------------------------------------------------------------
# Compute entry-point defaults and multi-depth/multi-trial QNG settings
# ------------------------------------------------------------
# Both compute launchers select cached approximate QNG without --stage or
# --solver flags (QNG_SOLVER / QNG_METRIC_REFRESH below). An explicit
# --stage overrides these settings (analysis, all, vqe, qfim, qng).
UNITARY_PQC_DEFAULT_STAGE = "qng"
DPQC_RESET_DEFAULT_STAGE = "qng"
# None follows MAX_LAYER / DENSE_UNTIL_LAYER / SPARSE_STEP below. Set a
# positive integer or a sequence, e.g. (1, 2, 4), to select specific depths.
# QNG runs every selected trial at every selected depth. CLI flags override
# these settings. Each trial keeps its own state and metric cache; saved
# history detail is controlled by QNG_HISTORY_MODE below.
QNG_LAYERS = None
QNG_STEPS = 3000
# None follows NUM_RUNS below (IDs 1..NUM_RUNS). QNG_TRIAL_IDS, when set,
# takes precedence over QNG_TRIAL_ID and then QNG_NUM_RUNS. QNG_TRIAL_ID
# retains the original single-trial option; normally leave it as None.
QNG_NUM_RUNS = None
QNG_TRIAL_IDS = None
QNG_TRIAL_ID = None
QNG_LEARNING_RATE = 0.01
QNG_REGULARIZATION = 0.001
# The exact solver retains the legacy dense SLD-QFIM implementation.
# Cached solvers update their metric at t = 0, K, 2K, ...; gradients remain current.
QNG_SOLVER = "cached_woodbury"
QNG_METRIC_REFRESH = 20
QNG_METRIC_RANK = None  # Positive rank for cached_lowrank; None keeps every mode.
# Compact saves scalar learning curves and sparse parameter checkpoints only.
# Full opts into all parameter/gradient/direction and metric histories.
QNG_HISTORY_MODE = "compact"
QNG_HISTORY_SAMPLE_EVERY = 1000
# Only applies to history_mode="full": None saves dense histories for exact
# and Gram snapshots for fast solvers. True saves dense F for every update.
QNG_STORE_QFIM_HISTORY = None
QNG_TAU_RHO = 1e-12
QNG_NEGATIVE_EIGENVALUE_TOLERANCE = 1e-12
QNG_JVP_CHUNK = 8


# ------------------------------------------------------------
# VQE optimization settings
# ------------------------------------------------------------
H_PARAM = 0.10
# R: number of independent VQE optimization trials for every layer.
NUM_RUNS = 100
STEPS = 10000
# The same maximum update budget and early-stopping settings apply to every h
# in both VQE pipelines, including h = 0.1 and 0.5. Trials stop after sustained
# small relative endpoint changes and mean gradient norms.
VQE_EARLY_STOPPING_ENABLED = True
VQE_EARLY_STOPPING_MIN_STEPS = 2000
VQE_EARLY_STOPPING_WINDOW = 200
VQE_EARLY_STOPPING_PATIENCE = 3
# At t = K, 2K, ... (K = WINDOW), require both strict inequalities:
# abs(E_t - E_(t-K)) / max(1, abs(E_t)) < RTOL
# mean(||grad E_s||_2, s=t-K+1..t) < GRADIENT_TOLERANCE
VQE_EARLY_STOPPING_RTOL = 1e-7
VQE_EARLY_STOPPING_GRADIENT_TOLERANCE = 1e-4
SAMPLE_EVERY = 1000
# Parameter update used by the DPQC and reset-DPQC VQE pipelines.
# Supported values are:
#   "adam": Adam (the historical default),
#   "gradient_descent": deterministic full-batch gradient descent.
DPQC_VQE_OPTIMIZER = "adam"
LEARNING_RATE = 1e-3
TOLERANCE = 1e-2
# At each depth and trial ID, both Cartan circuits start VQE and evaluate
# random-point QFIM/HS/Hessian at exactly the same parameter vector.
# Existing layer blocks are also reused when extending the circuit depth.
# One stream per (PARAMETER_SEED, trial ID, layer), persisted in
# figs/shared_parameters/u3_cartan/seed_<seed>/. CLI: --parameter-seed.
PARAMETER_SEED = 0
# Legacy seeds remain for compatibility; Cartan stages use PARAMETER_SEED.
VQE_SEED_BASE = 0
# Maximum number of parallel VQE trials per batch. With early stopping enabled,
# active trials run together with vmap until each stopping check; stopped trials
# are removed before the next interval. Each trial keeps its own optimizer state
# and stopping decision. Without early stopping, the full batch runs for STEPS.
VQE_BATCH_SIZE = 100
# Exact VQE energy evaluator: "reduced4" (default) eliminates the reset centre
# with a four-qubit Kraus channel; "full5" uses the five-qubit state.
# This changes neither the circuit nor float64 precision. QFIM is unaffected.
VQE_STATE_REPRESENTATION = "reduced4"

# Energy-error thresholds used for the final-energy success probabilities.
# Divide the decade from 1e-1 to 1e-2 into ten equal logarithmic intervals,
# including both endpoints (eleven thresholds in total).
SUCCESS_PROBABILITY_THRESHOLDS = tuple(
    10.0 ** (-1.0 - division / 10.0)
    for division in range(11)
)

# Plot-specific energy-error thresholds for
# ``success_probability_multiple_tolerances.pdf``.  Keep them in strictly
# decreasing order because the success-count validator follows that order;
# the plotting routine presents them in increasing order in the legend.
SUCCESS_PROBABILITY_FIGURE_THRESHOLDS = tuple(
    multiple * 1e-1
    for multiple in range(10, 0, -1)
) + tuple(
    multiple * 1e-2
    for multiple in range(9, 0, -1)
)

# ------------------------------------------------------------
# Layer schedules
# ------------------------------------------------------------
# Shared by all DPQC/reset and Unitary-PQC training and analysis stages.
MAX_LAYER = 16
DENSE_UNTIL_LAYER = 10
SPARSE_STEP = 2

# DPQC/reset VQE optimization
VQE_MAX_LAYER = MAX_LAYER
VQE_DENSE_UNTIL_LAYER = DENSE_UNTIL_LAYER
VQE_SPARSE_STEP = SPARSE_STEP

# Unitary-PQC VQE optimization
UNITARY_PQC_MAX_LAYER = MAX_LAYER
UNITARY_PQC_DENSE_UNTIL_LAYER = DENSE_UNTIL_LAYER
UNITARY_PQC_SPARSE_STEP = SPARSE_STEP

# DPQC/reset random-point QFIM/Hessian analyses
DPQC_QFIM_MAX_LAYER = MAX_LAYER
DPQC_QFIM_DENSE_UNTIL_LAYER = DENSE_UNTIL_LAYER
DPQC_QFIM_SPARSE_STEP = SPARSE_STEP

# Unitary-PQC random-point QFIM/derivative analyses
UNITARY_PQC_QFIM_MAX_LAYER = MAX_LAYER
UNITARY_PQC_QFIM_DENSE_UNTIL_LAYER = DENSE_UNTIL_LAYER
UNITARY_PQC_QFIM_SPARSE_STEP = SPARSE_STEP

# Backward-compatible aliases for the former DPQC-only QFIM names.
QFIM_MAX_LAYER = MAX_LAYER
QFIM_DENSE_UNTIL_LAYER = DENSE_UNTIL_LAYER
QFIM_SPARSE_STEP = SPARSE_STEP

# ------------------------------------------------------------
# QFIM numerical settings
# ------------------------------------------------------------
# Match VQE trial IDs and random QFIM/Hessian samples by default.
NUM_QFIM_SAMPLES = NUM_RUNS
QFIM_EFFECTIVE_RANK_THRESHOLD = 1e-12
EIG_SUM_EPS = 1e-12
QFIM_EIG_PLOT_EPS = 1e-16
QFIM_SAMPLE_SEED_BASE = 0
UNITARY_PQC_QFIM_SAMPLE_SEED_BASE = 123456
PURE_QFIM_LAYER_THRESHOLD = 10
RED_JVP_CHUNK = 16
# Independent parameter points used by QFIM, HS, and Hessian analyses
# are evaluated with a fixed-shape ``jit(vmap(...))`` runner.  Keep this
# smaller than VQE_BATCH_SIZE because derivative matrices grow quadratically
# with the number of circuit parameters.
ANALYSIS_BATCH_SIZE = 1

# Save trace-based / participation-rank QFIM diagnostics at random parameter
# points in addition to the legacy threshold-rank outputs.  Participation
# ranks use the same active spectrum,
# lambda > QFIM_EFFECTIVE_RANK_THRESHOLD.  This switch does not trigger
# independent QFIM evaluations: all metrics are derived from the same
# eigendecomposition.
RUN_QFIM_EFFECTIVE_RANK_RANDOM_POINTS = True

# Observable-Relevant Tangent Kernel (ORTK) numerical settings.
# Unitary-PQC does not require ORTK in the standard numerical pipeline.
RUN_UNITARY_PQC_ORTK_ANALYSIS = False
ORTK_RANK_THRESHOLD = 1e-12
PARTICIPATION_EFFECTIVE_RANK_EPS = 1e-30
ORTK_PARTICIPATION_EPS = PARTICIPATION_EFFECTIVE_RANK_EPS


# Thresholds used for QFIM eigenvalue-count plots along the optimization path.
QFIM_PATH_EIGCOUNT_THRESHOLDS = (1e1, 5e0, 1e0, 1e-1, 1e-2, 1e-3, 1e-4)


# ------------------------------------------------------------
# Hamiltonian-observable invisible-tangent diagnostics
# ------------------------------------------------------------
RUN_INVISIBLE_TANGENT_RANDOM_POINTS = True
RUN_INVISIBLE_TANGENT_OPTIMIZATION_PATH = True

INVISIBLE_TANGENT_QFIM_THRESHOLDS = (
    1e-4,
    1e-6,
    1e-8,
    1e-10,
    1e-12,
    1e-14,
)
INVISIBLE_TANGENT_QFIM_RELATIVE_THRESHOLD = 0.0
INVISIBLE_TANGENT_OBS_SVD_ABS_THRESHOLD = 1e-12
INVISIBLE_TANGENT_OBS_SVD_REL_THRESHOLD = 1e-10

INVISIBLE_TANGENT_NORM_EPS = 1e-24
INVISIBLE_TANGENT_JVP_CHUNK = 16

# None uses all existing random-QFIM samples/layers.
INVISIBLE_TANGENT_RANDOM_NUM_SAMPLES = None
INVISIBLE_TANGENT_RANDOM_LAYERS = None

# None uses all available VQE layers/runs/sampled optimization iterations.
INVISIBLE_TANGENT_OPT_LAYERS = None
INVISIBLE_TANGENT_OPT_RUN_INDICES = None
INVISIBLE_TANGENT_OPT_TARGET_ITERATIONS = None

QFIM_DEGENERACY_RTOL = 1e-8
QFIM_DEGENERACY_ATOL = 1e-12
