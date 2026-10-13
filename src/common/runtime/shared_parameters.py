"""Persistent trial/layer parameters shared by both Cartan circuit pipelines.

Only missing (trial ID, layer) blocks are generated. Depth, trial count,
Hamiltonian, model, stage, and batching never enter the random seed. Each
immutable block is published atomically, so independent stage processes can
extend the same bank without replacing another process's records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
from pathlib import Path
import tempfile

SCHEMA_VERSION = 1
GENERATION_RULE = (
    "numpy.PCG64(SeedSequence(seed, spawn_key=(1, trial_id, layer))); "
    "Generator.uniform(-pi, pi, parameters_per_layer); float64; "
    "one-based trial_id and layer; concatenate layers in ascending order"
)
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_MAX_INDEX = 2**32 - 1


def _integer(value, name, *, minimum=1, maximum=_MAX_INDEX):
    import numpy as np

    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return result


def resolve_parameter_seed(value=None) -> int:
    if value is None:
        from common import config_overparam as cfg
        value = cfg.PARAMETER_SEED
    return _integer(value, "parameter_seed", minimum=0, maximum=2**63 - 1)


def _seed_argument(value):
    try:
        return resolve_parameter_seed(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_parameter_arguments(parser) -> None:
    parser.add_argument(
        "--parameter-seed", "--seed-base", type=_seed_argument, default=None,
        help="Shared random-point/VQE seed (default: config_overparam.PARAMETER_SEED).",
    )
    parser.add_argument(
        "--parameter-bank-dir", type=Path, default=None,
        help="Persistent parameter bank; must match the chosen seed and layer width.",
    )


def _trial_ids(num_trials=None, trial_ids=None):
    import numpy as np

    if (num_trials is None) == (trial_ids is None):
        raise ValueError("Specify exactly one of num_trials or trial_ids.")
    if trial_ids is None:
        count = _integer(num_trials, "num_trials")
        return np.arange(1, count + 1, dtype=np.int64)
    # Preserve Python booleans/floats until validation instead of coercing a
    # mixed sequence such as [2, True] to an apparently valid integer array.
    raw = np.asarray(trial_ids, dtype=object)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("trial_ids must be a nonempty one-dimensional sequence.")
    ids = np.asarray([_integer(value, "trial_id") for value in raw], dtype=np.int64)
    if np.unique(ids).size != ids.size:
        raise ValueError("trial_ids must be distinct.")
    return ids


def _publish(path, write):
    """Publish a complete file without overwriting an existing record.

    The temporary file and target share a filesystem. Hard-link creation is
    atomic on the project's NTFS/Linux filesystems; a racing writer can only
    observe a complete record. No mutable bank-wide index or lock is needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".parameter-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        Path(temporary).unlink(missing_ok=True)


class ParameterBank:
    """Read or extend a bank of immutable float64 layer blocks.

    Explicit directories identify a single seed and parameter layout. A seed
    mismatch fails rather than overwriting saved data. The default location is
    shared across reset-DPQC, Unitary-PQC, and Hamiltonian conditions.
    """

    def __init__(self, directory=None, *, seed=None, parameters_per_layer=60):
        self.seed = resolve_parameter_seed(seed)
        self.parameters_per_layer = _integer(parameters_per_layer, "parameters_per_layer")
        if directory is None:
            directory = (
                _PROJECT_ROOT / "figs" / "shared_parameters" / "u3_cartan"
                / f"seed_{self.seed}"
            )
        self.directory = Path(directory).expanduser().resolve()
        self._manifest = {
            "schema_version": SCHEMA_VERSION,
            "seed": self.seed,
            "parameters_per_layer": self.parameters_per_layer,
            "generation_rule": GENERATION_RULE,
            "distribution": "uniform[-pi, pi)",
            "dtype": "float64",
            "trial_id_origin": 1,
            "layer_origin": 1,
            "storage": "trial_<trial_id>/layer_<layer>.npz",
        }
        identity = json.dumps(self._manifest, sort_keys=True).encode("utf-8")
        self.bank_id = hashlib.sha256(identity).hexdigest()
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.exists():
            encoded = json.dumps(self._manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
            _publish(manifest_path, lambda stream: stream.write(encoded))
        actual = json.loads(manifest_path.read_text(encoding="utf-8"))
        if actual != self._manifest:
            raise ValueError(
                f"Incompatible parameter bank at {self.directory}: seed, layout, or "
                "generation rule differs. Select the matching seed or another directory."
            )

    def _generate_layer(self, trial_id: int, layer: int) -> np.ndarray:
        import numpy as np

        sequence = np.random.SeedSequence(
            self.seed, spawn_key=(SCHEMA_VERSION, trial_id, layer),
        )
        return np.random.Generator(np.random.PCG64(sequence)).uniform(
            -np.pi, np.pi, self.parameters_per_layer,
        ).astype(np.float64, copy=False)

    def _layer(self, trial_id: int, layer: int) -> np.ndarray:
        import numpy as np

        path = self.directory / f"trial_{trial_id}" / f"layer_{layer}.npz"
        expected = {
            "trial_id": trial_id,
            "layer": layer,
            "parameter_seed": self.seed,
            "parameter_bank_id": self.bank_id,
            "parameter_generation_rule": GENERATION_RULE,
        }
        if not path.exists():
            theta = self._generate_layer(trial_id, layer)
            digest = hashlib.sha256(theta.astype("<f8", copy=False).tobytes()).hexdigest()
            _publish(path, lambda stream: np.savez(
                stream, theta=theta, theta_sha256=np.asarray(digest), **expected,
            ))
        try:
            with np.load(path, allow_pickle=False) as record:
                for key, value in expected.items():
                    if record[key].shape != () or record[key].item() != value:
                        raise ValueError(f"Mismatched {key}")
                theta = np.array(record["theta"], copy=True)
                if (theta.dtype != np.dtype(np.float64)
                        or theta.shape != (self.parameters_per_layer,)
                        or not np.all(np.isfinite(theta))
                        or np.any(theta < -np.pi) or np.any(theta >= np.pi)):
                    raise ValueError("Invalid layer parameters")
                digest = hashlib.sha256(theta.astype("<f8", copy=False).tobytes()).hexdigest()
                if record["theta_sha256"].shape != () or record["theta_sha256"].item() != digest:
                    raise ValueError("Parameter checksum mismatch")
        except (KeyError, ValueError, OSError, EOFError) as exc:
            raise ValueError(f"Invalid saved parameter block {path}: {exc}") from exc
        return theta

    def get(self, n_layer, num_trials=None, *, trial_ids=None) -> np.ndarray:
        """Return independent copies in requested trial order and layer order."""
        import numpy as np

        depth = _integer(n_layer, "n_layer")
        ids = _trial_ids(num_trials, trial_ids)
        theta = np.empty((ids.size, depth, self.parameters_per_layer), dtype=np.float64)
        for row, trial_id in enumerate(ids):
            for layer in range(1, depth + 1):
                theta[row, layer - 1] = self._layer(int(trial_id), layer)
        return theta.reshape(ids.size, depth * self.parameters_per_layer)

    def metadata(self, num_trials=None, *, trial_ids=None) -> dict:
        """NPZ-compatible provenance; trial IDs correspond to the array's rows."""
        import numpy as np

        return {
            "parameter_seed": np.asarray(self.seed, dtype=np.int64),
            "parameter_generation_rule": np.asarray(GENERATION_RULE),
            "parameter_bank_dir": np.asarray(str(self.directory)),
            "parameter_bank_schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int64),
            "parameter_bank_parameters_per_layer": np.asarray(self.parameters_per_layer, dtype=np.int64),
            "parameter_bank_id": np.asarray(self.bank_id),
            "trial_ids": _trial_ids(num_trials, trial_ids),
        }

    def verify(self, theta, n_layer, num_trials=None, *, trial_ids=None) -> None:
        """Check evaluation/initial arrays against the saved bank, exactly."""
        import numpy as np

        expected = self.get(n_layer, num_trials, trial_ids=trial_ids)
        actual = np.asarray(theta)
        if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
            raise ValueError(f"Parameters do not match the shared bank at depth {n_layer}.")
