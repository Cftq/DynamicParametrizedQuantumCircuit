#!/usr/bin/env python
"""Compute missing optimization-path spectra sequentially and save rank plots.

The default includes every saved layer, trial, and checkpoint for Reset-DPQC
at h=0.1, 0.5, and 0.9. Missing spectra are calculated by the resumable
optimization_path_compute.py CLI. Native Windows compute commands
route to the configured WSL runtime while plotting stays in this interpreter.

Run status and append-only logs are saved under tmp/trajectory_rank. A job is
complete only after its full-coverage plots and statistics have been saved.
Re-running validates the scientific archives again and resumes missing points;
a previous JSON completion flag never substitutes for archive validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

# Support both direct script execution and package imports.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common.optimization_path.optimization_path_io import replace_with_retry


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("dpqc_reset",)
METRICS = ("qfim", "hessian")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, default="dpqc_reset")
    parser.add_argument("--metric", choices=("both", *METRICS), default="both")
    parser.add_argument("--h-param", nargs="+", type=_finite_float, default=[0.1, 0.5, 0.9])
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--chunk-size", type=_positive_int, default=960)
    parser.add_argument("--checkpoint-every", type=_positive_int, default=5)
    parser.add_argument("--status-dir", type=Path, default=PROJECT_ROOT / "tmp" / "trajectory_rank")
    return parser


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_status(path: Path, status: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(status, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_retry(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def plan_jobs(args, *, root: Path = PROJECT_ROOT, python: str | None = None) -> list[dict]:
    """Build argv arrays only; no shell or numerical imports are involved."""
    python = sys.executable if python is None else python
    if args.family not in FAMILIES:
        raise ValueError(f"Unsupported circuit family: {args.family}")
    families = (args.family,)
    metrics = METRICS if args.metric == "both" else (args.metric,)
    jobs = []
    for h in dict.fromkeys(args.h_param):
        for family in families:
            for metric in metrics:
                h_tag = f"{h:g}"
                base = root / "figs" / family / "u3_cartan" / f"h_{h_tag}"
                common = ["--family", family, "--metric", metric, "--h-param", h_tag]
                compute = [
                    python, "-u", str(root / "src" / "common" / "optimization_path" / "optimization_path_compute.py"),
                    *common, "--device", args.device, "--chunk-size", str(args.chunk_size),
                    "--checkpoint-every", str(args.checkpoint_every),
                ]
                plot = [
                    python, "-u", str(root / "src" / "common" / "optimization_path" / "plot_optimization_path_rank.py"),
                    *common, "--repo-root", str(root),
                ]
                output = base / "figures" / metric
                if metric == "qfim":
                    output /= "rank"
                output /= "optimization_path"
                suffix = "_keep0123" if metric == "qfim" else ""
                stems = (
                    f"{metric}_rank_optimization_path_by_layer{suffix}",
                    f"{metric}_rank_mean_sem_min_max_optimization_path_by_layer{suffix}",
                )
                outputs = [str(output / (stem + extension)) for stem in stems for extension in (".pdf", ".npz")]
                jobs.append({
                    "id": f"{family}/h_{h_tag}/{metric}", "family": family, "h_param": h,
                    "metric": metric, "compute_command": compute, "plot_command": plot,
                    "canonical_spectra": None,
                    "expected_outputs": outputs,
                    "log_name": f"{family}_h_{h_tag}_{metric}.log",
                })
    return jobs


def run_command(command: list[str], log_path: Path, *, cwd: Path) -> int:
    """Run one child synchronously, mirroring its output to a durable log."""
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as log:
        log.write(f"\n[{_now()}] argv: {json.dumps(command, ensure_ascii=False)}\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=environment,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return int(process.wait())
        except BaseException:
            # Do not leave the directly launched child running after the
            # orchestrator is interrupted. Saved scientific checkpoints remain.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()


def run_pipeline(args, *, root: Path = PROJECT_ROOT, runner=None) -> dict:
    """Run each complete metric case in order; fail before plotting missing data."""
    runner = run_command if runner is None else runner
    status_dir = args.status_dir.resolve()
    status_path = status_dir / "optimization_path_rank_status.json"
    jobs = plan_jobs(args, root=root)
    prior_jobs = {}
    if status_path.is_file():
        with status_path.open(encoding="utf-8") as stream:
            previous = json.load(stream)
        prior_jobs = {job["id"]: job for job in previous.get("jobs", [])}
    status = {
        "schema_version": 1, "status": "running", "started_at": _now(),
        "updated_at": _now(), "pid": os.getpid(), "python": sys.executable,
        "coverage": "all saved layers, trials, and optimization checkpoints",
        "configuration": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "jobs": [],
    }
    for job in jobs:
        previous = prior_jobs.get(job["id"], {})
        status["jobs"].append({
            **job, "status": "pending", "stage": None,
            "attempts": int(previous.get("attempts", 0)),
            "previous_status": previous.get("status"),
            "log_path": str(status_dir / job["log_name"]),
        })

    def save():
        status["updated_at"] = _now()
        atomic_status(status_path, status)

    save()
    active = None
    try:
        for job in status["jobs"]:
            active = job
            job.update(status="running", started_at=_now(), attempts=job["attempts"] + 1)
            print(f"Starting {job['id']}; full saved-trial coverage; log: {job['log_path']}", flush=True)
            for stage in ("compute", "plot"):
                command = job[f"{stage}_command"]
                job["stage"] = stage
                save()
                code = runner(command, Path(job["log_path"]), cwd=root)
                job[f"{stage}_returncode"] = code
                save()
                if code != 0:
                    raise RuntimeError(f"{job['id']} {stage} failed with exit code {code}; see {job['log_path']}")
            missing = [path for path in job["expected_outputs"] if not Path(path).is_file() or Path(path).stat().st_size == 0]
            if missing:
                raise RuntimeError(f"Plot command did not save all expected outputs for {job['id']}: {missing}")
            job.update(status="complete", stage="complete", finished_at=_now())
            save()
            active = None
        status.update(status="complete", finished_at=_now())
        save()
        return status
    except BaseException as exc:
        state = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        status.update(status=state, error=str(exc) or type(exc).__name__, finished_at=_now())
        if active is not None:
            active.update(status=state, error=status["error"], finished_at=_now())
        save()
        raise


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        status = run_pipeline(args)
    except KeyboardInterrupt:
        print("Interrupted. Re-run the same command to resume saved checkpoints.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Completed {len(status['jobs'])} metric cases. Status: {args.status_dir / 'optimization_path_rank_status.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
