"""The task registry, the measurement worker and the registration metrics.

Every measurement runs in a fresh worker process, so imports, thread pools, allocator caches
and the peak memory of one library never leak into another's numbers.
"""

import gc
import importlib
import os
import resource
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from benchmarks.data import Data, load, rotation, transform

THREADS_ALL = len(os.sched_getaffinity(0))


class Unavailable(Exception):  # noqa: N818 -- reads as "the implementation is unavailable"
    """A library or binding an implementation needs is not installed; the row is skipped."""


def need(module: str) -> Any:  # noqa: ANN401 -- the reference libraries are untyped
    """Import `module`, raising Unavailable when it is not installed."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise Unavailable(str(e)) from e


class Timed(NamedTuple):
    """The call to time, and an untimed reset run before each call (e.g. to drop normals)."""

    run: Callable[[], object]
    reset: Callable[[], object] | None = None


type Prepare = Callable[[Data, int], Timed]
"""Untimed setup of one library on a dataset with a thread count, returning the call to time."""
type Metrics = Callable[[Any, Data], dict[str, float]]


@dataclass
class Task:
    """A benchmark: one implementation per library, timed on every dataset of its kind.

    `calls` is how many operations one run performs; times are reported per operation.
    `runs`, when set, replaces the number of timed runs asked for on the command line.
    `metrics` turns the result of the last timed run into reported numbers.
    `pair` and `scans` select the datasets: registration pairs, sequences of scans, or clouds.
    `labeled` tasks run only on datasets with ground-truth labels, the others only without.
    """

    name: str
    pair: bool = False
    calls: int = 1
    metrics: Metrics | None = None
    runs: int | None = None
    impls: dict[str, Prepare] = field(default_factory=dict)
    scans: bool = False
    labeled: bool = False

    def impl(self, lib: str) -> Callable[[Prepare], Prepare]:
        """Register the decorated function as the implementation of `lib`."""

        def register(prepare: Prepare) -> Prepare:
            self.impls[lib] = prepare
            return prepare

        return register


TASKS: dict[str, Task] = {}


def task(  # noqa: PLR0913 -- keyword-only, one per Task field
    name: str,
    *,
    pair: bool = False,
    calls: int = 1,
    metrics: Metrics | None = None,
    scans: bool = False,
    labeled: bool = False,
) -> Task:
    """Create a task and add it to TASKS."""
    TASKS[name] = t = Task(name, pair, calls, metrics, scans=scans, labeled=labeled)
    return t


# Registration: every library solves the same trials, each from the ground truth perturbed by
# INIT_ROT_DEG about a random axis and INIT_TRANS of the bounding-box diagonal in a random
# direction; a trial succeeds within SUCCESS_ROT_DEG and SUCCESS_TRANS of the diagonal.
TRIALS = 10
INIT_ROT_DEG = 5.0
INIT_TRANS = 0.02
SUCCESS_ROT_DEG = 1.0
SUCCESS_TRANS = 0.005

type Solve = Callable[[NDArray[np.float64]], NDArray[np.float64]]
"""Registers the pair from a 4x4 initial T_target_source and returns the estimated one."""


def initial_guesses(d: Data) -> list[NDArray[np.float64]]:
    """Return the TRIALS initial guesses of a pair, the same for every library."""
    if d.t_target_source is None:
        msg = f"{d.name} is not a registration pair"
        raise ValueError(msg)
    rng = np.random.default_rng(1)
    guesses = []
    for _ in range(TRIALS):
        offset = np.eye(4)
        offset[:3, :3] = rotation(rng.normal(size=3), INIT_ROT_DEG)
        direction = rng.normal(size=3)
        offset[:3, 3] = direction / np.linalg.norm(direction) * INIT_TRANS * d.diagonal_m
        guesses.append(offset @ d.t_target_source)
    return guesses


def registration_errors(estimate: NDArray[np.float64], d: Data) -> tuple[float, float, float]:
    """Rotation error (degrees), translation error and RMSE (metres) against the ground truth.

    The RMSE is over the source points, between their positions under the estimate and under
    the ground truth, so it needs no correspondences and is fair to partial overlaps.
    """
    gt = d.t_target_source
    if gt is None:
        msg = f"{d.name} is not a registration pair"
        raise ValueError(msg)
    cos = (np.trace(estimate[:3, :3].T @ gt[:3, :3]) - 1) / 2
    rot_deg = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    trans_m = float(np.linalg.norm(estimate[:3, 3] - gt[:3, 3]))
    diff = transform(estimate, d.points).astype(np.float64) - transform(gt, d.points)
    return rot_deg, trans_m, float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))


def registration_metrics(estimates: list[NDArray[np.float64]], d: Data) -> dict[str, float]:
    """Medians of the trial errors and the fraction of successful trials."""
    errors = np.array([registration_errors(e, d) for e in estimates])
    rot, trans, rmse = np.median(errors, axis=0)
    ok = (errors[:, 0] < SUCCESS_ROT_DEG) & (errors[:, 1] < SUCCESS_TRANS * d.diagonal_m)
    return {
        "rot_err_deg": float(rot),
        "trans_err_m": float(trans),
        "rmse_m": float(rmse),
        "success_rate": float(ok.mean()),
    }


class Registration(Task):
    """A registration task: `solver` implementations, reporting `registration_metrics`."""

    def solver(self, lib: str) -> Callable[[Callable[[Data, int], Solve]], Prepare]:
        """Register the decorated setup, which returns the timed Solve, for `lib`."""

        def register(setup: Callable[[Data, int], Solve]) -> Prepare:
            def prepare(d: Data, threads: int) -> Timed:
                solve, guesses = setup(d, threads), initial_guesses(d)
                return Timed(lambda: [solve(g) for g in guesses])

            self.impls[lib] = prepare
            return prepare

        return register


def registration(name: str) -> Registration:
    """Create a registration task and add it to TASKS."""
    # The trials already give TRIALS timings, so one timed run of them is enough.
    TASKS[name] = t = Registration(
        name, pair=True, calls=TRIALS, metrics=registration_metrics, runs=1
    )
    return t


def _status_kb(key: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    msg = f"no {key} in /proc/self/status"
    raise OSError(msg)


def measure(spec: dict[str, Any]) -> dict[str, Any]:
    """Run one measurement in this (fresh) process, as the runner's worker.

    Mode "time": warm-up runs, then `repeat` timed runs, metrics of the last result and the CPU
    time over the wall time of the timed runs. Mode "memory": one cold run, reporting the peak
    resident memory above the resident memory after setup. The peak is read from VmHWM, reset
    through /proc/self/clear_refs; `getrusage` cannot be reset and a vfork-spawned child
    inherits its parent's peak in it.
    """
    t = TASKS[spec["task"]]
    d = load(spec["dataset"], spec["synthetic_points"])
    try:
        timed = t.impls[spec["lib"]](d, spec["threads"])
    except Unavailable as e:
        return {"skipped": str(e)}
    result: dict[str, Any] = {"points": len(d.points)}
    if spec["mode"] == "memory":
        if timed.reset:
            timed.reset()
        gc.collect()
        Path("/proc/self/clear_refs").write_text("5")
        base = _status_kb("VmRSS")
        timed.run()
        result["peak_mb"] = (_status_kb("VmHWM") - base) / 1024
        return result
    for _ in range(spec["warmup"]):
        if timed.reset:
            timed.reset()
        timed.run()
    times, cpu, out = [], 0.0, None
    gc.collect()
    gc.disable()
    for _ in range(t.runs or spec["repeat"]):
        if timed.reset:
            timed.reset()
        out = None
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        out = timed.run()
        times.append((time.perf_counter() - t0) / t.calls)
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        cpu += r1.ru_utime - r0.ru_utime + r1.ru_stime - r0.ru_stime
    gc.enable()
    result |= {
        "times_ms": [s * 1e3 for s in times],
        "cpu_per_wall": cpu / (sum(times) * t.calls),
        "metrics": t.metrics(out, d) if t.metrics else {},
    }
    return result
