"""Run the benchmarks: python -m benchmarks [--tasks ...] [--data ...] (see --help).

Writes results.json and results.md to --out and prints the Markdown table. Exits with 1 when a
measurement failed (an exception, not a missing library).
"""

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import benchmarks.tasks  # noqa: F401 -- registers the tasks
from benchmarks.data import REAL, SYNTHETIC, load
from benchmarks.harness import TASKS, THREADS_ALL, measure

LIBS = [
    "raum",
    "numpy",
    "open3d",
    "open3d-cpu",
    "small_gicp",
    "kiss-matcher",
    "scipy",
    "scikit-learn",
    "torch",
]
TIMEOUT_S = 3600
HEADER = "| lib | threads | median ms | best ms | x raum | CPU/wall | peak MB | load | notes |"


def worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Run `spec` in a fresh process with its thread settings and return its result."""
    threads = str(spec["threads"])
    env = os.environ | {
        "RAYON_NUM_THREADS": threads,
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "PYTHONPATH": str(Path(__file__).parents[1]),
    }
    if spec["mode"] == "memory":
        # A fixed threshold returns every freed large block to the system, so earlier frees
        # cannot hide the peak; it would also change the timings, hence the separate run.
        env["MALLOC_MMAP_THRESHOLD_"] = "131072"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        cmd = [sys.executable, "-m", "benchmarks", "--worker", json.dumps(spec | {"out": str(out)})]
        try:
            p = subprocess.run(  # noqa: S603 -- our own interpreter and module
                cmd, env=env, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
            )
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {TIMEOUT_S} s"}
        if p.returncode != 0 or not out.exists():
            return {"error": (p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1]}
        return json.loads(out.read_text())


def run_worker(spec: dict[str, Any]) -> None:
    """Pin and size the threads first, then measure and write the result (worker side)."""
    if spec["threads"] < THREADS_ALL:
        # Open3D runs parts on TBB, which ignores OMP_NUM_THREADS but sizes itself to the CPUs
        # the process may use; pinning bounds every thread pool.
        os.sched_setaffinity(0, spec["cpus"])
    Path(spec["out"]).write_text(json.dumps(measure(spec)))


def row(spec: dict[str, Any]) -> dict[str, Any]:
    """Measure the time, then the memory of `spec` and return the table row."""
    r: dict[str, Any] = spec | {"load_1min": os.getloadavg()[0]}
    r |= worker(spec | {"mode": "time"})
    times = r.get("times_ms")
    if times is not None:
        r |= {"best_ms": min(times), "median_ms": statistics.median(times)}
        r |= worker(spec | {"mode": "memory"})
    outcome = r.get("median_ms", r.get("skipped") or r.get("error"))
    sys.stderr.write(
        f"{spec['task']} {spec['dataset']} {spec['lib']} {spec['threads']}: {outcome}\n"
    )
    return r


def fastest_cpus(n: int) -> list[int]:
    """Return the `n` CPUs with the highest maximum clock, the last of equals first.

    Rows with fewer threads than CPUs run there: on hybrid CPUs the last CPU is often an
    efficiency core.
    """

    def max_khz(cpu: int) -> int:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
        return int(path.read_text()) if path.exists() else 0

    return sorted(os.sched_getaffinity(0), key=lambda c: (max_khz(c), c), reverse=True)[:n]


def versions() -> dict[str, str]:
    """Return the installed versions of raum and the references."""
    found = {}
    for lib in LIBS:
        try:
            found[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def cpu_model() -> str:
    """Return the CPU model name from /proc/cpuinfo."""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def fmt(x: float | None, digits: int = 2) -> str:
    """Format a table cell: `x` with `digits` decimals, or blank."""
    return "" if x is None else f"{x:.{digits}f}"


def markdown(report: dict[str, Any]) -> str:
    """Render the results as Markdown, one table per task and dataset."""
    m = report["machine"]
    libs = ", ".join(f"{k} {v}" for k, v in m["versions"].items())
    lines = [
        f"{m['cpu']}, {m['threads_all']} threads, load {m['load_1min']:.1f} at start; {libs}.",
        (
            "Times in ms per operation, median and best of the timed runs; x raum is the median"
            " over raum's at the same thread count; peak is the extra resident memory of one"
            " cold run."
        ),
    ]
    rows = report["results"]
    groups = dict.fromkeys((r["task"], r["dataset"]) for r in rows)
    for task_name, dataset in groups:
        group = [r for r in rows if (r["task"], r["dataset"]) == (task_name, dataset)]
        points = next((r["points"] for r in group if "points" in r), None)
        lines += [
            "",
            f"#### {task_name} on {dataset}" + (f" ({points} points)" if points else ""),
            "",
            HEADER,
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        raum = {
            r["threads"]: r["median_ms"] for r in group if r["lib"] == "raum" and "median_ms" in r
        }
        for r in group:
            if "median_ms" not in r:
                note = r.get("skipped") or f"error: {r.get('error')}"
                lines.append(f"| {r['lib']} | {r['threads']} | | | | | | | {note} |")
                continue
            base = raum.get(r["threads"])
            ratio = r["median_ms"] / base if base else None
            notes = ", ".join(f"{k} {v:.4g}" for k, v in r["metrics"].items())
            lines.append(
                f"| {r['lib']} | {r['threads']} | {fmt(r['median_ms'])} | {fmt(r['best_ms'])} | "
                f"{fmt(ratio)} | {fmt(r['cpu_per_wall'], 1)} | {fmt(r.get('peak_mb'), 1)} | "
                f"{r['load_1min']:.1f} | {notes} |"
            )
    return "\n".join(lines) + "\n"


def parse() -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    p.add_argument("--tasks", default=",".join(TASKS), help="comma-separated, default all")
    p.add_argument(
        "--data",
        default="scan,scan_pair,scan_sequence,blobs",
        help=f"comma-separated; synthetic {', '.join(SYNTHETIC)}; downloaded {', '.join(REAL)}",
    )
    p.add_argument("--points", type=int, default=200_000, help="points of synthetic data")
    p.add_argument("--threads", default="1,all", help="comma-separated counts or 'all'")
    p.add_argument("--repeat", type=int, default=5, help="timed runs")
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before them")
    p.add_argument("--libs", default="", help="comma-separated, default all")
    p.add_argument("--out", type=Path, default=Path("target/bench"))
    p.add_argument("--worker", help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> int:
    """Run every selected measurement and write the report; 1 if any failed."""
    args = parse()
    if args.worker:
        run_worker(json.loads(args.worker))
        return 0
    threads = [THREADS_ALL if t == "all" else int(t) for t in args.threads.split(",")]
    libs = set(args.libs.split(",")) - {""}
    report: dict[str, Any] = {
        "machine": {
            "cpu": cpu_model(),
            "threads_all": THREADS_ALL,
            "load_1min": os.getloadavg()[0],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "versions": versions(),
            "commit": os.environ.get("GITHUB_SHA", ""),
        },
        "results": [],
    }
    for name in args.data.split(","):
        load(name, args.points)  # downloads and checks real data once, before any timing
    for task_name in args.tasks.split(","):
        t = TASKS[task_name]
        for dataset in args.data.split(","):
            d = load(dataset, args.points)
            if (
                (d.is_pair, d.is_scans) != (t.pair, t.scans)
                or (d.labels is not None) != t.labeled
            ):
                continue
            for lib in t.impls:
                if libs and lib not in libs:
                    continue
                for n in threads:
                    spec = {
                        "task": task_name,
                        "lib": lib,
                        "dataset": dataset,
                        "synthetic_points": args.points,
                        "threads": n,
                        "cpus": fastest_cpus(n),
                        "repeat": args.repeat,
                        "warmup": args.warmup,
                    }
                    report["results"].append(row(spec))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=1))
    table = markdown(report)
    (args.out / "results.md").write_text(table)
    sys.stdout.write(table)
    return int(any("error" in r for r in report["results"]))


if __name__ == "__main__":
    sys.exit(main())
