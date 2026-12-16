"""Self-checks of the benchmark harness in python/benchmarks."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import benchmarks.tasks  # noqa: F401 -- registers the tasks
from benchmarks import data
from benchmarks.harness import (
    INIT_ROT_DEG,
    TASKS,
    Timed,
    initial_guesses,
    measure,
    registration_errors,
    registration_metrics,
    task,
)

PYTHON_DIR = Path(__file__).parents[1]


def test_registration_errors() -> None:
    """The ground truth has no error; a known offset has its angle, shift and RMSE."""
    d = data.scan_pair(2000)
    assert d.t_target_source is not None
    assert registration_errors(d.t_target_source, d) == pytest.approx((0, 0, 0), abs=1e-5)
    shift = np.eye(4)
    shift[:3, :3] = data.rotation(np.array([0.0, 0.0, 1.0]), 3.0)
    rot, _, _ = registration_errors(shift @ d.t_target_source, d)
    assert rot == pytest.approx(3.0, abs=1e-4)
    moved = d.t_target_source.copy()
    moved[:3, 3] += [0.3, 0.0, 0.4]
    assert registration_errors(moved, d) == pytest.approx((0, 0.5, 0.5), abs=1e-5)
    guesses = initial_guesses(d)
    assert [registration_errors(g, d)[0] for g in guesses] == pytest.approx(
        [INIT_ROT_DEG] * len(guesses), abs=1e-4
    )
    metrics = registration_metrics([d.t_target_source, guesses[0]], d)
    assert metrics["success_rate"] == 0.5  # noqa: PLR2004 -- one of two


def test_fetch_rejects_a_wrong_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached file whose sha256 differs from the pin is refused and set aside."""
    monkeypatch.setattr(data, "CACHE", tmp_path)
    d = data.Download("https://example.invalid/cloud.ply", "0" * 64)
    path = tmp_path / "downloads" / d.sha256[:16] / "cloud.ply"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="sha256"):
        data.fetch(d)
    assert not path.exists()
    assert path.with_suffix(".bad").exists()


def test_peak_memory() -> None:
    """The memory mode sees a 200 MB allocation of native code above the setup's memory."""
    t = task("test_allocate")
    t.impl("numpy")(lambda _d, _threads: Timed(lambda: np.ones(25_000_000)))
    try:
        spec = {"task": t.name, "lib": "numpy", "dataset": "sphere", "synthetic_points": 100}
        spec["threads"] = 1
        peak = measure(spec | {"mode": "memory"})["peak_mb"]
        timing = measure(spec | {"mode": "time", "repeat": 2, "warmup": 0})
    finally:
        del TASKS[t.name]
    assert 170 < peak < 230  # noqa: PLR2004 -- 25M float64 are 191 MiB
    assert len(timing["times_ms"]) == 2  # noqa: PLR2004 -- two runs


def test_runs_every_task(tmp_path: Path) -> None:
    """Every task runs every library on tiny synthetic data, none skipped."""
    for lib in ("open3d", "small_gicp", "scipy"):
        pytest.importorskip(lib, reason="the reference libraries are in the bench image only")
    out = tmp_path / "bench"
    cmd = [sys.executable, "-m", "benchmarks", "--points", "3000", "--repeat", "1"]
    cmd += ["--warmup", "0", "--threads", "1", "--out", str(out)]
    subprocess.run(cmd, cwd=PYTHON_DIR, check=True, capture_output=True)  # noqa: S603 -- fixed arguments
    rows = json.loads((out / "results.json").read_text())["results"]
    assert {r["task"] for r in rows} == set(TASKS)
    for r in rows:
        assert "median_ms" in r, r


def test_rigid_projects_onto_a_rotation() -> None:
    """A rotation off by 1e-4 becomes orthonormal; a rigid transform stays as it is."""
    t = np.eye(4)
    t[:3, :3] = data.rotation(np.array([1.0, 2.0, 3.0]), 40.0)
    t[:3, 3] = [1.0, -2.0, 3.0]
    assert data.rigid(t) == pytest.approx(t, abs=1e-12)
    off = t.copy()
    off[:3, :3] += 1e-4 * np.arange(9).reshape(3, 3)
    r = data.rigid(off)
    assert r[:3, :3].T @ r[:3, :3] == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(r[:3, :3]) == pytest.approx(1.0)
    # The nearest rotation R of M is M's polar factor, so R^T M is symmetric.
    rtm = r[:3, :3].T @ off[:3, :3]
    assert rtm == pytest.approx(rtm.T, abs=1e-12)
    assert r[:3, :3] == pytest.approx(t[:3, :3], abs=1e-3)
    assert r[:3, 3] == pytest.approx(t[:3, 3])
