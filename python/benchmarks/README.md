# Benchmarks

raum against its reference libraries (Open3D, small_gicp, scipy) on the same data, in the bench image that `./dev.sh` uses (in the slim `dev` image the reference rows skip).

## Run

```sh
./dev.sh make bench                                     # synthetic data, every task
./dev.sh make bench BENCH_ARGS="--data bunny,dragon,bunny_pair"
./dev.sh make bench BENCH_ARGS="--tasks knn10,normals --threads 1,4 --repeat 9"
```

`make bench` builds raum in release mode and runs `python -m benchmarks`, which writes `target/bench/results.json` and `target/bench/results.md` and prints the table.
`python -m benchmarks --help` lists the options, tasks and datasets.
It exits with 1 when a measurement raised; a library or binding that is not installed only skips its row.

## What is measured

- Every measurement (task, library, dataset, thread count) runs in a fresh process, twice:
  - timing: setup, warm-up runs, then the timed runs; the table shows the median and the best, per operation;
  - memory: setup, then one cold run; peak MB is the resident memory above that after setup (VmHWM, reset through `/proc/self/clear_refs`), with glibc's mmap threshold fixed so freed blocks cannot hide the peak.
- Threads: `RAYON_NUM_THREADS`, `OMP_NUM_THREADS` and the BLAS variables are set per process, and libraries with a thread argument get it.
  Rows with fewer threads than CPUs are also pinned to that many CPUs, the fastest by maximum clock (performance cores on hybrid CPUs), because Open3D runs parts on TBB, which ignores `OMP_NUM_THREADS`.
  CPU/wall is the CPU time over the wall time of the timed runs, about 1 when a run used one core.
- The 1-minute load average is recorded with every row; compare only numbers taken at a similar load.
- Inputs are converted to each library's types during setup, so conversions are not timed.
  Each library searches with its own kd-tree: where raum and Open3D build one inside the call, small_gicp's build is timed too.
- Registration: every library gets the same voxel centroids of the pair and solves the same 10 trials, each starting from the ground truth perturbed by 5 degrees and 2 % of the bounding-box diagonal.
  Only the alignment is timed, one run of the 10 trials after the warm-up; trees, normals and covariances are built in setup.
  Reported: median rotation error (degrees), translation error and RMSE (metres, of the source points under the estimate against under the ground truth), and the success rate (rotation below 1 degree and translation below 0.5 % of the diagonal).
  Convergence criteria are each library's defaults, with at most 30 iterations.

## Data

Synthetic data is generated on the fly (`--points`, default 200000): `sphere`, `plane`, `scan` (a 10 x 8 x 3 m room with a ball, 1 cm noise, 1 % outliers, 0.1 m voxels) and `scan_pair` (two samplings of it overlapping in 4 m, 10 degrees apart).
CI uses only these.

Real data is downloaded on first use into `RAUM_BENCH_CACHE` (default `~/.cache/raum-bench`, which `dev.sh` mounts), checked against pinned sha256 sums and converted to `.npz`.
A file with another checksum is renamed to `.bad` and the run stops.
Nothing is ever stored in the repository.

| dataset | source | licence |
|---|---|---|
| `bunny`, `bunny_pair` (scans bun045 to bun000, poses from bun.conf) | [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) | research use, acknowledge the Stanford Computer Graphics Laboratory; no commercial use |
| `dragon` | Stanford 3D Scanning Repository | as `bunny` |
| `lidar_pair` | [small_gicp](https://github.com/koide3/small_gicp) test data at a pinned commit, with its ground truth | MIT |
| `kitchen_pair` (fragments 1 to 0 of 7-scenes-redkitchen, pose from gt.log) | [3DMatch](https://3dmatch.cs.princeton.edu/) | 7-Scenes: non-commercial use only |

KITTI needs a registered account to download, so it is not fetched on demand.

## Add a task

Add it to `tasks.py`: create the task, then one setup per library that returns the call to time.

```python
smooth = task("smooth", metrics=count)  # metrics: optional, from the last result


@smooth.impl("raum")
def _smooth_raum(d: Data, threads: int) -> Timed:
    cloud = raum_module().PointCloud(d.points)  # setup, untimed
    return Timed(lambda: cloud.smooth(0.1))  # Timed(run, reset) to undo state between runs
```

Use `need("module")` for imports, so a missing library skips the row instead of failing.
A registration task needs only a solver per library: a setup that returns `solve(init) -> T_target_source` (4x4 arrays); the harness supplies the trials and the metrics.

```python
@gicp.solver("raum")
def _gicp_raum(d: Data, threads: int) -> Solve:
    source, target, max_correspondence_m = downsampled(d)
    reg = raum_module().registration.Gicp(target, max_correspondence_m)  # setup, untimed
    return lambda init: reg.align(source, init)
```
