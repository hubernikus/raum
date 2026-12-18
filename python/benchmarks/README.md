# Benchmarks

raum against its reference libraries (Open3D, small_gicp, KISS-Matcher, scipy, scikit-learn) on the same data, in the bench image that `./dev.sh` uses (in the slim `dev` image the reference rows skip).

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
  Only the alignment is timed, one run of the 10 trials after the warm-up; normals and covariances are built in setup, and so is small_gicp's target tree or voxel map (raum and Open3D build theirs inside the call).
  Reported: median rotation error (degrees), translation error and RMSE (metres, of the source points under the estimate against under the ground truth), and the success rate (rotation below 1 degree and translation below 0.5 % of the diagonal).
  Convergence criteria are each library's defaults, with at most 30 iterations.

## Tasks

Every library gets the same points and parameters; `k = 20` neighbours for features, `voxel` is the dataset's resolution, `corr = 4 voxel` the correspondence distance.

| task | libraries | parameters and unavoidable differences |
|---|---|---|
| `kdtree_build`, `knn1`, `knn10` | raum, scipy, Open3D, small_gicp | float32 points; small_gicp gets them as float64 |
| `radius` | raum, scipy, Open3D | median distance to the 30th neighbour, results sorted by distance |
| `normals`, `covariances` | raum, Open3D, small_gicp (normals) | `k`; small_gicp's tree build is timed |
| `covariances_gicp` | raum, small_gicp | `k`, plane model with epsilon 1e-3 |
| `voxel_downsample` | raum, Open3D, small_gicp | `voxel`; Open3D's grid starts at the minimum bound, raum's and small_gicp's at the origin, so its point count differs |
| `statistical_outliers` | raum, Open3D | `k`, 2 standard deviations |
| `ply_*`, `pcd_*` | raum, Open3D | binary positions; Open3D writes PLY as float64 |
| `las_*`, `laz_*` | raum, laspy (lazrs) | positions; raum writes a power-of-two scale per axis, laspy 0.1 mm |
| `e57_read` | raum, pye57 | positions of one scan written by pye57 |
| `icp_point` | raum, Open3D, small_gicp | `corr`; raum Gauss-Newton, Open3D closed form (SVD), small_gicp Levenberg-Marquardt |
| `icp_plane` | raum, Open3D, small_gicp | `corr`, target normals from `k`; raum and Open3D minimise the point-to-plane distance, small_gicp an element-wise product (see `raum.registration`); optimizers as `icp_point` but Open3D Gauss-Newton |
| `gicp` | raum, Open3D, small_gicp | `corr`, covariances from `k` with epsilon 1e-3; raum and Open3D Gauss-Newton, small_gicp Levenberg-Marquardt |
| `vgicp` | raum, small_gicp | as `gicp`, voxel map of side `corr`, the source point's voxel only |
| `ransac_o50`, `ransac_o90` | raum, Open3D | RANSAC on given correspondences with 50 or 90 % outliers (see below); edge checker 0.9, inliers and distance checker 1.5 `voxel`, 100000 iterations, confidence 0.999 |
| `robust_o50`, `robust_o90`, `robust_o99` | raum, KISS-Matcher | `prune_and_solve` on the same kind of correspondences: maximum-core pruning at 1 `voxel`, GNC-TLS solvers at 0.75 `voxel` |
| `icp_symmetric` | raum, Open3D | `corr`, normals of both clouds from `k`; both minimize the symmetric objective, raum Gauss-Newton about the pair midpoints, Open3D its half-angle linearization |
| `icp_colored` | raum, Open3D | `corr`, target normals from `k`, voxel means of the colors, `lambda_geometric` 0.968; only pairs with colors (`scan_pair`) |
| `ndt` | raum, Open3D | voxel side `corr`, the 7 voxels around the point; raum the best voxel within `corr` with a Cauchy kernel of scale 2 on the Mahalanobis distance (its documented advice; without it, 1 % outliers pull plain least squares off), Open3D the sum of those within a squared Mahalanobis distance of 9, on a grid shifted by half a voxel (see `raum.registration`) |
| `fpfh` | raum, Open3D | voxel centroids with raum's normals from `k`, hybrid search of at most 100 neighbors within 5 `voxel`; raum counts points at exactly the radius, Open3D does not |
| `feature_matching` | raum, KISS-Matcher | Faster-PFH of both voxel-centroid clouds (normals within 3 `voxel`, histograms within 5) and mutual matching with KISS-Matcher's ratio test; KISS-Matcher's `match` also prunes the matches (ROBIN) inside the timed call. Datasets with voxels below 5 mm are scaled by 10 for both, as KISS-Matcher refuses them. Reported: correspondences and the fraction within 2 voxels under the ground truth |
| `iss_keypoints` | raum, Open3D | ISS keypoints of the voxel centroids with salient and non-max radii of 6 and 4 `voxel` (Open3D's factors of the resolution); raum counts points at exactly a radius, Open3D does not |
| `harris_keypoints` | raum | Harris 3D keypoints of the voxel centroids within 4 `voxel`, threshold 1e-4, normals from `k` built in setup; no Python package has PCL's `HarrisKeypoint3D` |
| `shot_matching` | raum | ISS keypoints and SHOT signatures within 10 `voxel` of both voxel-centroid clouds (normals from `k` built in setup) and mutual matching; no Python package has PCL's SHOT. Reported as `feature_matching` |
| `euclidean_clusters` | raum, scipy, Open3D, scikit-learn | tolerance half the median distance to the 30th neighbor; scipy: connected components of `query_pairs`, the exact reference (ARI reported against it); Open3D `cluster_dbscan` and scikit-learn `DBSCAN` with one minimum point, the same partition |
| `region_growing` | raum | PCL's settings with 10 degrees and at least 100 points per region, normals from `k` built in setup; no Python package has PCL's region growing; on `scan` the ARI against the room's faces (points within 5 cm of one) |
| `sac_plane`, `sac_sphere`, `sac_cylinder`, `sac_cone`, `sac_torus` | raum, Open3D (plane), pyransac3d (plane, sphere, cylinder) | a synthetic primitive with as many points as the dataset (the dataset sets only the count), 2 mm noise, 25 % outliers; inlier distance 1 cm, at most 1000 hypotheses; raum estimates normals from `k` in setup; reported: parameter errors against the truth and inlier F1. Open3D and raum stop early at probability 0.99999999, pyransac3d runs all hypotheses in Python on one thread and fits cylinders to 3 points without normals |
| `octree_build` | raum, raum_kdtree, Open3D, scipy | raum's octree with 32 points per leaf and depth at most 16 against raum's kd-tree, scipy's `cKDTree` and Open3D's `Octree` of depth 8 (`convert_from_point_cloud`), which splits every occupied cell to that depth |
| `octree_knn10`, `octree_radius` | raum, raum_kdtree, scipy | the queries of `knn10` and `radius` through raum's octree; Open3D's `Octree` has no neighbor search; `octree_knn10` reports the fraction of points whose 10 neighbors equal scipy's, in order |
| `dbscan` | raum, scikit-learn | `eps = 0.3 m`, `min_samples = 10`; scikit-learn gets float64 points |
| `hdbscan` | raum, scikit-learn | `min_cluster_size = 20`; scikit-learn's minimum spanning tree (Prim's) is quadratic, raum's (Borůvka on the kd-tree) is not |
| `kmeans` | raum, scikit-learn | 8 clusters, each library's own k-means++ with seed 0, one run; the seeds differ, so do the results |
| `optics` | raum, scikit-learn | `min_samples = 10`, xi extraction; scikit-learn computes the distances from every visited point to all others (quadratic at the default infinite `max_eps`), raum keeps the nearest unvisited point per visited one in a heap |
| `mean_shift` | raum, scikit-learn | bandwidth 0.8 m, bin seeding |
| `gaussian_mixture` | raum, scikit-learn | 8 full-covariance components, each library's own k-means start with seed 0; the seeds differ, so do the results |
| `supervoxels` | raum | VCCS with voxels of side `voxel` and seeds of side `5 voxel`, PCL's importances, normals estimated inside the call; no Python package has PCL's supervoxels; on `scan` the undersegmentation error (Neubert and Protzel) and the boundary recall within `voxel` against the room's faces |

The clustering tasks run only on datasets with ground-truth labels (`blobs`), the others only on datasets without.
They report the adjusted Rand index to the ground truth (`ari_truth`) and to scikit-learn's labels with the same parameters (`ari_sklearn`), the number of clusters and the noise fraction; `kmeans` also its inertia, `gaussian_mixture` its mean log-likelihood.

Registration stops after 30 iterations or at each library's default criteria: small_gicp when a step rotates at most 0.1 degree and translates at most 1 mm, Open3D when fitness and inlier RMSE change by less than 1e-6, raum at the first of both.
On the benchmark pairs raum stops where small_gicp's criterion alone would, while Open3D's criterion alone takes raum up to 60 % more iterations (point-to-point on kitchen_pair: 9 of 10 successes instead of 7), so raum against Open3D compares fewer iterations.
raum takes the initial guess as float32.

Global registration gets no initial guess.
Each of the 10 trials draws 1000 correspondences between the voxel centroids of the pair:
the inliers pair a source centroid with the nearest target centroid under the ground truth (within one voxel), the outliers are random pairs.
Every library gets the same correspondences; only the solve is timed, with no refinement afterwards, and the metrics and success criterion are those of the local registration.

## Data

Synthetic data is generated on the fly (`--points`, default 200000): `sphere`, `plane`, `scan` (a 10 x 8 x 3 m room with a ball, 1 cm noise, 1 % outliers, 0.1 m voxels) and `scan_pair` (two samplings of it overlapping in 4 m, 10 degrees apart, colored by a smooth texture painted on the room).
`blobs` (at most 20 000 points, since scikit-learn's HDBSCAN and OPTICS are quadratic) holds 8 Gaussian blobs 0.1 to 0.5 m wide and 5 % uniform noise, with ground-truth labels.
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
