13th Gen Intel(R) Core(TM) i9-13900H, 20 threads, load 4.9 at start; raum 0.1.0, numpy 2.5.5, open3d-cpu 0.20.0, small_gicp 1.0.1, kiss-matcher 1.0.2, scipy 1.18.1, scikit-learn 1.10.0, torch 2.15.0+cpu.
Times in ms per operation, median and best of the timed runs; x raum is the median over raum's at the same thread count; peak is the extra resident memory of one cold run.

#### iss_keypoints on scan (200000 points)

| lib | threads | median ms | best ms | x raum | CPU/wall | peak MB | load | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| raum | 1 | 51201.47 | 51201.47 | 1.00 | 1.0 | 3.6 | 4.9 | keypoints 342 |
| open3d | 1 | 2864.01 | 2864.01 | 0.06 | 0.3 | 2.3 | 10.3 | keypoints 342 |

#### harris_keypoints on scan (200000 points)

| lib | threads | median ms | best ms | x raum | CPU/wall | peak MB | load | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| raum | 1 | 34719.09 | 34719.09 | 1.00 | 0.3 | 2.7 | 8.9 | keypoints 333 |

#### shot_matching on scan_pair (135747 points)

| lib | threads | median ms | best ms | x raum | CPU/wall | peak MB | load | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| raum | 1 | 179509.28 | 179509.28 | 1.00 | 0.4 | 1.4 | 14.9 | correspondences 65, inlier_ratio 0.01538 |
