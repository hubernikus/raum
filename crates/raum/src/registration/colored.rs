// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D cpp/open3d/pipelines/registration/ColoredICP.cpp.
// Copyright (c) 2018-2026 www.open3d.org.

//! Colored ICP (Park, Zhou and Koltun 2017, "Colored Point Cloud Registration Revisited") as
//! `Open3D`'s `registration_colored_icp`: per correspondence the point-to-plane distance and the
//! intensity difference to the target's tangent-plane intensity model, weighted `λ` and `1 - λ`.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use super::{Row, count64, f64s};
use crate::spatial::KdTree;

/// The most neighbors a color gradient is fitted to, as `Open3D`.
const MAX_NEIGHBORS: usize = 30;

/// The intensity of a color, the mean of its channels, as `Open3D`.
pub(super) fn intensity(c: &[f32; 3]) -> f64 {
    (f64::from(c[0]) + f64::from(c[1]) + f64::from(c[2])) / 3.0
}

/// The intensity gradient of each point in its tangent plane: the least-squares fit of the
/// intensity differences to its at most 30 nearest neighbors within `radius` metres, with the
/// orthogonality to the normal as one more equation of weight `neighbors - 1`. Zero for points
/// with fewer than 4 neighbors (themselves included) or a singular fit.
pub(super) fn gradients(
    points: &[[f32; 3]],
    normals: &[[f32; 3]],
    colors: &[[f32; 3]],
    tree: &KdTree,
    radius: f32,
) -> Vec<Vector3<f64>> {
    points
        .par_iter()
        .enumerate()
        .map(|(k, p)| {
            let zero = Vector3::zeros();
            let Ok(found) = tree.hybrid(*p, radius, MAX_NEIGHBORS) else {
                return zero;
            };
            // A non-finite point finds nothing.
            if found.len() < 4 {
                return zero;
            }
            let (vt, it) = (f64s(p), intensity(&colors[k]));
            let mut ata = Matrix3::zeros();
            let mut atb = Vector3::zeros();
            // The first neighbor is the point itself, as `Open3D` assumes.
            for n in &found[1..] {
                let i = n.index as usize;
                let a = f64s(&points[i]) - vt;
                ata += a * a.transpose();
                atb += a * (intensity(&colors[i]) - it);
            }
            let c = f64s(&normals[k]) * count64(found.len() - 1);
            ata += c * c.transpose();
            ata.cholesky()
                .map(|ch| ch.solve(&atb))
                .filter(|g| g.iter().all(|v| v.is_finite()))
                .unwrap_or(zero)
        })
        .collect()
}

/// The geometric and photometric residual of a source point at `local` with the residual
/// `res` to a target point of normal `n`, intensity gradient `g` and intensity difference
/// `photometric` (target minus source), all in the source frame.
pub(super) fn rows(
    local: &Vector3<f64>,
    res: &Vector3<f64>,
    n: &Vector3<f64>,
    g: &Vector3<f64>,
    photometric: f64,
    lambda_geometric: f64,
) -> [Row; 2] {
    let (wg, wp) = (lambda_geometric.sqrt(), (1.0 - lambda_geometric).sqrt());
    // The intensity model is evaluated at the source point projected onto the tangent plane.
    let tangent = g - n * n.dot(g);
    [
        Row {
            lever: *local,
            a: n * wg,
            r: wg * n.dot(res),
        },
        Row {
            lever: *local,
            a: -tangent * wp,
            r: wp * (photometric - tangent.dot(res)),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_of_a_linear_ramp_on_a_plane() {
        // Intensity 2x + 3y on the plane z = 0: gradient (2, 3, 0) everywhere inside.
        let mut points = Vec::new();
        for i in 0..11_u8 {
            for j in 0..11_u8 {
                points.push([f32::from(i) * 0.1, f32::from(j) * 0.1, 0.0]);
            }
        }
        let colors: Vec<[f32; 3]> = points
            .iter()
            .map(|p| [2.0 * p[0] + 3.0 * p[1]; 3])
            .collect();
        let normals = vec![[0.0, 0.0, 1.0]; points.len()];
        let tree = KdTree::new(&points).unwrap();
        let g = gradients(&points, &normals, &colors, &tree, 0.25);
        assert!(
            (g[60] - Vector3::new(2.0, 3.0, 0.0)).norm() < 1e-5,
            "{}",
            g[60]
        );
        let lonely = gradients(&points[..3], &normals[..3], &colors, &tree, 0.05);
        assert_eq!(lonely[0], Vector3::zeros());
    }

    #[test]
    fn rows_vanish_at_the_optimum_and_weigh_by_lambda() {
        let (local, n) = (Vector3::new(0.3, 0.1, 0.0), Vector3::z());
        let g = Vector3::new(1.0, 0.0, 0.5);
        let [geo, photo] = rows(&local, &Vector3::zeros(), &n, &g, 0.0, 0.9);
        assert_eq!((geo.r, photo.r), (0.0, 0.0));
        // The normal part of the gradient is projected out of the photometric row.
        assert!((photo.a - Vector3::new(-0.1_f64.sqrt(), 0.0, 0.0)).norm() < 1e-12);
        let [geo, photo] = rows(&local, &Vector3::new(0.2, 0.0, 0.1), &n, &g, 0.4, 0.9);
        assert!((geo.r - 0.9_f64.sqrt() * 0.1).abs() < 1e-12);
        assert!((photo.r - 0.1_f64.sqrt() * (0.4 - 0.2)).abs() < 1e-12);
    }
}
