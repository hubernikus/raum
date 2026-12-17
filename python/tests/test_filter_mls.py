"""Tests of raum.filter.moving_least_squares against a transcription of PCL's mls.hpp.

PCL has no Python wheel, so `pcl_mls` transcribes `MLSResult::computeMLSSurface`,
`projectQueryPoint`, `projectPointOrthogonalToPolynomialSurface` and
`projectPointSimpleToPolynomialSurface` (upsampling SAMPLE_LOCAL_PLANE) of PCL 1.14.1
line by line in float64 numpy.
"""

from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

import raum
from raum import filter as flt

F64 = NDArray[np.float64]
Projection = Literal["plane", "simple", "orthogonal"]


def unit_orthogonal(n: F64) -> F64:
    """Eigen's `unitOrthogonal` of a 3-vector."""
    if not (abs(n[0]) <= abs(n[2]) * 1e-12 and abs(n[1]) <= abs(n[2]) * 1e-12):
        return np.array([-n[1], n[0], 0.0]) / np.hypot(n[0], n[1])
    return np.array([0.0, -n[2], n[1]]) / np.hypot(n[1], n[2])


def terms(order: int, u: float, v: float) -> F64:
    """Return the polynomial terms in PCL's order: u powers outer, v powers inner."""
    return np.array([u**ui * v**vi for ui in range(order + 1) for vi in range(order + 1 - ui)])


def derivatives(c: F64, order: int, u: float, v: float) -> tuple[float, ...]:
    """PCL's `getPolynomialPartialDerivative`: z, z_u, z_v, z_uu, z_vv, z_uv."""
    z = z_u = z_v = z_uu = z_vv = z_uv = 0.0
    j = 0
    for ui in range(order + 1):
        for vi in range(order + 1 - ui):
            z += u**ui * v**vi * c[j]
            if ui >= 1:
                z_u += c[j] * ui * u ** (ui - 1) * v**vi
            if vi >= 1:
                z_v += c[j] * vi * u**ui * v ** (vi - 1)
            if ui >= 1 and vi >= 1:
                z_uv += c[j] * ui * u ** (ui - 1) * vi * v ** (vi - 1)
            if ui >= 2:  # noqa: PLR2004 -- second derivative
                z_uu += c[j] * ui * (ui - 1) * u ** (ui - 2) * v**vi
            if vi >= 2:  # noqa: PLR2004 -- second derivative
                z_vv += c[j] * vi * (vi - 1) * u**ui * v ** (vi - 2)
            j += 1
    return float(z), float(z_u), float(z_v), float(z_uu), float(z_vv), float(z_uv)


def pcl_mls(  # noqa: C901, PLR0912, PLR0915 -- a line-by-line transcription
    points: NDArray[np.float32],
    radius: float,
    order: int,
    method: str,
    grid: tuple[float, float] | None = None,
) -> tuple[F64, F64]:
    """PCL's MovingLeastSquares: projected points and normals.

    Upsampling NONE, or SAMPLE_LOCAL_PLANE with `grid` as (radius, step).
    """
    p64 = points.astype(np.float64)
    count = (order + 1) * (order + 2) // 2
    out_p, out_n = [], []
    for q in p64:
        nb = p64[np.sum((p64 - q) ** 2, axis=1) <= np.float32(radius) ** 2]
        if len(nb) < 3:  # noqa: PLR2004 -- PCL's minimum
            continue
        centroid = nb.mean(axis=0)
        w_eig, v_eig = np.linalg.eigh((nb - centroid).T @ (nb - centroid))
        normal = v_eig[:, 0]
        mean = q - (q - centroid) @ normal * normal
        v_axis = unit_orthogonal(normal)
        u_axis = np.cross(normal, v_axis)
        c = None
        if order > 1 and len(nb) >= count:
            d = nb - mean
            weight = np.exp(-np.sum(d * d, axis=1) / radius**2)
            mat = np.array(
                [terms(order, a, b) for a, b in zip(d @ u_axis, d @ v_axis, strict=True)]
            )
            c = np.linalg.solve((mat.T * weight) @ mat, (mat.T * weight) @ (d @ normal))
        if grid is not None:
            # float32 loop variables, as PCL's.
            r, step = np.float32(grid[0]), np.float32(grid[1])
            u = -r
            while u <= r:
                v = -r
                while v <= r:
                    if np.float64(u * u + v * v) < np.float64(r) ** 2:
                        # projectPointSimpleToPolynomialSurface
                        uu, vv, w, n = float(u), float(v), 0.0, normal
                        if c is not None:
                            w, z_u, z_v, *_ = derivatives(c, order, uu, vv)
                            n = normal - (z_u * u_axis + z_v * v_axis)
                            n = n / np.linalg.norm(n)
                        out_p.append(mean + uu * u_axis + vv * v_axis + w * normal)
                        out_n.append(n)
                    v = np.float32(v + step)
                u = np.float32(u + step)
        elif c is None or method == "plane":
            out_p.append(mean)
            out_n.append(normal)
        elif method == "simple":
            out_p.append(mean + c[0] * normal)
            n = normal - c[order + 1] * u_axis - c[1] * v_axis
            out_n.append(n / np.linalg.norm(n))
        else:
            d = q - mean
            u, v, w = d @ u_axis, d @ v_axis, d @ normal
            gu, gv = u, v
            der = derivatives(c, order, gu, gv)
            gw = der[0]
            dist1 = abs(gw - w)
            while True:
                _, z_u, z_v, z_uu, z_vv, z_uv = der
                e1 = (gu - u) + z_u * gw - z_u * w
                e2 = (gv - v) + z_v * gw - z_v * w
                jac = np.array(
                    [
                        [1 + z_uu * gw + z_u * z_u - z_uu * w, z_uv * gw + z_u * z_v - z_uv * w],
                        [z_uv * gw + z_v * z_u - z_uv * w, 1 + z_vv * gw + z_v * z_v - z_vv * w],
                    ]
                )
                update = np.linalg.inv(jac) @ [e1, e2]
                gu, gv = gu - update[0], gv - update[1]
                der = derivatives(c, order, gu, gv)
                gw = der[0]
                dist2 = np.sqrt((gu - u) ** 2 + (gv - v) ** 2 + (gw - w) ** 2)
                if not (np.hypot(e1, e2) > 1e-8 and dist2 < dist1):  # noqa: PLR2004 -- PCL's
                    break
            if dist2 > dist1:
                gu, gv = u, v
                der = derivatives(c, order, u, v)
                gw = der[0]
            out_p.append(mean + gu * u_axis + gv * v_axis + gw * normal)
            n = normal - der[1] * u_axis - der[2] * v_axis
            out_n.append(n / np.linalg.norm(n))
        del w_eig
    return np.array(out_p), np.array(out_n)


def noisy_sphere(n: int, noise_m: float, seed: int = 0) -> NDArray[np.float32]:
    """`n` points on the unit sphere moved radially by Gaussian noise of `noise_m`."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (v * (1 + rng.normal(0, noise_m, (n, 1)))).astype(np.float32)


def sphere_rms(points: NDArray[np.float32]) -> float:
    """Return the RMS distance of `points` to the unit sphere."""
    return float(np.sqrt(np.mean((np.linalg.norm(points.astype(np.float64), axis=1) - 1) ** 2)))


@pytest.mark.parametrize("method", ["plane", "simple", "orthogonal"])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_matches_the_pcl_transcription(method: Projection, order: int) -> None:
    """Points within float32 rounding of PCL's, normals equal up to sign."""
    pts = noisy_sphere(600, 0.01)
    out, idx = flt.moving_least_squares(raum.PointCloud(pts), 0.3, order=order, projection=method)
    ref_p, ref_n = pcl_mls(pts, 0.3, order, method)
    np.testing.assert_array_equal(idx, np.arange(600))
    np.testing.assert_allclose(out.positions, ref_p, atol=2e-6)
    assert out.normals is not None
    dots = np.abs(np.sum(out.normals * ref_n, axis=1))
    np.testing.assert_allclose(dots, 1.0, atol=1e-6)


@pytest.mark.parametrize("order", [1, 2])
def test_sample_local_plane_matches_the_pcl_transcription(order: int) -> None:
    """The grid samples of every point within float32 rounding of PCL's.

    The sign of the plane normal is up to the eigensolver, and flipping it mirrors the grid
    along the v axis, so each point's samples are matched as a set.
    """
    pts = noisy_sphere(300, 0.01)
    out, idx = flt.moving_least_squares(
        raum.PointCloud(pts),
        0.4,
        order=order,
        upsampling="sample_local_plane",
        upsampling_radius=0.03,
        upsampling_step=0.01,
    )
    ref_p, ref_n = pcl_mls(pts, 0.4, order, "simple", (0.03, 0.01))
    per_point = len(ref_p) // 300
    np.testing.assert_array_equal(np.bincount(idx, minlength=300), per_point)
    assert out.normals is not None
    for i in range(300):
        block = slice(i * per_point, (i + 1) * per_point)
        p, q = out.positions[block].astype(np.float64), ref_p[block]
        dist = np.linalg.norm(p[:, None] - q[None], axis=2)
        match = dist.argmin(axis=1)
        np.testing.assert_array_equal(np.sort(match), np.arange(per_point))
        np.testing.assert_allclose(dist.min(axis=1), 0.0, atol=2e-6)
        dots = np.abs(np.sum(out.normals[block] * ref_n[block][match], axis=1))
        np.testing.assert_allclose(dots, 1.0, atol=1e-6)


def test_smoothing_a_noisy_sphere() -> None:
    """The distance to the true surface drops and the normals follow the radial direction."""
    pts = noisy_sphere(20000, 0.005)
    methods: list[Projection] = ["simple", "orthogonal"]
    for method in methods:
        out, _ = flt.moving_least_squares(raum.PointCloud(pts), 0.1, projection=method)
        assert sphere_rms(out.positions) < sphere_rms(pts) / 3
        assert out.normals is not None
        radial = out.positions / np.linalg.norm(out.positions, axis=1, keepdims=True)
        err_deg = np.degrees(np.arccos(np.clip(np.abs(np.sum(out.normals * radial, 1)), 0, 1)))
        assert err_deg.mean() < 2.0  # noqa: PLR2004 -- tolerance
        assert err_deg.max() < 10.0  # noqa: PLR2004 -- tolerance


def test_upsampling() -> None:
    """Both upsampling methods add points on the surface, traced to their source point."""
    pts = noisy_sphere(5000, 0.0)
    cloud = raum.PointCloud(pts)
    out, idx = flt.moving_least_squares(
        cloud, 0.1, upsampling="sample_local_plane", upsampling_radius=0.02, upsampling_step=0.01
    )
    assert len(out) == 9 * len(pts)
    np.testing.assert_array_equal(idx, np.repeat(np.arange(len(pts)), 9))
    assert sphere_rms(out.positions) < 5e-4  # noqa: PLR2004 -- order 2 fits the sphere cap
    a, ia = flt.moving_least_squares(
        cloud, 0.1, upsampling="random_uniform_density", points_in_radius=200, seed=5
    )
    b, ib = flt.moving_least_squares(
        cloud, 0.1, upsampling="random_uniform_density", points_in_radius=200, seed=5
    )
    assert len(a) > len(pts)
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_array_equal(a.positions, b.positions)


def test_invalid_arguments() -> None:
    """Bad values raise ValueError, bools TypeError, as the other filters."""
    cloud = raum.PointCloud(noisy_sphere(50, 0.0))
    bad: list[dict[str, object]] = [
        {"radius": 0.0},
        {"radius": float("nan")},
        {"radius": 1e40},
        {"radius": 0.5, "order": -1},
        {"radius": 0.5, "order": 9},
        {"radius": 0.5, "projection": "closest"},
        {"radius": 0.5, "upsampling": "voxel_grid_dilation"},
        {"radius": 0.5, "upsampling": "sample_local_plane", "upsampling_radius": 0.1},
        {"radius": 0.5, "upsampling_step": 0.1},
        {"radius": 0.5, "upsampling": "random_uniform_density"},
        {"radius": 0.5, "upsampling": "random_uniform_density", "points_in_radius": -1},
        {"radius": 0.5, "upsampling": "random_uniform_density", "points_in_radius": 9, "seed": -1},
        {"radius": 0.5, "upsampling": "random_uniform_density", "points_in_radius": 2**62},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError, match=r"."):
            flt.moving_least_squares(cloud, **kwargs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        flt.moving_least_squares(cloud, True)  # noqa: FBT003 -- the case under test
    with pytest.raises(TypeError):
        flt.moving_least_squares(cloud, 0.5, order=True)
