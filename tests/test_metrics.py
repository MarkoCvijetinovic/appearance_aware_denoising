import importlib.util

import numpy as np
import pytest
import torch

from src.evaluation.metrics import Surface, cd_x1e4, squared_distance_to_mesh, unit_of

needs_pcu = pytest.mark.skipif(importlib.util.find_spec("point_cloud_utils") is None,
                               reason="point_cloud_utils is not installed (it is on the Colab VM)")


def test_cd_is_zero_for_identical_clouds_and_positive_otherwise():
    a, b = torch.rand(500, 3), torch.rand(400, 3)
    assert cd_x1e4(a, a) == pytest.approx(0, abs=1e-8)
    assert cd_x1e4(a, b) > 0


def test_unit_is_the_clean_bounding_box_centre_and_largest_distance():
    clean = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 1]], float)
    centre, radius = unit_of(clean)
    np.testing.assert_allclose(centre, [1, 2, 0.5])
    assert radius == pytest.approx(np.linalg.norm([1, 2, 0.5]))


def closest_on_triangles(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    out = np.empty_like(a)
    done = np.zeros(len(a), bool)

    def put(mask, value):
        nonlocal done
        mask = mask & ~done
        out[mask] = value[mask] if np.ndim(value) == 2 else value
        done |= mask

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)
        put((d6 >= 0) & (d5 <= d6), c)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
            b + ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None] * (c - b))
        denom = 1 / (va + vb + vc)
        put(np.ones(len(a), bool), a + (vb * denom)[:, None] * ab + (vc * denom)[:, None] * ac)
    return out


def brute_force_squared(points, vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return np.array([((closest_on_triangles(p, a, b, c) - p) ** 2).sum(1).min() for p in points])


def box_mesh(size, shift):
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size + shift
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def sample_on_box(size, shift, n, rng):
    pts = rng.uniform(0, 1, size=(n, 3))
    axis = rng.integers(0, 3, n)
    pts[np.arange(n), axis] = rng.integers(0, 2, n)
    return pts * size + shift


def test_reference_closest_point_lies_on_the_triangle_and_is_minimal():
    rng = np.random.default_rng(3)
    for _ in range(50):
        a, b, c = rng.normal(size=(3, 1, 3))
        p = rng.normal(size=3) * 2
        q = closest_on_triangles(p, a, b, c)[0]
        uv, *_ = np.linalg.lstsq(np.stack([b[0] - a[0], c[0] - a[0]], 1), q - a[0], rcond=None)
        assert min(1 - uv.sum(), *uv) > -1e-9
        u = rng.uniform(size=(20000, 2))
        u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
        dense = a[0] + u[:, :1] * (b[0] - a[0]) + u[:, 1:] * (c[0] - a[0])
        assert ((q - p) ** 2).sum() <= ((dense - p) ** 2).sum(1).min() + 1e-12


@needs_pcu
def test_closest_point_matches_brute_force():
    rng = np.random.default_rng(0)
    vertices = rng.normal(size=(40, 3))
    faces = rng.integers(0, 40, size=(60, 3))
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    points = rng.normal(size=(200, 3)) * 1.5
    np.testing.assert_allclose(squared_distance_to_mesh(points, vertices, faces),
                               brute_force_squared(points, vertices, faces), rtol=1e-9, atol=1e-12)


@needs_pcu
def test_p2s_is_measured_in_clean_radii(tmp_path):
    rng = np.random.default_rng(1)
    size, shift = 3.0, np.array([10.0, -5.0, 2.0])
    vertices, faces = box_mesh(size, shift)
    np.savez(tmp_path / "box.npz", vertices=vertices, faces=faces)
    clean = sample_on_box(size, shift, 2000, rng)
    surface = Surface(tmp_path / "box.npz", clean)
    assert surface.clean_rms < 1e-12
    top = rng.uniform(0.2, 0.8, size=(100, 3)) * size + shift
    top[:, 2] = shift[2] + size + 0.01 * surface.radius
    scores = surface.scores(top)
    assert scores["p2s_squared"] == pytest.approx(1e-4, rel=1e-9)
    assert scores["p2s_mean"] == pytest.approx(1e-2, rel=1e-9)


@needs_pcu
def test_misaligned_mesh_is_rejected(tmp_path):
    rng = np.random.default_rng(2)
    vertices, faces = box_mesh(1.0, np.zeros(3))
    np.savez(tmp_path / "box.npz", vertices=vertices + 0.01, faces=faces)
    with pytest.raises(ValueError, match="not on the mesh"):
        Surface(tmp_path / "box.npz", sample_on_box(1.0, np.zeros(3), 500, rng))
