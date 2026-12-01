from pathlib import Path

import numpy as np

from src.pgd.loader import add_pgd_to_path

add_pgd_to_path()
from models.utils import chamfer_distance_unit_sphere, normalize_pcl, normalize_sphere

ALIGNMENT_TOLERANCE = 1e-5


def cd_x1e4(pred, clean):
    return chamfer_distance_unit_sphere(pred.unsqueeze(0), clean.unsqueeze(0))[0].item() * 1e4


def p2m_x1e4(pred, verts, faces, min_triangle_area=0.005):
    import pytorch3d.loss
    import pytorch3d.structures
    verts, centre, scale = normalize_sphere(verts.unsqueeze(0))
    pcl = normalize_pcl(pred.unsqueeze(0), center=centre, scale=scale)[0]
    meshes = pytorch3d.structures.Meshes([verts[0]], [faces])
    return pytorch3d.loss.point_mesh_face_distance(
        meshes, pytorch3d.structures.Pointclouds([pcl]), min_triangle_area=min_triangle_area).item() * 1e4


def unit_of(clean):
    clean = np.asarray(clean, dtype=np.float64)
    centre = (clean.max(0) + clean.min(0)) / 2
    radius = np.linalg.norm(clean - centre, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("degenerate clean cloud")
    return centre, radius


def squared_distance_to_mesh(points, vertices, faces):
    import point_cloud_utils as pcu
    points = np.ascontiguousarray(points, dtype=np.float64)
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    _, face_ids, barycentric = pcu.closest_points_on_mesh(points, vertices, faces)
    if np.any(face_ids < 0) or not np.isfinite(barycentric).all():
        raise ValueError("closest-point query failed")
    closest = pcu.interpolate_barycentric_coords(faces, face_ids, barycentric, vertices)
    return np.sum((points - closest) ** 2, axis=-1)


class Surface:
    def __init__(self, mesh_file, clean):
        with np.load(mesh_file) as data:
            vertices, self.faces = data["vertices"].astype(np.float64), data["faces"].astype(np.int32)
        self.name = Path(mesh_file).stem
        self.centre, self.radius = unit_of(clean)
        self.vertices = (vertices - self.centre) / self.radius
        self.clean_rms = float(np.sqrt(self.squared(clean).mean()))
        if not self.clean_rms < ALIGNMENT_TOLERANCE:
            raise ValueError(f"{self.name}: clean cloud is not on the mesh (RMS {self.clean_rms:.3g})")

    def squared(self, points):
        unit = (np.asarray(points, dtype=np.float64) - self.centre) / self.radius
        return squared_distance_to_mesh(unit, self.vertices, self.faces)

    def scores(self, points):
        d2 = self.squared(points)
        return {"p2s_squared": float(d2.mean()), "p2s_mean": float(np.sqrt(d2).mean())}
