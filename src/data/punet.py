from pathlib import Path

import numpy as np
import torch

NOISE_LEVELS = ("0.01", "0.02", "0.025")


def load_off(path):
    lines = [l for l in Path(path).read_text().split("\n") if l.strip() and not l.startswith("#")]
    n_verts, n_faces = (int(v) for v in lines[1].split()[:2])
    verts = np.array([[float(v) for v in l.split()[:3]] for l in lines[2:2 + n_verts]], dtype=np.float32)
    faces = np.array([[int(v) for v in l.split()[1:4]] for l in lines[2 + n_verts:2 + n_verts + n_faces]])
    return torch.from_numpy(verts), torch.from_numpy(faces)


def load_xyz(path):
    return torch.from_numpy(np.loadtxt(path, dtype=np.float32)[:, :3])


def load_shapes(data_root, noise):
    data_root = Path(data_root)
    for noisy_path in sorted((data_root / "examples" / f"PUNet_10000_poisson_{noise}").glob("*.xyz")):
        name = noisy_path.stem
        clean = load_xyz(data_root / "PUNet" / "pointclouds" / "test" / "10000_poisson" / f"{name}.xyz")
        verts, faces = load_off(data_root / "PUNet" / "meshes" / "test" / f"{name}.off")
        yield name, load_xyz(noisy_path), clean, verts, faces
