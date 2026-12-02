import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from src.evaluation.metrics import squared_distance_to_mesh, unit_of
from src.pgd.denoise import denoise
from src.pgd.loader import get_frozen_pgd
from src.task5.evaluate_gso import COLOURS, geometry_regions, intervention_colors, measured_output, seed_for
from src.training.train import load_trained

XYZ_NOISE = (0.01, 0.02, 0.025)
CONDITIONS = COLOURS + ("misregistered",)
MISREGISTRATION = 0.03
NITERS = 2
PATCHES_PER_PASS = 20
REFERENCES = ("noisy", "original")
METRICS = ("cd_squared", "p2surface_squared", "p2surface_mean", "sharp_p2surface_squared", "sharp_coverage_squared",
           "sharp_coverage_p95", "texture_p2surface_squared", "texture_normal_jump_rms")
COLUMNS = ("run", "train_set", "variant", "seed", "object", "group", "xyz_noise", "colour", "sharp_points",
           "texture_points", "texture_links") + METRICS


def load_cloud(path):
    with np.load(path) as data:
        return data["xyz"].astype(np.float32), data["rgb"].astype(np.float32)


def test_objects(root):
    return sorted(p.name for p in (Path(root) / "test").iterdir() if p.is_dir())


def groups(root):
    path = Path(root) / "selection.json"
    selection = json.loads(path.read_text()) if path.exists() else {}
    return {oid: entry.get("group", "") for oid, entry in selection.items()}


def local_scores(xyz, rgb):
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    indices = NearestNeighbors(n_neighbors=25, algorithm="kd_tree").fit(xyz).kneighbors(xyz, return_distance=False)[:, 1:]
    centred = xyz[indices] - xyz[indices].mean(axis=1, keepdims=True)
    eigen = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", centred, centred) / indices.shape[1])
    surface_variation = eigen[:, 0] / (eigen.sum(axis=1) + 1e-12)
    colour_variation = np.linalg.norm(rgb[indices] - rgb[:, None, :], axis=2).mean(axis=1)
    return surface_variation, colour_variation


def texture_thresholds(root):
    g, c = [], []
    for oid in test_objects(root):
        clean, rgb = load_cloud(Path(root) / "test" / oid / "clean.npz")
        centre, radius = unit_of(clean)
        surface_variation, colour_variation = local_scores((clean - centre) / radius, rgb)
        g.append(surface_variation)
        c.append(colour_variation)
    return {"geometry_p50": float(np.median(np.concatenate(g))), "colour_p90": float(np.quantile(np.concatenate(c), 0.9))}


def misregistered_colours(clean_unit, rgb, oid, shift=MISREGISTRATION):
    direction = np.random.default_rng(seed_for(oid, "misregister")).normal(size=3)
    direction /= np.linalg.norm(direction)
    return rgb[cKDTree(clean_unit).query(clean_unit + shift * direction)[1]]


def colour_conditions(clean_unit, rgb, jitter, oid):
    colours = intervention_colors(rgb, jitter, oid)
    colours["misregistered"] = misregistered_colours(clean_unit, rgb, oid)
    return colours


def describe(run):
    if run in REFERENCES:
        return {"run": run, "train_set": "", "variant": run, "seed": ""}
    config = yaml.safe_load((Path(run) / "config.yaml").read_text())
    return {"run": Path(run).name, "train_set": Path(config["data"]["root"]).name, "variant": config["variant"],
            "seed": config["training"]["seed"]}


def load_model(run, device):
    if run == "noisy":
        return None
    model = get_frozen_pgd() if run == "original" else load_trained(run)
    return model.to(device).eval()


def run_denoiser(model, xyz, rgb, device):
    if model is None:
        return xyz
    with torch.no_grad():
        pred = denoise(model, torch.from_numpy(xyz).to(device), torch.from_numpy(rgb).to(device), niters=NITERS,
                       patches_per_pass=PATCHES_PER_PASS)
    return pred.float().cpu().numpy()


def evaluate(run, root, meshes, thresholds, device=None, xyz_noise=XYZ_NOISE):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info = describe(run)
    model = load_model(run, device)
    conditions = ("original",) if run in REFERENCES or info["variant"] == "geometry_only" else CONDITIONS
    object_groups = groups(root)
    rows = []
    for oid in test_objects(root):
        folder = Path(root) / "test" / oid
        clean, clean_rgb = load_cloud(folder / "clean.npz")
        centre, radius = unit_of(clean)
        clean_unit = (clean.astype(np.float64) - centre) / radius
        with np.load(Path(meshes) / f"{oid}.npz") as mesh:
            vertices = (mesh["vertices"].astype(np.float64) - centre) / radius
            faces = mesh["faces"].astype(np.int32)
        topology = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        topology.merge_vertices()
        sharp, texture, left, right, pair_normal, clean_step, _ = geometry_regions(
            clean_unit, clean_rgb, topology, thresholds["geometry_p50"], thresholds["colour_p90"])
        tree = cKDTree(clean_unit)
        sizes = {"sharp_points": int(sharp.sum()), "texture_points": int(texture.sum()), "texture_links": len(left)}
        for x in xyz_noise:
            noisy, rgb = load_cloud(folder / f"noise_xyz_{x:g}_rgb_0.npz")
            _, jitter = load_cloud(folder / f"noise_xyz_{x:g}_rgb_0.05.npz")
            colours = colour_conditions(clean_unit, rgb, jitter, oid)
            for condition in conditions:
                pred = run_denoiser(model, noisy, np.ascontiguousarray(colours[condition], dtype=np.float32), device)
                pred_unit = (pred.astype(np.float64) - centre) / radius
                surface_sq = squared_distance_to_mesh(pred_unit, vertices, faces)
                stats = measured_output(pred_unit, surface_sq, sharp, texture, left, right, pair_normal, clean_step,
                                        clean_unit, tree)
                rows.append({**info, "object": oid, "group": object_groups.get(oid, ""), "xyz_noise": x,
                             "colour": condition, **sizes, **{k: f"{v:.9g}" for k, v in stats.items()}})
    return [{column: row.get(column, "") for column in COLUMNS} for row in rows]


def write_csv(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.rename(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="'noisy', 'original' or a run folder of src.training.train")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--meshes", required=True)
    parser.add_argument("--thresholds", required=True, help="JSON with geometry_p50 and colour_p90; written if missing")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    path = Path(args.thresholds)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(texture_thresholds(args.data_root), indent=2) + "\n")
    write_csv(evaluate(args.run, args.data_root, args.meshes, json.loads(path.read_text())), args.out)


if __name__ == "__main__":
    main()
