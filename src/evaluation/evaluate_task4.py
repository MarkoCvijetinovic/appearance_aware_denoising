import argparse
import csv
from pathlib import Path

import torch
import yaml

from src.data import punet
from src.evaluation.metrics import Surface, cd_x1e4, p2m_x1e4
from src.models.torch_dataset import GSODataset
from src.pgd.denoise import denoise
from src.pgd.loader import PROJECT_ROOT, get_frozen_pgd
from src.training.train import load_trained

GSO_XYZ_NOISE = (0.01, 0.02, 0.025)
GSO_RGB_NOISE = (0.0, 0.05)
NITERS = 2
GREY = 0.5
PATCHES_PER_PASS = 20
REFERENCES = ("noisy", "original")
COLUMNS = ("run", "train_set", "variant", "seed", "dataset", "object", "xyz_noise", "rgb_noise",
           "cd_x1e-4", "p2m_x1e-4", "p2s_squared", "p2s_mean")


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


def run_denoiser(model, xyz, rgb):
    if model is None:
        return xyz
    return denoise(model, xyz, rgb, niters=NITERS, patches_per_pass=PATCHES_PER_PASS)


def evaluate_gso(model, root, device, meshes=None, xyz_noise=GSO_XYZ_NOISE, rgb_noise=GSO_RGB_NOISE):
    rows, surfaces = [], {}
    for x in xyz_noise:
        for r in rgb_noise:
            dataset = GSODataset(root, "test", xyz_noise=x, rgb_noise=r)
            for sample, path in zip(dataset, dataset.samples):
                name = path.parent.name
                xyz, rgb, clean = (sample[k].to(device) for k in ("noisy_xyz", "noisy_rgb", "clean_xyz"))
                pred = run_denoiser(model, xyz, rgb)
                row = {"dataset": "gso", "object": name, "xyz_noise": x, "rgb_noise": r,
                       "cd_x1e-4": f"{cd_x1e4(pred, clean):.6f}"}
                if meshes is not None:
                    if name not in surfaces:
                        surfaces[name] = Surface(Path(meshes) / f"{name}.npz", sample["clean_xyz"].numpy())
                    row.update({k: f"{v:.9g}" for k, v in surfaces[name].scores(pred.float().cpu().numpy()).items()})
                rows.append(row)
    return rows


def evaluate_punet(model, data_root, device):
    rows = []
    for noise in punet.NOISE_LEVELS:
        for name, xyz, clean, verts, faces in punet.load_shapes(data_root, noise):
            xyz, clean = xyz.to(device), clean.to(device)
            pred = run_denoiser(model, xyz, torch.full_like(xyz, GREY))
            rows.append({"dataset": "punet", "object": name, "xyz_noise": float(noise), "rgb_noise": "",
                         "cd_x1e-4": f"{cd_x1e4(pred, clean):.6f}",
                         "p2m_x1e-4": f"{p2m_x1e4(pred, verts.to(device), faces.to(device)):.6f}"})
    return rows


def evaluate(run, datasets=("gso", "punet"), gso_root=PROJECT_ROOT / "data" / "gso", data_root=PROJECT_ROOT / "data",
             meshes=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(run, device)
    rows = []
    with torch.no_grad():
        if "gso" in datasets:
            rows += evaluate_gso(model, gso_root, device, meshes)
        if "punet" in datasets:
            rows += evaluate_punet(model, data_root, device)
    info = describe(run)
    return [{column: {**info, **row}.get(column, "") for column in COLUMNS} for row in rows]


def write_csv(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.rename(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="'noisy', 'original' or a run folder of src.training.train")
    parser.add_argument("--datasets", default="gso,punet")
    parser.add_argument("--gso-root", default=str(PROJECT_ROOT / "data" / "gso"))
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"), help="folder with PU-Net's examples")
    parser.add_argument("--meshes", default=None, help="folder of src.data.gso_meshes; adds P2S on GSO")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    write_csv(evaluate(args.run, args.datasets.split(","), args.gso_root, args.data_root, args.meshes), args.out)


if __name__ == "__main__":
    main()
