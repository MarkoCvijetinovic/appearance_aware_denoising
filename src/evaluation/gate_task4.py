import argparse
from pathlib import Path

import pandas as pd
import torch

from src.models.torch_dataset import GSODataset
from src.pgd.denoise import denoise
from src.pgd.loader import PROJECT_ROOT
from src.training.train import load_trained

RESULTS = PROJECT_ROOT / "results" / "task4" / "colour_weighted_pgd" / "task3_dataset"
XYZ_NOISE = (0.01, 0.025)
RGB_NOISE = (0.0, 0.05)
TOP = 0.9
PATCHES_PER_PASS = 20


def gate_values(model, xyz, rgb):
    captured = []
    hook = model.colour_mre.selector.gate.register_forward_hook(
        lambda module, inputs, output: captured.append(torch.cat([output.float(), inputs[0].float()], dim=1)))
    try:
        denoise(model, xyz, rgb, niters=1, patches_per_pass=PATCHES_PER_PASS)
    finally:
        hook.remove()
    return torch.cat(captured)


def describe(values):
    gate, variation, colour = values[:, 0], values[:, 1], values[:, 2] + values[:, 3]
    edge = colour > torch.quantile(colour, TOP)
    curved = variation > torch.quantile(variation, TOP)
    return {"gate_mean": gate.mean().item(), "gate_std": gate.std().item(),
            "gate_p05": torch.quantile(gate, 0.05).item(), "gate_p95": torch.quantile(gate, 0.95).item(),
            "gate_colour_edge": gate[edge].mean().item(), "gate_curved": gate[curved].mean().item(),
            "gate_plain": gate[~edge & ~curved].mean().item()}


def evaluate(run, gso_root, device):
    model = load_trained(run).to(device).eval()
    if model.colour_mre.selector.variant != "gated":
        raise ValueError(f"{run} is not a gated run")
    rows = []
    for x in XYZ_NOISE:
        for r in RGB_NOISE:
            dataset = GSODataset(gso_root, "test", xyz_noise=x, rgb_noise=r)
            for sample, path in zip(dataset, dataset.samples):
                values = gate_values(model, sample["noisy_xyz"].to(device), sample["noisy_rgb"].to(device))
                rows.append({"run": Path(run).name, "object": path.parent.name, "xyz_noise": x, "rgb_noise": r,
                             **describe(values.cpu())})
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def summarise(per_cloud):
    columns = [c for c in per_cloud.columns if c.startswith("gate_")]
    by_setting = per_cloud.groupby(["xyz_noise", "rgb_noise"])[columns].mean().reset_index()
    by_run = per_cloud.groupby("run")[columns].mean().reset_index()
    overall = per_cloud[columns].mean().to_frame().T.assign(run="all")
    return pd.concat([by_run, overall, by_setting], ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--run", required=True, help="run folder of a gated model")
    run.add_argument("--gso-root", default=str(PROJECT_ROOT / "data" / "gso"))
    run.add_argument("--out", required=True)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    summary = commands.add_parser("summarise")
    summary.add_argument("--inputs", nargs="+", required=True)
    summary.add_argument("--out", default=str(RESULTS / "summary" / "gate.csv"))
    args = parser.parse_args()
    if args.command == "run":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            evaluate(args.run, args.gso_root, args.device).to_csv(out, index=False, float_format="%.6f")
    else:
        per_cloud = pd.concat([pd.read_csv(p) for p in args.inputs], ignore_index=True)
        summarise(per_cloud).to_csv(args.out, index=False, float_format="%.4f")
        print(summarise(per_cloud).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
