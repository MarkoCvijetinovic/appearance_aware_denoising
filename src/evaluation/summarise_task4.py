import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import wilcoxon

from src.pgd.loader import PROJECT_ROOT

REFERENCES = ("noisy", "original")
BASELINE = "geometry_only"
ALIGNMENT_TOLERANCE = 1e-5
RESULTS = PROJECT_ROOT / "results" / "task4" / "colour_weighted_pgd" / "extended_dataset"


def model_order(models):
    ordered = [m for m in REFERENCES + (BASELINE,) if m in models]
    return ordered + sorted(set(models) - set(ordered))


def load_eval(eval_dir):
    df = pd.concat([pd.read_csv(p) for p in sorted(Path(eval_dir).glob("*.csv"))], ignore_index=True)
    df["train_set"] = df["train_set"].fillna("").astype(str)
    df["seed"] = df["seed"].fillna(-1).astype(int)
    df["rgb_noise"] = df["rgb_noise"].fillna(-1)
    df["p2s_x1e-6"] = df["p2s_squared"] * 1e6
    return df


def sort_models(table):
    table["variant"] = pd.Categorical(table["variant"], model_order(set(table["variant"])), ordered=True)
    return table.sort_values([c for c in ("train_set", "variant", "xyz_noise", "rgb_noise") if c in table])


def mean_std_table(df, metric, dataset):
    sub = df[(df["dataset"] == dataset) & df[metric].notna()]
    keys = ["xyz_noise"] + (["rgb_noise"] if dataset == "gso" else [])
    per_run = sub.groupby(["train_set", "variant", "seed"] + keys)[metric].mean().reset_index()
    agg = per_run.groupby(["train_set", "variant"] + keys)[metric].agg(["mean", "std", "count"]).reset_index()
    agg["std"] = agg["std"].fillna(0.0)
    return sort_models(agg)


def overall_table(df):
    gso = df[df["dataset"] == "gso"].assign(cd_x1e_6=lambda d: d["cd_x1e-4"] * 100)
    per_run = gso.groupby(["train_set", "variant", "seed"])[["cd_x1e_6", "p2s_x1e-6"]].mean().reset_index()
    agg = per_run.groupby(["train_set", "variant"]).agg(
        cd_x1e_6=("cd_x1e_6", "mean"), cd_x1e_6_std=("cd_x1e_6", "std"), p2s_x1e_6=("p2s_x1e-6", "mean"),
        p2s_x1e_6_std=("p2s_x1e-6", "std"), seeds=("seed", "nunique")).reset_index()
    return sort_models(agg)


def colour_vs_geometry(df, metric="cd_x1e-4"):
    gso = df[(df["dataset"] == "gso") & (df["train_set"] != "") & df[metric].notna()]
    keys = ["object", "xyz_noise", "rgb_noise", "seed"]
    rows = []
    for train_set, part in gso.groupby("train_set"):
        geo = part[part["variant"] == BASELINE].set_index(keys)[metric]
        for variant in model_order(set(part["variant"]) - {BASELINE}):
            v = part[part["variant"] == variant].set_index(keys)[metric]
            joined = pd.concat([v.rename("v"), geo.rename("g")], axis=1, join="inner").reset_index()
            if joined.empty:
                continue
            joined["rel"] = (joined["v"] - joined["g"]) / joined["g"] * 100
            per_object = joined.groupby("object")[["v", "g"]].mean()
            diff = per_object["v"] - per_object["g"]
            p = wilcoxon(diff).pvalue if len(diff) >= 6 and (diff != 0).any() else float("nan")
            row = {"train_set": train_set, "variant": variant, "seeds": joined["seed"].nunique(),
                   "mean_rel_change_%": joined["rel"].mean(), "objects_better": int((diff < 0).sum()),
                   "objects": len(diff), "wilcoxon_p": p}
            for (x, r), setting in joined.groupby(["xyz_noise", "rgb_noise"]):
                row[f"rel_%_xyz{x:g}_rgb{r:g}"] = setting["rel"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def training_table(runs_dirs):
    rows = []
    for runs_dir in runs_dirs:
        for p in sorted(Path(runs_dir).glob("*/summary.json")):
            if (p.parent / "config.yaml").exists() and not p.parent.name.startswith("lr"):
                config = yaml.safe_load((p.parent / "config.yaml").read_text())
                rows.append({**json.loads(p.read_text()), "train_set": Path(config["data"]["root"]).name})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    return sort_models(t.groupby(["train_set", "variant"]).agg(
        runs=("seed", "count"), best_val_mean=("best_val_loss", "mean"), best_val_std=("best_val_loss", "std"),
        minutes_per_run=("seconds", lambda s: s.mean() / 60)).reset_index())


def mesh_checks(mesh_checks_csv):
    mesh = pd.read_csv(mesh_checks_csv)
    if not (mesh["clean_rms"] < ALIGNMENT_TOLERANCE).all():
        raise ValueError(f"mesh alignment check failed:\n{mesh}")
    return pd.DataFrame([{"meshes": len(mesh), "mesh_max_clean_rms": mesh["clean_rms"].max()}])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default=str(RESULTS / "eval"))
    parser.add_argument("--runs", nargs="+", default=[str(RESULTS / "runs")])
    parser.add_argument("--mesh-checks", default=str(RESULTS / "checks" / "mesh_checks.csv"))
    parser.add_argument("--out", default=str(RESULTS / "summary"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_eval(args.eval)
    tables = {"overall": overall_table(df), "gso_cd": mean_std_table(df, "cd_x1e-4", "gso"),
              "gso_p2s": mean_std_table(df, "p2s_x1e-6", "gso"), "colour_vs_geometry": colour_vs_geometry(df),
              "colour_vs_geometry_p2s": colour_vs_geometry(df, "p2s_x1e-6"), "training": training_table(args.runs),
              "checks": mesh_checks(args.mesh_checks)}
    if (df["dataset"] == "punet").any():
        tables.update({"punet_cd": mean_std_table(df, "cd_x1e-4", "punet"),
                       "punet_p2m": mean_std_table(df, "p2m_x1e-4", "punet")})
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")


if __name__ == "__main__":
    main()
