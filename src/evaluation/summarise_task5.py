import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from src.pgd.loader import PROJECT_ROOT

REFERENCES = ("noisy", "original")
BASELINE = "geometry_only"
SCALES = {"cd_squared": 1e6, "p2surface_squared": 1e6, "sharp_p2surface_squared": 1e6, "sharp_coverage_squared": 1e6,
          "texture_p2surface_squared": 1e6, "texture_normal_jump_rms": 1e3}
COLOUR_ORDER = ("original", "constant", "shuffled", "gaussian_0.05", "gaussian_0.15", "misregistered")


def load_eval(eval_dir):
    df = pd.concat([pd.read_csv(p) for p in sorted(Path(eval_dir).glob("*.csv"))], ignore_index=True)
    df["train_set"] = df["train_set"].fillna("").astype(str)
    df["seed"] = df["seed"].fillna(-1).astype(int)
    for metric, scale in SCALES.items():
        df[metric] = pd.to_numeric(df[metric], errors="coerce") * scale if metric in df else float("nan")
    return df


def order(table):
    variants = [v for v in REFERENCES + (BASELINE,) if v in set(table["variant"])]
    variants += sorted(set(table["variant"]) - set(variants))
    table["variant"] = pd.Categorical(table["variant"], variants, ordered=True)
    table["colour"] = pd.Categorical(table["colour"], [c for c in COLOUR_ORDER if c in set(table["colour"])], ordered=True)
    return table.sort_values(["variant", "colour"]).reset_index(drop=True)


def means(df):
    per_run = df.groupby(["variant", "seed", "colour"])[list(SCALES)].mean().reset_index()
    agg = per_run.groupby(["variant", "colour"])[list(SCALES)].agg(["mean", "std"])
    agg.columns = [f"{metric}_{stat}" for metric, stat in agg.columns]
    agg["seeds"] = per_run.groupby(["variant", "colour"])["seed"].nunique()
    return order(agg.reset_index())


def versus_original(df, metrics=("p2surface_squared", "sharp_p2surface_squared", "texture_p2surface_squared",
                                 "texture_normal_jump_rms", "cd_squared")):
    keys = ["variant", "seed", "object", "xyz_noise"]
    colour_models = df[~df["variant"].isin(REFERENCES + (BASELINE,))]
    original = colour_models[colour_models["colour"] == "original"].set_index(keys)
    rows = []
    for (variant, colour), part in colour_models[colour_models["colour"] != "original"].groupby(["variant", "colour"]):
        row = {"variant": variant, "colour": colour}
        joined = part.set_index(keys).join(original[list(metrics)], rsuffix="_original", how="inner")
        for metric in metrics:
            pair = joined[[metric, f"{metric}_original"]].dropna()
            if pair.empty:
                continue
            row[f"{metric}_rel_change_%"] = ((pair[metric] - pair[f"{metric}_original"]) / pair[f"{metric}_original"]).mean() * 100
            per_object = pair.groupby(level="object").mean()
            diff = per_object[metric] - per_object[f"{metric}_original"]
            row[f"{metric}_wilcoxon_p"] = wilcoxon(diff).pvalue if len(diff) >= 6 and (diff != 0).any() else float("nan")
        rows.append(row)
    return order(pd.DataFrame(rows)) if rows else pd.DataFrame()


def summarise(eval_dir, out):
    df = load_eval(eval_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"ablation_means": means(df), "ablation_vs_original": versus_original(df),
              "region_sizes": df.drop_duplicates("object")[["object", "group", "sharp_points", "texture_points",
                                                            "texture_links"]].sort_values("object")}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    return tables


def main():
    parser = argparse.ArgumentParser()
    root = PROJECT_ROOT / "results" / "task5" / "colour_weighted_pgd" / "extended_dataset"
    parser.add_argument("--eval", default=str(root / "eval"))
    parser.add_argument("--out", default=str(root / "summary"))
    args = parser.parse_args()
    for name, table in summarise(args.eval, args.out).items():
        print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")


if __name__ == "__main__":
    main()
