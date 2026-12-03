"""Summarise matched Task 5 runs with paired, object-level intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarise import COLOURS, SCALES, bootstrap


METHODS = {"pgd": ("frozen_pgd", "constant"), "geometry": ("geometry", "constant"),
           "plain_rgb": ("plain_rgb", "original"), "gated_rgb": ("rgb", "original")}
METRICS = ("cd_squared", "p2surface_squared", "sharp_p2surface_squared",
           "sharp_coverage_squared", "texture_p2surface_squared", "texture_normal_jump_rms")
PROBE_METRICS = {"true_surface_sq": 1e6, "true_coverage_sq": 1e6,
                 "flat_step_rms": 1e3, "induced_flat_step_rms": 1e3}
MAIN_KEYS = ["method", "colour", "object_id", "xyz_noise"]
PROBE_KEYS = ["method", "paint", "contrast", "object_id", "xyz_noise"]


def read_scores(files, keys):
    frames = {}
    for seed, path in files.items():
        frame = pd.read_csv(path).set_index(keys, verify_integrity=True).sort_index()
        if frames and not frame.index.equals(next(iter(frames.values())).index):
            raise ValueError(f"Score coverage differs across seeds: {path}")
        frames[seed] = frame
    return frames


def paired_values(treated, reference):
    if not treated.index.equals(reference.index):
        raise ValueError("Incomplete paired score coverage")
    return pd.concat({"treatment": treated, "reference": reference}, axis=1).dropna()


def statistics(treated, reference, scale):
    objects = paired_values(treated, reference).groupby(level="object_id").mean()
    if objects.empty:
        return {"objects": 0}
    difference = (objects.treatment - objects.reference).to_numpy()
    center, lo, hi = bootstrap(difference * scale)
    baseline = objects.reference.to_numpy()
    resamples = np.random.default_rng(1623).integers(len(baseline), size=(10000, len(baseline)))
    baseline_mean = baseline.mean()
    sample_means = baseline[resamples].mean(axis=1)
    relative = sample_means > 1e-12
    ratio = 100 * difference[resamples][relative].mean(axis=1) / sample_means[relative]
    relative_lo, relative_hi = np.quantile(ratio, [0.025, 0.975]) if len(ratio) else (np.nan, np.nan)
    return {
        "objects": len(objects), "improved": int((difference < 0).sum()),
        "treatment_scaled": float(objects.treatment.mean() * scale),
        "reference_scaled": float(baseline_mean * scale),
        "difference_scaled": center, "lo_scaled": lo, "hi_scaled": hi, "scale": scale,
        "change_pct": float(100 * difference.mean() / baseline_mean) if baseline_mean > 1e-12 else np.nan,
        "lo_pct": float(relative_lo), "hi_pct": float(relative_hi),
    }


def aggregate(frames):
    return pd.concat(frames, names=["seed"]).groupby(level=next(iter(frames.values())).index.names).mean(
        numeric_only=True
    )


def natural_rows(frame, seed):
    requests = [
        ("geometry vs PGD", METHODS["geometry"], METHODS["pgd"]),
        ("plain RGB vs PGD", METHODS["plain_rgb"], METHODS["pgd"]),
        ("gated RGB vs PGD", METHODS["gated_rgb"], METHODS["pgd"]),
        ("plain RGB vs geometry", METHODS["plain_rgb"], METHODS["geometry"]),
        ("gated RGB vs geometry", METHODS["gated_rgb"], METHODS["geometry"]),
    ]
    for colour in COLOURS:
        requests.append((f"gate vs plain: {colour}", ("rgb", colour), ("plain_rgb", colour)))
        if colour != "original":
            for model in ("plain_rgb", "rgb"):
                requests.append((f"{model}: {colour} vs original", (model, colour), (model, "original")))
    for label, treatment, reference in requests:
        a, b = frame.loc[treatment], frame.loc[reference]
        for metric in METRICS:
            yield {"seed": seed, "contrast": label, "metric": metric,
                   **statistics(a[metric], b[metric], SCALES[metric])}


def probe_rows(frame, seed, placements):
    strengths = sorted(set(frame.index.get_level_values("contrast")) - {0.0})
    paints = sorted(set(frame.index.get_level_values("paint")) - {"uniform"})
    for placement, object_ids in placements.items():
        selected = frame[frame.index.get_level_values("object_id").isin(object_ids)]
        if selected.empty:
            continue
        for strength in strengths:
            for paint in paints:
                for metric, scale in PROBE_METRICS.items():
                    if paint != "shifted" and metric.endswith("step_rms"):
                        continue
                    effects = {}
                    for method in ("fixed", "learned"):
                        target = selected.loc[(method, paint, strength), metric]
                        reference = selected.loc[(method, "uniform", 0.0), metric]
                        if metric == "induced_flat_step_rms" and not reference.eq(0).all():
                            raise ValueError("Uniform input should induce no displacement relative to itself")
                        effects[method] = target - reference
                        yield {"seed": seed, "placement": placement, "contrast": strength,
                               "paint": paint, "method": method, "metric": metric,
                               **statistics(target, reference, scale)}
                    gate_stats = statistics(effects["learned"], effects["fixed"], scale)
                    # A percentage of a signed effect is difficult to interpret.
                    for key in ("change_pct", "lo_pct", "hi_pct"):
                        gate_stats.pop(key, None)
                    yield {"seed": seed, "placement": placement, "contrast": strength,
                           "paint": paint, "method": "learned_minus_fixed", "metric": metric,
                           **gate_stats}


def plot_alignment(scores, output):
    import matplotlib.pyplot as plt

    result = scores[(scores.seed == "object_mean") & (scores.placement == "all")
                    & (scores.contrast == 0.8) & (scores.metric == "true_surface_sq")]
    treatments = result[result.paint.eq("aligned") | result.paint.str.startswith("crease_offset_")]
    if treatments.empty:
        return
    fig, ax = plt.subplots(figsize=(6.1, 3.55), layout="constrained")
    ax.axhline(0, color="#8C949B", linewidth=0.8, linestyle="--")
    for method, label, colour in (("fixed", "Plain RGB", "#BC5B45"),
                                 ("learned", "Learned gate", "#24658A")):
        rows = treatments[treatments.method.eq(method)].copy()
        rows["offset"] = rows.paint.replace("aligned", "0").str.removeprefix(
            "crease_offset_"
        ).astype(float) * 100
        rows = rows.sort_values("offset")
        if not rows.empty:
            ax.plot(rows.offset, rows.change_pct, marker="o", color=colour, label=label)
            ax.fill_between(rows.offset, rows.lo_pct, rows.hi_pct, color=colour, alpha=0.13)
    ax.set(xlabel="Colour boundary offset (% of clean cloud radius)",
           ylabel="Crease surface error vs uniform RGB (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output / "colour_alignment_curve.png", dpi=260)
    plt.close(fig)


def summarise(root, split):
    paths = [root, *sorted((root / "repeats").glob("*"))]
    protocols = {}
    for directory in paths:
        if (directory / "protocol.json").is_file():
            protocol = json.loads((directory / "protocol.json").read_text())
            protocols[protocol["seed"]] = directory, protocol
    if len(protocols) != 3:
        raise ValueError("Expected the three preselected training seeds")
    score_folder = Path("validation_scores") if split == "val" else Path()
    probe_folder = "validation_probe" if split == "val" else "test_probe"
    files = {seed: directory / score_folder / "per_object.csv"
             for seed, (directory, _) in protocols.items()}
    natural = read_scores(files, MAIN_KEYS)
    counts = pd.concat(natural, names=["seed"]).reset_index().groupby(
        ["seed", "method", "colour"]
    ).size()
    expected = len(next(iter(protocols.values()))[1]["objects"][split]) * 3
    if len(counts) != 3 * 12 or not counts.eq(expected).all():
        raise ValueError("Missing natural colour scores")
    outputs = root / f"{split}_summary"
    outputs.mkdir(exist_ok=True)
    natural_rows_all = list(natural_rows(aggregate(natural), "object_mean"))
    for seed, frame in natural.items():
        natural_rows_all.extend(natural_rows(frame, seed))
    pd.DataFrame(natural_rows_all).to_csv(outputs / "natural_paired.csv", index=False)

    probes = read_scores({seed: root / probe_folder / str(seed) / "per_object.csv"
                          for seed in protocols}, PROBE_KEYS)
    first_probe = next(iter(probes.values())).reset_index()
    placements = {"all": set(first_probe.object_id)}
    for location, table in first_probe.groupby("placement"):
        placements[location] = set(table.object_id)
    probe_rows_all = list(probe_rows(aggregate(probes), "object_mean", placements))
    for seed, frame in probes.items():
        probe_rows_all.extend(probe_rows(frame, seed, placements))
    controlled = pd.DataFrame(probe_rows_all)
    controlled.to_csv(outputs / "controlled_paired.csv", index=False)
    plot_alignment(controlled, outputs)
    print(f"SUMMARY_READY: {split}, {expected // 3} objects, {len(placements['all'])} controlled pairs",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()
    summarise(args.run, args.split)
