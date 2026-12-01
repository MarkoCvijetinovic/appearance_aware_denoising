import pandas as pd
import pytest

from src.evaluation import summarise_task4 as s
from src.evaluation.evaluate_task4 import COLUMNS

OBJECTS = [f"obj{i}" for i in range(8)]
SETTING = [(0.02, 0.05)]


def write(folder, run, train_set, variant, seed, cd, p2s=lambda i: 40e-6):
    rows = [{"run": run, "train_set": train_set, "variant": variant, "seed": seed, "dataset": "gso", "object": o,
             "xyz_noise": x, "rgb_noise": r, "cd_x1e-4": cd(i), "p2s_squared": p2s(i)}
            for i, o in enumerate(OBJECTS) for x, r in SETTING]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(folder / f"{train_set}_{run}.csv", index=False)


def test_aggregation_and_paired_comparison(tmp_path):
    write(tmp_path, "noisy", "", "noisy", "", lambda i: 10.0)
    for seed, shift in ((1, 0.0), (2, 0.2)):
        write(tmp_path, f"geometry_only_seed{seed}", "gso", "geometry_only", seed, lambda i: 2.0 + shift)
        write(tmp_path, f"gated_seed{seed}", "gso", "gated", seed, lambda i: (1.8 if i < 7 else 2.5) + shift)
    df = s.load_eval(tmp_path)
    table = s.mean_std_table(df, "cd_x1e-4", "gso").set_index("variant")
    assert table.loc["noisy", "mean"] == pytest.approx(10.0)
    assert table.loc["geometry_only", "mean"] == pytest.approx(2.1)
    assert table.loc["geometry_only", "std"] == pytest.approx(0.1414, abs=1e-3)
    comparison = s.colour_vs_geometry(df).set_index("variant").loc["gated"]
    assert comparison["objects_better"] == 7 and comparison["seeds"] == 2
    expected = ((1.8 - 2.0) / 2.0 * 7 + (2.5 - 2.0) / 2.0 + (2.0 - 2.2) / 2.2 * 7 + (2.7 - 2.2) / 2.2) / 16 * 100
    assert comparison["mean_rel_change_%"] == pytest.approx(expected)


def test_training_sets_are_compared_separately(tmp_path):
    for train_set, cd in (("gso", 2.0), ("gso_scale", 1.0)):
        write(tmp_path, "geometry_only_seed1", train_set, "geometry_only", 1, lambda i, cd=cd: cd)
        write(tmp_path, "rgb_fusion_seed1", train_set, "rgb_fusion", 1, lambda i, cd=cd: cd * 0.99)
    write(tmp_path, "original", "", "original", "", lambda i: 3.0)
    df = s.load_eval(tmp_path)
    overall = s.overall_table(df)
    assert list(zip(overall["train_set"], overall["variant"])) == [
        ("", "original"), ("gso", "geometry_only"), ("gso", "rgb_fusion"),
        ("gso_scale", "geometry_only"), ("gso_scale", "rgb_fusion")]
    effect = s.colour_vs_geometry(df).set_index("train_set")["mean_rel_change_%"]
    assert effect.to_dict() == pytest.approx({"gso": -1.0, "gso_scale": -1.0})


def test_misaligned_meshes_are_rejected(tmp_path):
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    pd.DataFrame({"object": OBJECTS, "clean_rms": [1e-7] * 8}).to_csv(good, index=False)
    pd.DataFrame({"object": OBJECTS, "clean_rms": [1e-7] * 7 + [1e-3]}).to_csv(bad, index=False)
    assert s.mesh_checks(good).loc[0, "meshes"] == 8
    with pytest.raises(ValueError, match="alignment"):
        s.mesh_checks(bad)
