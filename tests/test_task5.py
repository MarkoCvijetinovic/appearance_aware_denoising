import numpy as np
import pandas as pd
import pytest

from src.evaluation import summarise_task5 as s


def task5():
    pytest.importorskip("trimesh")
    pytest.importorskip("sklearn")
    pytest.importorskip("requests")
    from src.evaluation import evaluate_task5
    return evaluate_task5


def test_colour_conditions_follow_the_team_protocol_and_add_misregistration():
    e = task5()
    rng = np.random.default_rng(0)
    clean = rng.uniform(-1, 1, (500, 3))
    rgb = rng.uniform(0, 1, (500, 3)).astype(np.float32)
    jitter = np.clip(rgb + 0.05, 0, 1)
    colours = e.colour_conditions(clean, rgb, jitter, "Mug")
    assert tuple(colours) == e.CONDITIONS
    assert np.allclose(colours["constant"], rgb.mean(axis=0))
    assert np.array_equal(np.sort(colours["shuffled"], axis=0), np.sort(rgb, axis=0))
    assert colours["gaussian_0.15"].min() >= 0 and colours["gaussian_0.15"].max() <= 1
    assert np.array_equal(colours["gaussian_0.05"], jitter)
    rows = {tuple(r) for r in rgb}
    assert all(tuple(r) in rows for r in colours["misregistered"])
    assert not np.array_equal(colours["misregistered"], rgb)
    again = e.colour_conditions(clean, rgb, jitter, "Mug")
    assert all(np.array_equal(colours[k], again[k]) for k in colours)


def test_texture_thresholds_are_pooled_over_the_test_objects(gso_root):
    e = task5()
    t = e.texture_thresholds(gso_root)
    assert set(t) == {"geometry_p50", "colour_p90"} and 0 <= t["geometry_p50"] <= 1 / 3 and t["colour_p90"] >= 0


def write(folder, run, variant, seed, p2s, colours=("original",)):
    rows = [{"run": run, "train_set": "" if variant in s.REFERENCES else "gso", "variant": variant, "seed": seed,
             "object": f"obj{i}", "group": "", "xyz_noise": 0.02, "colour": c, "cd_squared": 1e-4,
             "p2surface_squared": p2s(i, c) * 1e-6, "texture_normal_jump_rms": 5e-3}
            for i in range(8) for c in colours]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / f"{run}.csv", index=False)


def test_means_and_paired_change_against_the_original_colours(tmp_path):
    write(tmp_path, "original", "original", "", lambda i, c: 40.0)
    write(tmp_path, "geometry_only_seed1", "geometry_only", 1, lambda i, c: 38.0)
    for seed in (1, 2):
        write(tmp_path, f"gated_seed{seed}", "gated", seed, lambda i, c: 36.0 if c == "original" else 36.0 * 1.05,
              colours=("original", "shuffled"))
    df = s.load_eval(tmp_path)
    means = s.means(df).set_index(["variant", "colour"])
    assert list(means.index.get_level_values("variant").unique()) == ["original", "geometry_only", "gated"]
    assert means.loc[("gated", "shuffled"), "p2surface_squared_mean"] == pytest.approx(37.8)
    assert means.loc[("original", "original"), "texture_normal_jump_rms_mean"] == pytest.approx(5.0)
    change = s.versus_original(df).set_index(["variant", "colour"]).loc[("gated", "shuffled")]
    assert change["p2surface_squared_rel_change_%"] == pytest.approx(5.0)
    assert change["p2surface_squared_wilcoxon_p"] < 0.05
