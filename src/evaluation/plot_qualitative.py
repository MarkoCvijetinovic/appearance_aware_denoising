"""Qualitative figures of the colour-weighted encoder for the final report.

Needs the denoised clouds written by a local run of the seed-2025 models trained on the initial dataset
(released PGD, geometry-only control, RGB fusion, grayscale, gated) on the 12 initial GSO test objects at
1 % geometric noise and clean colours, stored as <cache>/<object>__<run>__<colours>.npz with keys pred and cd.
Writes
  reports/final/figures/qualitative_gallery.pdf   error maps: noisy -> released PGD -> control -> RGB fusion
  reports/final/figures/qualitative_colour.pdf    wrong colours and the gate on one object
Usage: python -m src.evaluation.plot_qualitative <cache>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/gso/test"
FIGS = ROOT / "reports/final/figures"
SETTING = "noise_xyz_0.01_rgb_0.npz"
GALLERY = (("Reebok_CL_DIBELLO_II", "shoe", (8, -5)), ("NattoMax", "jar", (12, -60)))
COLUMNS = (("original", "Released PGD"), ("geometry_only_seed2025", "Geometry-only control"),
           ("rgb_fusion_seed2025", "RGB fusion"))
ERROR_CMAP = LinearSegmentedColormap.from_list("err", ["#efe3c4", "#f0b062", "#d9662b", "#a3261b", "#4f0d0d"])
ERROR_MAX = 0.012


def load(obj):
    clean = np.load(DATA / obj / "clean.npz")
    noisy = np.load(DATA / obj / SETTING)
    xyz = clean["xyz"]
    centre = (xyz.max(0) + xyz.min(0)) / 2
    scale = np.linalg.norm(xyz - centre, axis=1).max()
    unit = lambda p: (p - centre) / scale
    return unit(xyz), clean["rgb"], unit(noisy["xyz"]), noisy["rgb"], unit


_NORMALS = {}


def error(points, clean_unit):
    """Distance to the clean surface, approximated by the tangent plane (PCA of 16 neighbours) of the nearest
    clean point; unlike the nearest-point distance it does not include the spacing between the clean points."""
    key = clean_unit.tobytes()
    tree = cKDTree(clean_unit)
    if key not in _NORMALS:
        nb = clean_unit[tree.query(clean_unit, k=16)[1]]
        centred = nb - nb.mean(axis=1, keepdims=True)
        _NORMALS[key] = np.linalg.eigh(np.einsum("nki,nkj->nij", centred, centred))[1][:, :, 0]
    _, i = tree.query(points)
    return np.abs(np.einsum("ni,ni->n", points - clean_unit[i], _NORMALS[key][i]))


def scatter(ax, p, view, c, size=0.6, **kw):
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=size, c=c, linewidths=0, depthshade=False, **kw)
    ax.set_xlim(-0.62, 0.62); ax.set_ylim(-0.62, 0.62); ax.set_zlim(-0.62, 0.62)
    ax.set_box_aspect((1, 1, 1)); ax.set_proj_type("ortho"); ax.view_init(*view); ax.set_axis_off()


def cd_label(cd):
    return f"CD {cd:.3f}"


def gallery(cache):
    fig = plt.figure(figsize=(7.4, 3.9))
    n = 2 + len(COLUMNS)
    for i, (obj, short, view) in enumerate(GALLERY):
        clean, rgb, noisy, _, unit = load(obj)
        clouds = [("Clean, input colours", clean, None, None)]
        noisy_cd = np.mean(cKDTree(clean).query(noisy)[0] ** 2) + np.mean(cKDTree(noisy).query(clean)[0] ** 2)
        clouds.append(("Noisy input (1 %)", noisy, error(noisy, clean), noisy_cd * 1e4))
        for run, title in COLUMNS:
            z = np.load(Path(cache) / f"{obj}__{run}__orig.npz")
            pred = unit(z["pred"])
            clouds.append((title, pred, error(pred, clean), float(z["cd"])))
        for j, (title, p, err, cd) in enumerate(clouds):
            ax = fig.add_subplot(2, n, i * n + j + 1, projection="3d")
            if err is None:
                scatter(ax, p, view, rgb, size=0.5)
            else:
                order = np.argsort(err)
                scatter(ax, p[order], view, err[order], cmap=ERROR_CMAP, vmin=0, vmax=ERROR_MAX)
            head = title + "\n" if i == 0 else ""
            ax.set_title(head + (cd_label(cd) if cd is not None else ""), fontsize=8, pad=0)
    plt.subplots_adjust(left=0, right=1, top=0.93, bottom=0.12, wspace=0, hspace=0.02)
    cax = fig.add_axes([0.3, 0.06, 0.4, 0.022])
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=ERROR_CMAP, norm=plt.Normalize(0, ERROR_MAX)), cax=cax,
                       orientation="horizontal", extend="max")
    bar.set_label("distance to the clean surface (unit sphere)", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    bar.outline.set_visible(False)
    out = FIGS / "qualitative_gallery.pdf"
    fig.savefig(out, dpi=300)
    print("wrote", out)


def gate_values(obj):
    from src.models.colour_weighted_pgd import compute_gate_inputs, compute_neighbour_colour_differences, \
        convert_rgb_to_lab, N_NEIGHBOURS
    from src.training.train import load_trained
    model = load_trained(ROOT / "results/task4/colour_weighted_pgd/task3_dataset/runs/gated_seed2025")
    _, _, noisy, rgb, _ = load(obj)
    noisy_unit = noisy  # PGD's test normalisation uses the noisy cloud's own sphere, which is close to the clean one
    idx = cKDTree(noisy_unit).query(noisy_unit, k=N_NEIGHBOURS)[1]
    xyz = torch.tensor(noisy_unit, dtype=torch.float32)
    relative = xyz[torch.tensor(idx)] - xyz.unsqueeze(1)
    lab = convert_rgb_to_lab(torch.tensor(rgb, dtype=torch.float32))
    cues = compute_neighbour_colour_differences(lab, torch.tensor(idx).reshape(-1))
    with torch.no_grad():
        g = model.colour_mre.selector.gate(compute_gate_inputs(relative, cues))[:, 0].numpy()
    return noisy_unit, g


def colour_figure(cache, obj="Reebok_CL_DIBELLO_II", view=(8, -5)):
    clean, rgb, _, noisy_rgb, unit = load(obj)
    get = lambda run, cond: np.load(Path(cache) / f"{obj}__{run}__{cond}.npz")
    orig, shuf = get("rgb_fusion_seed2025", "orig"), get("rgb_fusion_seed2025", "shuffled")
    p_orig, p_shuf = unit(orig["pred"]), unit(shuf["pred"])
    delta = error(p_shuf, clean) - error(p_orig, clean)
    delta = delta[cKDTree(p_orig).query(p_orig, k=30)[1]].mean(axis=1)  # local mean over 30 neighbours
    perm_rgb = noisy_rgb[np.random.default_rng(0).permutation(len(noisy_rgb))]
    gate_xyz, gate = gate_values(obj)

    fig = plt.figure(figsize=(7.4, 2.7))
    panels = 4
    ax = fig.add_subplot(1, panels, 1, projection="3d")
    scatter(ax, clean, view, rgb, size=0.6)
    ax.set_title("(a) original colours\n" + cd_label(float(orig["cd"])), fontsize=8, pad=0)
    ax = fig.add_subplot(1, panels, 2, projection="3d")
    scatter(ax, clean, view, perm_rgb, size=0.6)
    ax.set_title("(b) shuffled colours\n" + cd_label(float(shuf["cd"])), fontsize=8, pad=0)
    ax = fig.add_subplot(1, panels, 3, projection="3d")
    lim = 0.0015
    order = np.argsort(np.abs(delta))
    scatter(ax, p_orig[order], view, delta[order], cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), size=0.6)
    ax.set_title("(c) error change from\nwrong colours, local mean", fontsize=8, pad=0)
    ax = fig.add_subplot(1, panels, 4, projection="3d")
    order = np.argsort(gate)
    gnorm = plt.Normalize(np.quantile(gate, 0.01), np.quantile(gate, 0.99))
    scatter(ax, gate_xyz[order], view, gate[order], cmap="viridis", norm=gnorm, size=0.6)
    ax.set_title("(d) gate value,\ngated model", fontsize=8, pad=0)
    plt.subplots_adjust(left=0, right=1, top=0.86, bottom=0.27, wspace=0)

    cax = fig.add_axes([0.53, 0.2, 0.19, 0.03])
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim)), cax=cax,
                       orientation="horizontal", extend="both", ticks=[-lim, 0, lim])
    bar.set_label("lower / higher error with (b)", fontsize=7)
    bar.ax.tick_params(labelsize=6.5); bar.outline.set_visible(False)
    cax = fig.add_axes([0.78, 0.2, 0.19, 0.03])
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=gnorm), cax=cax, orientation="horizontal")
    bar.set_label("gate $g$ (0 = colour off)", fontsize=7)
    bar.ax.tick_params(labelsize=6.5); bar.outline.set_visible(False)
    out = FIGS / "qualitative_colour.pdf"
    fig.savefig(out, dpi=300)
    print("wrote", out, "gate range", gate.min(), gate.max(), "mean", gate.mean())


if __name__ == "__main__":
    cache = sys.argv[1]
    gallery(cache)
    colour_figure(cache)
