"""Count eligible Task 5 regions using only clean point clouds and meshes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import point_cloud_utils as pcu

from aligned_colour_probe import locate_probe
from evaluate_gso import MIN_REGION_POINTS, MIN_TEXTURE_LINKS, geometry_regions, read_mesh
from evaluate_surface import digest_file, find_shards, normalize, original_meshes
from train_rgb_pgd import load_cloud

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from ranking import compute_scores


def audit(data, expanded, holdout, candidates, mesh_cache):
    manifest = json.loads((data / "manifest.json").read_text())
    protocol = json.loads((holdout / "holdout_protocol.json").read_text())
    for folder, field in ((data, "original_selection_sha256"),
                          (expanded, "expanded_selection_sha256"),
                          (holdout, "holdout_selection_sha256")):
        if digest_file(folder / "selection.json") != protocol[field]:
            raise ValueError(f"Selection differs from the locked holdout protocol: {folder.name}")
    if manifest["revision"] != protocol["revision"]:
        raise ValueError("Mesh revision differs from the locked holdout protocol")

    scores = []
    for folder in (data, expanded):
        selection = json.loads((folder / "selection.json").read_text())
        for oid, entry in sorted(selection.items()):
            if entry["split"] == "train":
                xyz, rgb = load_cloud(folder / "train" / oid / "clean.npz")
                scores.append(compute_scores(xyz, rgb))
    if len(scores) != protocol["train_objects"]:
        raise ValueError("Unexpected number of training objects")
    all_geometry, all_colour = (np.concatenate(values) for values in zip(*scores, strict=True))
    geometry_median = float(np.quantile(all_geometry, 0.50))
    colour_p90 = float(np.quantile(all_colour, 0.90))

    selection = json.loads((holdout / "selection.json").read_text())
    mesh_dir = mesh_cache / manifest["revision"]
    original_meshes(manifest["source"], manifest["revision"],
                    find_shards(set(selection), candidates), mesh_dir)
    results = []
    for oid, entry in sorted(selection.items()):
        xyz, rgb = load_cloud(holdout / "test" / oid / "clean.npz")
        center, radius = normalize(xyz)
        points = (xyz.astype(np.float64) - center) / radius
        mesh, topology = read_mesh(mesh_dir / f"{oid}.glb", center, radius)
        distances, face_ids, _ = pcu.closest_points_on_mesh(
            np.ascontiguousarray(points), np.ascontiguousarray(mesh.vertices),
            np.ascontiguousarray(mesh.faces, dtype=np.int32)
        )
        if np.any(face_ids < 0) or not np.isfinite(distances).all() or np.max(np.abs(distances)) > 1e-5:
            raise ValueError(f"Clean points and source mesh do not align: {oid}")
        sharp, texture, left, _, _, _, normals = geometry_regions(
            points, rgb, topology, geometry_median, colour_p90
        )
        probe = locate_probe(points, normals, topology, oid, allow_separate=True)
        results.append({
            "object_id": oid,
            "group": entry["group"],
            "sharp_points": int(sharp.sum()),
            "natural_texture_points": int(texture.sum()),
            "natural_texture_links": len(left),
            "controlled_pair_placement": probe.placement if probe else "",
        })
        print(f"Region audit {len(results)}/{len(selection)}", flush=True)

    frame = pd.DataFrame(results)
    frame.to_csv(holdout / "region_eligibility.csv", index=False)
    report = {
        "holdout_selection_sha256": protocol["holdout_selection_sha256"],
        "threshold_train_objects": len(scores),
        "geometry_p50": geometry_median,
        "colour_p90": colour_p90,
        "test_objects": len(results),
        "sharp_objects": int((frame.sharp_points >= MIN_REGION_POINTS).sum()),
        "natural_texture_objects": int((frame.natural_texture_links >= MIN_TEXTURE_LINKS).sum()),
        "controlled_pair_placements": dict(Counter(row["controlled_pair_placement"] or "unqualified"
                                                   for row in results)),
    }
    (holdout / "region_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "expanded", "holdout", "candidates", "mesh-cache"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    audit(args.data, args.expanded, args.holdout, args.candidates, args.mesh_cache)
