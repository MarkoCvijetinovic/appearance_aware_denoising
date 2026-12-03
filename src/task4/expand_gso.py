"""Build an object-disjoint GSO expansion and reuse the frozen PGD cache."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from train_rgb_pgd import RGB_LEVELS, XYZ_LEVELS, digest_file, load_samples, precompute

SEED = 20261124
COUNTS = {"train": (28, 14, 14, 28), "val": (8, 4, 4, 8), "test": (14, 7, 7, 14)}
HOLDOUT_SEED = 20261202
HOLDOUT_COUNTS = (15, 15, 15, 15)


def family(oid):
    name, _, suffix = oid.rpartition("_")
    if name and len(suffix) == 11 and suffix.isalnum() and any(c.isdigit() for c in suffix):
        oid = name
    return re.sub(r"[^a-z0-9]", "", oid.lower())


def catalogue(candidates):
    archives = sorted(candidates.glob("*.npz"))
    if len(archives) != 43:
        raise ValueError("Expected the 43 cached GSO archives")
    source = {}
    for path in archives:
        with np.load(path, allow_pickle=False) as data:
            for index, oid in enumerate(data["ids"].tolist()):
                if oid in source or Path(oid).name != oid or oid in {".", ".."}:
                    raise ValueError(f"Invalid or duplicate object ID: {oid}")
                source[oid] = path, index
    if len(source) != 1030:
        raise ValueError("Incomplete candidate source")
    return archives, source


def unseen_families(source, used):
    seen = {family(oid) for oid in used}
    eligible = []
    for oid in sorted(set(source) - set(used)):
        signature = family(oid)
        if signature and signature not in seen:
            eligible.append(oid)
            seen.add(signature)
    return eligible


def prepare(base, candidates, output):
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from ranking import rank_candidates, select_objects

    original = json.loads((base / "selection.json").read_text())
    manifest = json.loads((base / "manifest.json").read_text())
    if len(original) != 60 or manifest["skipped"]:
        raise ValueError("Expected the original 60-object GSO experiment")
    archives, source = catalogue(candidates)
    output.mkdir(parents=True, exist_ok=True)
    ranking_path = output / "candidate_ranking.csv"
    if not set(original) <= source.keys():
        raise ValueError("Incomplete candidate source")

    def all_clouds():
        for i, path in enumerate(archives, 1):
            with np.load(path, allow_pickle=False) as data:
                for oid, xyz, rgb in zip(data["ids"], data["xyz"], data["rgb"], strict=True):
                    yield xyz, rgb, {"object_id": str(oid)}
            if i % 7 == 0 or i == len(archives):
                print(f"Ranked {i}/{len(archives)} GSO shards", flush=True)

    if ranking_path.is_file():
        ranking = pd.read_csv(ranking_path, dtype={"object_id": str})
    else:
        ranking = rank_candidates(all_clouds())
        partial = ranking_path.with_suffix(".part")
        ranking.to_csv(partial, index=False)
        partial.replace(ranking_path)
    if set(ranking.object_id) != set(source) or ranking.object_id.duplicated().any():
        raise ValueError("GSO ranking and candidate IDs differ")
    eligible = unseen_families(source, original)
    composition = tuple(map(sum, zip(*COUNTS.values(), strict=True)))
    groups = select_objects(ranking[ranking.object_id.isin(eligible)], seed=SEED, composition=composition)
    rng = np.random.default_rng(SEED)
    extras = {}
    names = ("agreement", "geometry_only", "texture_only", "random")
    for group in names:
        ordered = rng.permutation(groups[group]).tolist()
        first = 0
        for split, counts in COUNTS.items():
            end = first + counts[names.index(group)]
            extras.update({oid: {"split": split, "group": group} for oid in ordered[first:end]})
            first = end
    assert len(extras) == 150 and not set(extras) & set(original)

    selection = output / "selection.json"
    if selection.exists() and json.loads(selection.read_text()) != extras:
        raise ValueError("A different selection already exists at this output path")
    selection.write_text(json.dumps(extras, indent=2) + "\n")
    protocol = {
        "source": manifest["source"], "revision": manifest["revision"], "seed": SEED,
        "base_selection_sha256": digest_file(base / "selection.json"),
        "additional_objects_by_split": {split: sum(counts) for split, counts in COUNTS.items()},
        "groups_by_split": {split: dict(zip(names, counts, strict=True)) for split, counts in COUNTS.items()},
        "additional_selection_sha256": digest_file(selection),
    }
    (output / "expansion.json").write_text(json.dumps(protocol, indent=2) + "\n")
    materialize(source, extras, manifest, output)


def prepare_holdout(base, expanded, candidates, output):
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from ranking import select_objects

    manifest = json.loads((base / "manifest.json").read_text())
    original_file, extra_file = base / "selection.json", expanded / "selection.json"
    original, extra = (json.loads(path.read_text()) for path in (original_file, extra_file))
    expansion = json.loads((expanded / "expansion.json").read_text())
    _, source = catalogue(candidates)
    used = original.keys() | extra.keys()
    if (Counter(entry["split"] for entry in original.values()) != {"train": 42, "val": 6, "test": 12}
            or Counter(entry["split"] for entry in extra.values()) != {"train": 84, "val": 24, "test": 42}
            or len(used) != 210
            or not used <= source.keys() or expansion["revision"] != manifest["revision"]
            or expansion["base_selection_sha256"] != digest_file(original_file)
            or expansion["additional_selection_sha256"] != digest_file(extra_file)):
        raise ValueError("Expected the exact original and expanded GSO splits")
    ranking_path = expanded / "candidate_ranking.csv"
    ranking = pd.read_csv(ranking_path, dtype={"object_id": str})
    if set(ranking.object_id) != set(source) or ranking.object_id.duplicated().any():
        raise ValueError("Candidate ranking and archive IDs differ")

    eligible = unseen_families(source, used)
    groups = select_objects(ranking[ranking.object_id.isin(eligible)],
                            seed=HOLDOUT_SEED, composition=HOLDOUT_COUNTS)
    assignments = {oid: {"split": "test", "group": group}
                   for group, ids in groups.items() for oid in sorted(ids)}
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / "selection.json"
    protocol = {
        "source": manifest["source"],
        "revision": manifest["revision"],
        "seed": HOLDOUT_SEED,
        "objects_in_pool": len(source),
        "previous_objects_excluded": len(used),
        "eligible_distinct_name_families": len(eligible),
        "train_objects": 126,
        "validation_objects": 24,
        "test_objects": len(assignments),
        "groups": {group: len(ids) for group, ids in groups.items()},
        "original_selection_sha256": digest_file(original_file),
        "expanded_selection_sha256": digest_file(extra_file),
        "ranking_sha256": digest_file(ranking_path),
    }
    if selection_path.exists() and json.loads(selection_path.read_text()) != assignments:
        raise ValueError("A different test selection already exists at this output path")
    selection_path.write_text(json.dumps(assignments, indent=2) + "\n")
    protocol["holdout_selection_sha256"] = digest_file(selection_path)
    (output / "holdout_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(protocol, indent=2), flush=True)
    materialize(source, assignments, manifest, output)


def materialize(source, assignments, manifest, output):
    from corruption import add_colour_noise, add_geometry_noise

    selected = {}
    for oid in assignments:
        path, index = source[oid]
        selected.setdefault(path, []).append((oid, index))

    def random_for(oid, tag):
        key = hashlib.sha256(f"{manifest['seed']}:{oid}:{tag}".encode()).digest()[:8]
        return np.random.default_rng(int.from_bytes(key, "little"))

    def save(path, xyz, rgb):
        with path.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, xyz=xyz, rgb=rgb)
        path.with_suffix(".part").replace(path)

    completed = 0
    for archive, items in sorted(selected.items()):
        with np.load(archive, allow_pickle=False) as data:
            all_xyz, all_rgb = data["xyz"], data["rgb"]
        for oid, idx in items:
            xyz, rgb = all_xyz[idx], all_rgb[idx]
            if xyz.shape != (manifest["points"], 3) or rgb.shape != xyz.shape:
                raise ValueError(f"Bad candidate shape for {oid}")
            folder = output / assignments[oid]["split"] / oid
            if not (folder / ".complete").is_file():
                folder.mkdir(parents=True, exist_ok=True)
                save(folder / "clean.npz", xyz, rgb)
                for sigma in XYZ_LEVELS:
                    noisy = add_geometry_noise(xyz, sigma, random_for(oid, f"xyz_{sigma:g}"))
                    for colour in RGB_LEVELS:
                        colours = add_colour_noise(rgb, colour, random_for(oid, f"rgb_{colour:g}"))
                        save(folder / f"noise_xyz_{sigma:g}_rgb_{colour:g}.npz", noisy, colours)
                (folder / ".complete").touch()
            completed += 1
        print(f"Generated {completed}/{len(assignments)} additional GSO objects", flush=True)


def pgd(args):
    import torch
    from pytorch3d.ops import knn_points

    meta = json.loads((args.run / "run.json").read_text())
    original = meta["pgd"]
    repo = args.pgd.resolve()
    checkpoint = repo / "pretrained" / "PGD.ckpt"
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    actual = dict(revision=revision, weights=digest_file(checkpoint),
                  torch=torch.__version__, device=torch.cuda.get_device_name())
    if any(actual[k] != original[k] for k in actual):
        raise ValueError(f"PGD environment differs from original: {actual}")
    if args.test_only:
        protocol = json.loads((args.extra / "holdout_protocol.json").read_text())
        if protocol["holdout_selection_sha256"] != digest_file(args.extra / "selection.json"):
            raise ValueError("Test selection differs from the recorded holdout")
        samples = load_samples(args.extra, smoke=False, splits=("test",))
        if len(samples["test"]) != protocol["test_objects"] * len(XYZ_LEVELS):
            raise ValueError("Holdout does not contain all expected test objects and conditions")
    else:
        samples = load_samples(args.extra, smoke=False)
    _, config = precompute(samples, repo, checkpoint, original["iterations"], args.pgd_cache,
                           original["seed"], torch.device("cuda"), knn_points)
    if config != original:
        raise ValueError("PGD configuration changed")
    print("EXPANDED_PGD_READY", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    prep = subparsers.add_parser("prepare")
    holdout = subparsers.add_parser("holdout")
    baseline = subparsers.add_parser("pgd")
    for flag in ("data", "candidates", "extra"):
        prep.add_argument(f"--{flag}", required=True, type=Path)
    for flag in ("data", "expanded", "candidates", "out"):
        holdout.add_argument(f"--{flag}", required=True, type=Path)
    for flag in ("extra", "run", "pgd", "pgd-cache"):
        baseline.add_argument(f"--{flag}", required=True, type=Path)
    baseline.add_argument("--test-only", action="store_true", help="Cache the locked Task 5 holdout")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data, args.candidates, args.extra)
    elif args.stage == "holdout":
        prepare_holdout(args.data, args.expanded, args.candidates, args.out)
    else:
        pgd(args)
