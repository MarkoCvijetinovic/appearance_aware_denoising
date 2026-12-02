import argparse
import hashlib
import json
import shutil
from pathlib import Path

SPLITS = ("train", "val", "test")
XYZ_NOISE = (0.01, 0.02, 0.025)
RGB_NOISE = (0.0, 0.05)
FILES = {"clean.npz"} | {f"noise_xyz_{x:g}_rgb_{r:g}.npz" for x in XYZ_NOISE for r in RGB_NOISE}


def objects(root, split):
    return sorted(p.name for p in (Path(root) / split).iterdir() if p.is_dir())


def check(task3_root, extension_root):
    task3_root, extension_root = Path(task3_root), Path(extension_root)
    expansion = json.loads((extension_root / "expansion.json").read_text())
    base_sha = hashlib.sha256((task3_root / "selection.json").read_bytes()).hexdigest()
    if expansion["base_selection_sha256"] != base_sha:
        raise ValueError("the extension was not built on this Task 3 selection")
    new = {split: set(objects(extension_root, split)) for split in SPLITS}
    base = set().union(*(objects(task3_root, split) for split in SPLITS))
    if (new["train"] | new["val"] | new["test"]) & base:
        raise ValueError("the extension reuses Task 3 objects")
    if (new["train"] & new["val"]) | (new["train"] & new["test"]) | (new["val"] & new["test"]):
        raise ValueError("the extension splits overlap")
    for root, splits in ((task3_root, ("train",)), (extension_root, SPLITS)):
        for split in splits:
            for oid in objects(root, split):
                missing = FILES - {p.name for p in (root / split / oid).iterdir()}
                if missing:
                    raise ValueError(f"{split}/{oid} lacks {sorted(missing)}")


def copy_object(source, target):
    target.mkdir(parents=True)
    for name in sorted(FILES):
        shutil.copy2(source / name, target / name)


def combine(task3_root, extension_root, out):
    task3_root, extension_root, out = Path(task3_root), Path(extension_root), Path(out)
    check(task3_root, extension_root)
    if out.exists():
        raise FileExistsError(out)
    for oid in objects(task3_root, "train"):
        copy_object(task3_root / "train" / oid, out / "train" / oid)
    for split in SPLITS:
        for oid in objects(extension_root, split):
            copy_object(extension_root / split / oid, out / split / oid)
    shutil.copy2(extension_root / "selection.json", out / "selection.json")
    shutil.copy2(extension_root / "expansion.json", out / "expansion.json")
    shutil.copy2(task3_root / "selection.json", out / "base_selection.json")
    return {split: len(objects(out, split)) for split in SPLITS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task3", required=True, help="Task 3 dataset folder (42 / 6 / 12)")
    parser.add_argument("--extension", required=True, help="Ulas's extension folder (84 / 24 / 42)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(combine(args.task3, args.extension, args.out))


if __name__ == "__main__":
    main()
