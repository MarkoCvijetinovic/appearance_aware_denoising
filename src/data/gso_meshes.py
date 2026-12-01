import argparse
import csv
import hashlib
import io
import json
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.evaluation.metrics import Surface
from src.pgd.loader import PROJECT_ROOT

SOURCE = "hugging-3d/google-scanned-objects"
REVISION = "b944bf0e56d93c82652b8b7243187be237434ed4"
SHARD_URL = "https://huggingface.co/datasets/{source}/resolve/{revision}/data/gso-train-{shard:05d}.tar"
N_SHARDS = 43
INDEX = Path(__file__).with_name("gso_mesh_index.json")


def shard_url(shard):
    return SHARD_URL.format(source=SOURCE, revision=REVISION, shard=shard)


def read_range(url, offset, size):
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206:
            raise RuntimeError(f"server ignored the byte range ({response.status})")
        data = response.read()
    if len(data) != size:
        raise RuntimeError(f"expected {size} bytes, got {len(data)}")
    return data


def scan_shard(fileobj, wanted):
    parts, found = {}, {}
    with tarfile.open(fileobj=fileobj, mode="r|") as tar:
        for member in tar:
            stem, _, suffix = member.name.rpartition(".")
            if not member.isfile() or suffix not in ("glb", "json"):
                continue
            entry = parts.setdefault(stem, {})
            entry[suffix] = [member.offset_data, member.size]
            if suffix == "json":
                entry["object_id"] = str(json.loads(tar.extractfile(member).read())["object_id"])
            if {"glb", "json"} <= set(entry) and entry["object_id"] in wanted:
                found[entry["object_id"]] = {"glb": entry["glb"], "json": entry["json"]}
    return found


def find_in_shards(wanted, shards=range(N_SHARDS), workers=4):
    def scan(shard):
        with urllib.request.urlopen(shard_url(shard), timeout=300) as response:
            found = scan_shard(response, wanted)
        print(f"shard {shard}: {len(found)} wanted objects", flush=True)
        return {oid: {"shard": shard, **entry} for oid, entry in found.items()}

    index = {}
    with ThreadPoolExecutor(workers) as pool:
        for found in pool.map(scan, shards):
            index.update(found)
    missing = set(wanted) - set(index)
    if missing:
        raise FileNotFoundError(f"not in any shard: {sorted(missing)}")
    return index


def glb_to_mesh(glb):
    import trimesh
    scene = trimesh.load(io.BytesIO(glb), file_type="glb", force="scene")
    meshes = [m for m in scene.dump() if isinstance(m, trimesh.Trimesh)]
    mesh = trimesh.util.concatenate(meshes)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def fetch_meshes(out_dir, data_root, index, split="test"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    for oid in sorted(p.name for p in (Path(data_root) / split).iterdir() if p.is_dir()):
        entry, target = index[oid], out_dir / f"{oid}.npz"
        if not target.exists():
            url = shard_url(entry["shard"])
            meta = json.loads(read_range(url, *entry["json"]))
            if str(meta["object_id"]) != oid:
                raise ValueError(f"metadata of {oid} names {meta['object_id']}")
            glb = read_range(url, *entry["glb"])
            vertices, faces = glb_to_mesh(glb)
            tmp = target.with_suffix(".part.npz")
            np.savez(tmp, vertices=vertices, faces=faces, glb_sha256=hashlib.sha256(glb).hexdigest(),
                     source=f"{SOURCE}@{REVISION}/data/gso-train-{entry['shard']:05d}.tar")
            tmp.rename(target)
        with np.load(Path(data_root) / split / oid / "clean.npz") as data:
            surface = Surface(target, data["xyz"])
        checks.append({"object": oid, "faces": len(surface.faces), "clean_rms": f"{surface.clean_rms:.3g}"})
        print(f"{oid}: {len(surface.faces)} faces, clean RMS {surface.clean_rms:.2g}", flush=True)
    return checks


def update_index(data_root, split="test", index_file=INDEX):
    index = json.loads(Path(index_file).read_text()) if Path(index_file).exists() else {}
    wanted = {p.name for p in (Path(data_root) / split).iterdir() if p.is_dir()} - set(index)
    if wanted:
        index.update(find_in_shards(wanted))
        Path(index_file).write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "gso_meshes"))
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "gso"))
    parser.add_argument("--index", default=str(INDEX))
    parser.add_argument("--checks", default=None, help="CSV with faces and clean RMS per object")
    args = parser.parse_args()
    checks = fetch_meshes(args.out, args.data_root, update_index(args.data_root, index_file=args.index))
    if args.checks:
        Path(args.checks).parent.mkdir(parents=True, exist_ok=True)
        with open(args.checks, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(checks[0]))
            writer.writeheader()
            writer.writerows(checks)


if __name__ == "__main__":
    main()
