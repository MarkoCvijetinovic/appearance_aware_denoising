import io
import json
import tarfile

from src.data import gso_meshes
from src.data.gso_meshes import INDEX, scan_shard
from src.data.punet import load_off


def test_load_off(tmp_path):
    path = tmp_path / "tri.off"
    path.write_text("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    verts, faces = load_off(path)
    assert verts.shape == (3, 3) and faces.tolist() == [[0, 1, 2]]


def test_mesh_index_names_shard_and_byte_ranges():
    index = json.loads(INDEX.read_text())
    assert len(index) >= 12
    for entry in index.values():
        assert 0 <= entry["shard"] < gso_meshes.N_SHARDS
        for key in ("glb", "json"):
            offset, size = entry[key]
            assert offset % 512 == 0 and size > 0


def make_shard(objects, glb_first=()):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for key, (oid, glb) in objects.items():
            members = [(f"{key}.json", json.dumps({"object_id": oid}).encode()), (f"{key}.glb", glb)]
            for name, data in (members[::-1] if key in glb_first else members):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_shard_scan_finds_the_byte_ranges_of_the_wanted_objects():
    shard = make_shard({"a1": ("Mug", b"glb-of-mug" * 70), "b2": ("Shoe", b"glb-of-shoe"), "c3": ("Bowl", b"x")},
                       glb_first={"c3"})
    found = scan_shard(io.BytesIO(shard), {"Mug", "Bowl"})
    assert set(found) == {"Mug", "Bowl"}
    offset, size = found["Mug"]["glb"]
    assert shard[offset:offset + size] == b"glb-of-mug" * 70
    offset, size = found["Bowl"]["json"]
    assert json.loads(shard[offset:offset + size]) == {"object_id": "Bowl"}
