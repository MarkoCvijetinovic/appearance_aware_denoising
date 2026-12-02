import hashlib
import json

import numpy as np
import pytest

from src.data.combine_splits import FILES, combine


def make_object(folder):
    folder.mkdir(parents=True)
    for name in FILES:
        np.savez(folder / name, xyz=np.zeros((4, 3)), rgb=np.zeros((4, 3)))


def make_roots(tmp_path, reuse=None):
    task3, extension = tmp_path / "task3", tmp_path / "extension"
    for split, names in (("train", ["a", "b"]), ("val", ["c"]), ("test", ["d"])):
        for name in names:
            make_object(task3 / split / name)
    (task3 / "selection.json").write_text(json.dumps({"a": {"split": "train"}}))
    for split, names in (("train", ["e", "f", reuse or "g"]), ("val", ["h"]), ("test", ["i", "j"])):
        for name in names:
            make_object(extension / split / name)
    (extension / "selection.json").write_text("{}")
    sha = hashlib.sha256((task3 / "selection.json").read_bytes()).hexdigest()
    (extension / "expansion.json").write_text(json.dumps({"base_selection_sha256": sha}))
    return task3, extension


def test_train_is_task3_train_plus_extension_and_val_test_come_from_the_extension(tmp_path):
    task3, extension = make_roots(tmp_path)
    counts = combine(task3, extension, tmp_path / "out")
    assert counts == {"train": 5, "val": 1, "test": 2}
    out = tmp_path / "out"
    assert sorted(p.name for p in (out / "train").iterdir()) == ["a", "b", "e", "f", "g"]
    assert {p.name for p in (out / "test" / "i").iterdir()} == FILES
    assert (out / "base_selection.json").read_text() == (task3 / "selection.json").read_text()


def test_extension_that_reuses_task3_objects_is_rejected(tmp_path):
    task3, extension = make_roots(tmp_path, reuse="d")
    with pytest.raises(ValueError, match="reuses"):
        combine(task3, extension, tmp_path / "out")
