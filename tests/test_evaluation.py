import pytest
import torch

from src.evaluation.evaluate_task4 import COLUMNS, describe, evaluate_gso
from src.models.colour_weighted_pgd import build_colour_weighted_pgd
from src.pgd.loader import get_frozen_pgd


class Identity(torch.nn.Module):
    def forward(self, xyz, rgb):
        return torch.zeros_like(xyz), torch.tensor(0.0)


def cd(rows):
    return [float(r["cd_x1e-4"]) for r in rows]


def test_identity_model_scores_like_the_noisy_input(gso_root):
    kwargs = dict(xyz_noise=(0.02,), rgb_noise=(0.0, 0.05))
    noisy = evaluate_gso(None, gso_root, "cpu", **kwargs)
    identity = evaluate_gso(Identity().eval(), gso_root, "cpu", **kwargs)
    assert [r["object"] for r in noisy] == [r["object"] for r in identity] and len(noisy) == 2
    assert cd(identity) == pytest.approx(cd(noisy), rel=1e-5)


def test_pgd_reduces_cd_and_an_untrained_variant_scores_exactly_like_pgd(gso_root):
    kwargs = dict(xyz_noise=(0.02,), rgb_noise=(0.05,))
    noisy = evaluate_gso(None, gso_root, "cpu", **kwargs)
    pgd = evaluate_gso(get_frozen_pgd(), gso_root, "cpu", **kwargs)
    gated = evaluate_gso(build_colour_weighted_pgd("gated"), gso_root, "cpu", **kwargs)
    assert cd(pgd)[0] < cd(noisy)[0]
    assert cd(gated) == pytest.approx(cd(pgd), rel=1e-6)


def test_a_run_is_described_by_its_config(tmp_path):
    (tmp_path / "config.yaml").write_text("variant: gated\ndata:\n  root: data/gso_scale\ntraining:\n  seed: 7\n")
    assert describe(str(tmp_path)) == {"run": tmp_path.name, "train_set": "gso_scale", "variant": "gated", "seed": 7}
    assert describe("original")["variant"] == "original"


def test_columns_are_fixed():
    assert COLUMNS[:8] == ("run", "train_set", "variant", "seed", "dataset", "object", "xyz_noise", "rgb_noise")
    assert {"cd_x1e-4", "p2m_x1e-4", "p2s_squared", "p2s_mean"} <= set(COLUMNS)
