"""Unit tests for physics feature computation and model monotonicity.

Run with:  pytest tests/test_physics_consistency.py -v
"""

import pytest
import torch
import numpy as np

from src.features.physics_features import (
    compute_physics_features,
    physics_features_tensor,
    FEATURE_NAMES,
    PHYSICS_DIM,
)
from src.models.csat_model import CsatPredictor, _batch_pearsonr_penalty


# ── Physics feature correctness ────────────────────────────────────────────────

def test_feature_names_length():
    assert len(FEATURE_NAMES) == PHYSICS_DIM == 12


def test_tensor_shape():
    t = physics_features_tensor("ACDEFGHIKLMNPQRSTVWY")
    assert t.shape == (12,)
    assert t.dtype == torch.float32


def test_known_sequence():
    """FUS LCD fragment — spot-check N and faro."""
    seq = "MASNDYTQQATQSYGAAPTQTFGNNQNGANSITQNAQTATRN"
    f = compute_physics_features(seq)
    assert f["N"] == len(seq)
    # F, Y, W count: Y at 7, 15, 20 (0-indexed) — let's just check bounds
    assert 0.0 <= f["faro"] <= 1.0
    assert 0.0 <= f["kappa"] <= 1.0
    assert 0.0 <= f["mean_lambda"] <= 1.0


def test_empty_sequence():
    f = compute_physics_features("")
    assert all(v == 0.0 for v in f.values())


def test_all_charged():
    """All-charged sequence: high fcr, non-zero scd."""
    f = compute_physics_features("KDKDKDKDKDKD")
    assert f["fcr"] == pytest.approx(1.0)
    assert f["N"] == 12


def test_all_aromatic():
    """All-aromatic: faro=1, sticker_frac=1."""
    f = compute_physics_features("FYWFYWFYW")
    assert f["faro"] == pytest.approx(1.0)
    assert f["sticker_frac"] == pytest.approx(1.0)


def test_ncpr_sign():
    """More K/R than D/E → positive ncpr."""
    f = compute_physics_features("KKKRKR")
    assert f["ncpr"] > 0.0
    f2 = compute_physics_features("DDDEDE")
    assert f2["ncpr"] < 0.0


def test_feature_order():
    """Index 0 must be N — relied upon by monotonicity penalty."""
    seq = "ACDEFGHIKLM"
    t = physics_features_tensor(seq)
    assert t[0].item() == pytest.approx(len(seq))


# ── Monotonicity penalty helper ────────────────────────────────────────────────

def test_pearsonr_penalty_positive_corr():
    """Penalty > 0 when x and y are positively correlated."""
    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    y = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    p = _batch_pearsonr_penalty(x, y)
    assert p.item() > 0.9


def test_pearsonr_penalty_negative_corr():
    """Penalty = 0 when x and y are negatively correlated."""
    x = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    y = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    p = _batch_pearsonr_penalty(x, y)
    assert p.item() == pytest.approx(0.0)


def test_pearsonr_penalty_single_element():
    """Single element → zero penalty (no correlation defined)."""
    x = torch.tensor([1.0])
    y = torch.tensor([2.0])
    p = _batch_pearsonr_penalty(x, y)
    assert p.item() == pytest.approx(0.0)


# ── Model forward pass ────────────────────────────────────────────────────────

@pytest.fixture
def small_model():
    return CsatPredictor(
        physics_dim=12, esm_dim=1280, af3_dim=64,
        hidden_dim=64, dropout=0.0, lambda_mono=0.1
    ).eval()


def test_forward_physics_only(small_model):
    B = 4
    physics = torch.randn(B, 12)
    out = small_model(physics, esm_embedding=None, af3_vec=None)
    assert out.shape == (B, 1)


def test_forward_all_inputs(small_model):
    B = 4
    physics = torch.randn(B, 12)
    esm     = torch.randn(B, 1280)
    af3     = torch.randn(B, 64)
    out = small_model(physics, esm, af3)
    assert out.shape == (B, 1)


def test_loss_returns_dict(small_model):
    physics = torch.randn(8, 12)
    pred    = small_model(physics, None, None)
    target  = torch.randn(8)
    total, info = small_model.loss(pred, target, physics)
    assert "mse" in info and "mono_penalty" in info and "loss" in info
    assert total.item() >= 0.0


# ── Model monotonicity (physics-only, untrained) ───────────────────────────────
# These tests verify architecture allows learning the right direction,
# not that the untrained model is already correct.

def test_physics_features_vary_with_length():
    """Longer sequence changes feature vector — model can in principle learn N."""
    f50  = physics_features_tensor("G" * 50)
    f200 = physics_features_tensor("G" * 200)
    # N should differ (index 0)
    assert f50[0].item() == pytest.approx(50.0)
    assert f200[0].item() == pytest.approx(200.0)
    # other features may be identical for uniform seq — that's fine
    assert not torch.allclose(f50, f200)


def test_physics_features_vary_with_aromatics():
    """More aromatics → higher faro (index 1), lower mean_lambda overall."""
    seq_low  = "GGGGGGGGGG"       # no aromatics
    seq_high = "GGGGFYWGGG"       # 30% aromatic
    f_low  = compute_physics_features(seq_low)
    f_high = compute_physics_features(seq_high)
    assert f_high["faro"] > f_low["faro"]
    assert f_high["mean_lambda"] > f_low["mean_lambda"]  # F/Y/W are hydrophobic
