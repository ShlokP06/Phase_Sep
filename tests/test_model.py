import torch
import pytest
from src.models.csat_model import CsatPredictor
from src.models.af3_encoder import AF3StructureEncoder


@pytest.fixture
def batch_size():
    return 4


@pytest.fixture
def esm_dim():
    return 1280


@pytest.fixture
def af3_dim():
    return 64


def test_csat_predictor_output_shape(batch_size, esm_dim, af3_dim):
    model = CsatPredictor(esm_dim=esm_dim, af3_dim=af3_dim, hidden_dim=128, dropout=0.0)
    esm = torch.randn(batch_size, esm_dim)
    af3 = torch.randn(batch_size, af3_dim)
    out = model(esm, af3)
    assert out.shape == (batch_size, 1)


def test_csat_predictor_output_dtype(batch_size, esm_dim, af3_dim):
    model = CsatPredictor(esm_dim=esm_dim, af3_dim=af3_dim)
    out = model(torch.randn(batch_size, esm_dim), torch.randn(batch_size, af3_dim))
    assert out.dtype == torch.float32


def test_csat_predictor_no_nan(batch_size, esm_dim, af3_dim):
    model = CsatPredictor(esm_dim=esm_dim, af3_dim=af3_dim)
    out = model(torch.randn(batch_size, esm_dim), torch.randn(batch_size, af3_dim))
    assert not torch.isnan(out).any()


def test_af3_encoder_output_shape(batch_size, af3_dim):
    N = 50
    encoder = AF3StructureEncoder(af3_dim=af3_dim)
    feat = {
        "plddt": torch.rand(batch_size, N),
        "contact_map": torch.randint(0, 2, (batch_size, N, N)).float(),
    }
    out = encoder(feat)
    assert out.shape == (batch_size, af3_dim)


def test_af3_encoder_unbatched(af3_dim):
    N = 30
    encoder = AF3StructureEncoder(af3_dim=af3_dim)
    feat = {
        "plddt": torch.rand(N),
        "contact_map": torch.randint(0, 2, (N, N)).float(),
    }
    out = encoder(feat)
    assert out.shape == (1, af3_dim)


def test_af3_encoder_no_nan(batch_size, af3_dim):
    N = 40
    encoder = AF3StructureEncoder(af3_dim=af3_dim)
    feat = {
        "plddt": torch.rand(batch_size, N),
        "contact_map": torch.randint(0, 2, (batch_size, N, N)).float(),
    }
    out = encoder(feat)
    assert not torch.isnan(out).any()


def test_full_pipeline(batch_size, esm_dim, af3_dim):
    N = 60
    encoder = AF3StructureEncoder(af3_dim=af3_dim)
    model = CsatPredictor(esm_dim=esm_dim, af3_dim=af3_dim)

    esm = torch.randn(batch_size, esm_dim)
    feat = {
        "plddt": torch.rand(batch_size, N),
        "contact_map": torch.randint(0, 2, (batch_size, N, N)).float(),
    }
    af3_vec = encoder(feat)
    out = model(esm, af3_vec)
    assert out.shape == (batch_size, 1)
    assert not torch.isnan(out).any()
