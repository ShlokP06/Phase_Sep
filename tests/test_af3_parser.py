import numpy as np
import pytest
from src.features.af3_parser import (
    compute_distance_matrix,
    compute_contact_map,
)


@pytest.fixture
def ca_coords():
    # simple chain along x-axis, spacing = 3.8 Å (typical Cα–Cα)
    n = 10
    coords = np.zeros((n, 3), dtype=np.float32)
    coords[:, 0] = np.arange(n) * 3.8
    return coords


def test_distance_matrix_shape(ca_coords):
    d = compute_distance_matrix(ca_coords)
    assert d.shape == (10, 10)


def test_distance_matrix_diagonal(ca_coords):
    d = compute_distance_matrix(ca_coords)
    np.testing.assert_allclose(np.diag(d), 0.0, atol=1e-5)


def test_distance_matrix_symmetry(ca_coords):
    d = compute_distance_matrix(ca_coords)
    np.testing.assert_allclose(d, d.T, atol=1e-5)


def test_distance_matrix_nearest_neighbour(ca_coords):
    d = compute_distance_matrix(ca_coords)
    # adjacent residues are 3.8 Å apart
    np.testing.assert_allclose(d[0, 1], 3.8, atol=1e-4)


def test_contact_map_shape(ca_coords):
    d = compute_distance_matrix(ca_coords)
    c = compute_contact_map(d, threshold=8.0)
    assert c.shape == (10, 10)


def test_contact_map_diagonal(ca_coords):
    d = compute_distance_matrix(ca_coords)
    c = compute_contact_map(d, threshold=8.0)
    # self-contacts should all be 1 (distance = 0 < 8)
    np.testing.assert_array_equal(np.diag(c), 1.0)


def test_contact_map_threshold(ca_coords):
    d = compute_distance_matrix(ca_coords)
    # with threshold 1.0 only self-contacts should remain
    c = compute_contact_map(d, threshold=1.0)
    np.testing.assert_array_equal(c, np.eye(10, dtype=np.float32))


def test_contact_map_binary(ca_coords):
    d = compute_distance_matrix(ca_coords)
    c = compute_contact_map(d)
    assert set(np.unique(c)).issubset({0.0, 1.0})
