import hashlib
import numpy as np
import pytest

from baselines.original import (
    threshold_image, sha256_binary, rule150, rule150_rank,
    shamir_split_byte, shamir_recover_byte, split_matrix, recover_matrix,
)


def test_thresholding_loses_grayscale_information():
    original = np.array([[0, 64, 127, 128, 200, 255]], dtype=np.uint8)
    binary = threshold_image(original, 128)
    reconstructed = binary * 255
    assert not np.array_equal(original, reconstructed)
    assert binary.tolist() == [[0, 0, 0, 1, 1, 1]]


def test_sha256_detects_changed_binary_data():
    a = np.array([[0, 1, 0, 1]], dtype=np.uint8)
    b = np.array([[0, 1, 1, 1]], dtype=np.uint8)
    assert sha256_binary(a) != sha256_binary(b)


def test_rule150_is_not_invertible_for_every_width():
    # Under row-wise null boundaries, width 2 is singular.
    assert rule150_rank(2) < 2
    assert rule150_rank(3) == 3


def test_rule150_transformation_is_binary_and_shape_preserving():
    a = np.random.default_rng(7).integers(0, 2, size=(5, 7), dtype=np.uint8)
    b = rule150(a)
    assert b.shape == a.shape
    assert set(np.unique(b)).issubset({0, 1})


def test_shamir_recovers_byte_values_including_high_bytes():
    for secret in [0, 1, 127, 250, 251, 252, 253, 254, 255]:
        shares = shamir_split_byte(secret, n=5, k=3)
        assert shamir_recover_byte(shares[:3]) == secret
        assert shamir_recover_byte([shares[0], shares[2], shares[4]]) == secret


def test_matrix_shares_reconstruct_exactly():
    matrix = np.random.default_rng(10).integers(0, 2, size=(4, 4), dtype=np.uint8)
    shares = split_matrix(matrix, n=5, k=3)
    recovered = recover_matrix([(1, shares[0]), (3, shares[2]), (5, shares[4])], k=3)
    assert np.array_equal(matrix, recovered)


def test_insufficient_shares_rejected():
    matrix = np.zeros((2, 2), dtype=np.uint8)
    shares = split_matrix(matrix, n=5, k=3)
    with pytest.raises(ValueError):
        recover_matrix([(1, shares[0]), (2, shares[1])], k=3)


def test_duplicate_indices_rejected():
    matrix = np.zeros((2, 2), dtype=np.uint8)
    shares = split_matrix(matrix, n=5, k=3)
    with pytest.raises(ValueError):
        recover_matrix([(1, shares[0]), (1, shares[1]), (3, shares[2])], k=3)
