"""Tests for Stage 3: additive Z_(2^64) and Shamir t-of-N secret sharing."""

from __future__ import annotations

import numpy as np
import pytest

from crypto.cancelable import (
    CancelableConfig,
    CancelableTransform,
    from_fixed_point,
    generate_user_key,
    int64_to_ring,
    ring_to_int64,
    to_fixed_point,
)
from crypto.sharing import (
    additive_reconstruct_ring,
    additive_share_ring,
    shamir_reconstruct_vector,
    shamir_share_vector,
)


def test_additive_share_exact_reconstruction() -> None:
    rng = np.random.default_rng(123)
    vec = rng.normal(size=512).astype(np.float32)
    vec /= np.linalg.norm(vec)
    q = to_fixed_point(vec)
    ring_secret = int64_to_ring(q)

    for n_parties in (2, 3, 5):
        shares = additive_share_ring(ring_secret, n_parties=n_parties)
        assert len(shares) == n_parties
        recovered = additive_reconstruct_ring(shares)
        assert np.array_equal(recovered, ring_secret)
        recovered_f = from_fixed_point(ring_to_int64(recovered))
        assert float(np.max(np.abs(vec - recovered_f))) < 1e-4


def test_additive_t_minus_1_shares_statistically_independent() -> None:
    """Chi-square uniformity check on low bytes of t-1 additive shares for a constant secret."""
    # All-zero or constant secret should still produce uniform shares
    secret = np.full(4096, 0x0123456789ABCDEF, dtype=np.uint64)
    shares = additive_share_ring(secret, n_parties=3)

    # Check any 2-of-3 shares (sum of 2 shares is also uniform)
    for subset in ([shares[0]], [shares[1]], [shares[2]], [shares[0] + shares[1]]):
        arr = subset[0]
        # Test low byte (256 bins) uniformity with chi-square statistic
        low_bytes = (arr & np.uint64(0xFF)).astype(np.int64)
        counts = np.bincount(low_bytes, minlength=256)
        expected = len(low_bytes) / 256.0
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        # df = 255; 99.9% upper critical value is ~331
        assert chi2 < 340.0, f"Share failed chi-square uniformity: chi2={chi2:.2f}"


def test_shamir_threshold_reconstruction_and_secrecy() -> None:
    rng = np.random.default_rng(77)
    vec = rng.normal(size=64).astype(np.float32)
    vec /= np.linalg.norm(vec)
    ring_secret = int64_to_ring(to_fixed_point(vec))

    shares = shamir_share_vector(ring_secret, threshold=2, n_parties=3)
    assert len(shares) == 3

    # Any 2 of 3 reconstructs exact secret
    for pair in ([shares[0], shares[1]], [shares[0], shares[2]], [shares[1], shares[2]]):
        rec = shamir_reconstruct_vector(pair)
        assert np.array_equal(rec, ring_secret)

    # Single share (t-1 = 1) reveals nothing: low bits uniform across repeated sharings
    low_bytes = []
    fixed_secret = np.array([42], dtype=np.uint64)
    for _ in range(1000):
        s = shamir_share_vector(fixed_secret, threshold=2, n_parties=3)
        low_bytes.append(s[0].values[0] & 0xFF)
    counts = np.bincount(np.array(low_bytes), minlength=256)
    expected = 1000 / 256.0
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    assert chi2 < 340.0


def test_shamir_3_of_5_and_validation() -> None:
    secret = np.array([0, 1, (1 << 64) - 1, 123456789], dtype=np.uint64)
    shares = shamir_share_vector(secret, threshold=3, n_parties=5)
    rec = shamir_reconstruct_vector([shares[0], shares[2], shares[4]])
    assert np.array_equal(rec, secret)

    with pytest.raises(ValueError):
        shamir_share_vector(secret, threshold=1, n_parties=3)
    with pytest.raises(ValueError):
        shamir_share_vector(secret, threshold=4, n_parties=3)
    with pytest.raises(ValueError):
        shamir_reconstruct_vector([shares[0], shares[0]])
    with pytest.raises(ValueError):
        shamir_share_vector(np.array([10], dtype=np.uint64), threshold=2, n_parties=3, prime=7)


def test_cancelable_plus_sharing_roundtrip() -> None:
    rng = np.random.default_rng(5)
    emb = rng.normal(size=128).astype(np.float32)
    emb /= np.linalg.norm(emb)

    ct = CancelableTransform(CancelableConfig(input_dim=128))
    key = generate_user_key()
    ring_template = ct.transform_ring(emb, user_key=key)

    shares = additive_share_ring(ring_template, n_parties=3)
    rec_ring = additive_reconstruct_ring(shares)
    rec_float = from_fixed_point(ring_to_int64(rec_ring))
    orig_proj = ct.project_float(emb, user_key=key)

    assert float(np.max(np.abs(rec_float - orig_proj))) < 1e-4
