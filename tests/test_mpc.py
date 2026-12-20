"""Tests for Stage 5: Beaver-triple MPC inner product and Phase A/B anti-leak comparison."""

from __future__ import annotations

import numpy as np

from crypto.cancelable import CancelableConfig, CancelableTransform, generate_user_key
from crypto.mpc import (
    beaver_round1,
    generate_beaver_triples,
    mpc_inner_product_shares,
    quantize_threshold_decision,
    reconstruct_inner_product,
    secure_threshold_compare_shares,
)
from crypto.sharing import additive_share_ring


def _unit_vec(rng: np.random.Generator, dim: int = 128) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_beaver_inner_product_matches_plaintext() -> None:
    rng = np.random.default_rng(11)
    dim = 128
    ct = CancelableTransform(CancelableConfig(input_dim=dim))
    key = generate_user_key()

    x = _unit_vec(rng, dim)
    y = x + rng.normal(scale=0.1, size=dim).astype(np.float32)
    y = (y / np.linalg.norm(y)).astype(np.float32)

    x_ring = ct.transform_ring(x, user_key=key)
    y_ring = ct.transform_ring(y, user_key=key)

    x_shares = additive_share_ring(x_ring, n_parties=3)
    y_shares = additive_share_ring(y_ring, n_parties=3)
    triples = generate_beaver_triples(dim=dim, n_parties=3)

    scalar_shares = mpc_inner_product_shares(x_shares, y_shares, triples)
    mpc_score = reconstruct_inner_product(scalar_shares)
    plain_score = float(np.dot(x, y))

    assert abs(mpc_score - plain_score) < 1e-3


def test_beaver_round1_masks_shares() -> None:
    dim = 1024
    x_ring = np.full(dim, 123456, dtype=np.uint64)
    y_ring = np.full(dim, 654321, dtype=np.uint64)
    x_shares = additive_share_ring(x_ring, n_parties=3)
    y_shares = additive_share_ring(y_ring, n_parties=3)
    triples = generate_beaver_triples(dim=dim, n_parties=3)

    d_i, e_i = beaver_round1(x_shares[0], y_shares[0], triples[0])
    # Low bytes of masked shares should be uniform (chi-square < 340)
    for arr in (d_i, e_i):
        low = (arr & np.uint64(0xFF)).astype(np.int64)
        counts = np.bincount(low, minlength=256)
        expected = dim / 256.0
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        assert chi2 < 340.0


def test_phase_a_quantize_threshold_decision() -> None:
    accept, bin_idx = quantize_threshold_decision(score=0.72, threshold=0.5, n_bins=4)
    assert accept is True
    assert 0 <= bin_idx < 4

    reject, bin_idx_low = quantize_threshold_decision(score=0.10, threshold=0.5, n_bins=4)
    assert reject is False
    assert bin_idx_low < bin_idx


def test_phase_b_secure_threshold_compare_shares() -> None:
    rng = np.random.default_rng(33)
    dim = 64
    ct = CancelableTransform(CancelableConfig(input_dim=dim))
    key = generate_user_key()

    x = _unit_vec(rng, dim)
    genuine = x + rng.normal(scale=0.05, size=dim).astype(np.float32)
    genuine = (genuine / np.linalg.norm(genuine)).astype(np.float32)
    impostor = -x  # cosine similarity = -1.0

    x_sh = additive_share_ring(ct.transform_ring(x, key), n_parties=3)
    g_sh = additive_share_ring(ct.transform_ring(genuine, key), n_parties=3)
    i_sh = additive_share_ring(ct.transform_ring(impostor, key), n_parties=3)

    gen_scores = mpc_inner_product_shares(x_sh, g_sh, generate_beaver_triples(dim, 3))
    imp_scores = mpc_inner_product_shares(x_sh, i_sh, generate_beaver_triples(dim, 3))

    assert secure_threshold_compare_shares(gen_scores, threshold=0.6) is True
    assert secure_threshold_compare_shares(imp_scores, threshold=0.6) is False
    assert secure_threshold_compare_shares(imp_scores, threshold=-0.5) is False
