"""Tests for Stage 6: Reed-Solomon ECC and Fuzzy Commitment baseline."""

from __future__ import annotations

import numpy as np

from eval.fuzzy_commitment import FuzzyCommitmentScheme, rs_decode, rs_encode


def test_reed_solomon_encode_decode_with_errors() -> None:
    msg = b"privbio!"  # 8 bytes
    nsym = 16  # can correct up to 8 byte errors
    cw = bytearray(rs_encode(msg, nsym=nsym))
    # Introduce 6 byte errors
    for pos in (0, 3, 7, 11, 15, 20):
        cw[pos] ^= 0xA5
    recovered = rs_decode(bytes(cw), nsym=nsym)
    assert recovered == msg

    # Introduce 9 byte errors (> t=8) -> fails cleanly
    for pos in (1, 2, 4):
        cw[pos] ^= 0x5A
    assert rs_decode(bytes(cw), nsym=nsym) is None


def test_fuzzy_commitment_genuine_vs_impostor() -> None:
    rng = np.random.default_rng(101)
    dim = 512
    fc = FuzzyCommitmentScheme(embedding_dim=dim, key_bytes=8)

    enroll = rng.normal(size=dim).astype(np.float32)
    enroll /= np.linalg.norm(enroll)
    record = fc.enroll(enroll)

    # Genuine probe with small intra-class noise -> accepted
    genuine = enroll + rng.normal(scale=0.008, size=dim).astype(np.float32)
    genuine /= np.linalg.norm(genuine)
    assert fc.authenticate(genuine, record) is True

    # Impostor probe -> rejected
    impostor = rng.normal(size=dim).astype(np.float32)
    impostor /= np.linalg.norm(impostor)
    assert fc.authenticate(impostor, record) is False
