"""Stage 5: Secure MPC inner product (Beaver triples) and anti-leak Phase A & B."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from crypto.cancelable import FIXED_POINT_FRAC_BITS
from crypto.sharing import additive_reconstruct_ring, additive_share_ring


@dataclass(frozen=True)
class BeaverTriple:
    """One party's additive shares of a Beaver triple (a, b, c) over Z_(2^64)^d."""

    party_id: int
    a: np.ndarray  # uint64
    b: np.ndarray  # uint64
    c: np.ndarray  # uint64


def generate_beaver_triples(dim: int, n_parties: int = 3) -> list[BeaverTriple]:
    """Trusted-dealer offline phase: generate additive shares of (a, b, c=a*b) mod 2^64.

    See SECURITY_NOTES.md for the path to OT-based triple generation.
    """
    if dim <= 0:
        raise ValueError("dim must be positive.")
    if n_parties < 2:
        raise ValueError("n_parties must be >= 2.")

    a = np.frombuffer(os.urandom(dim * 8), dtype=np.uint64).copy()
    b = np.frombuffer(os.urandom(dim * 8), dtype=np.uint64).copy()
    c = a * b  # uint64 elementwise product mod 2^64

    a_shares = additive_share_ring(a, n_parties=n_parties)
    b_shares = additive_share_ring(b, n_parties=n_parties)
    c_shares = additive_share_ring(c, n_parties=n_parties)

    return [
        BeaverTriple(party_id=i, a=a_shares[i], b=b_shares[i], c=c_shares[i])
        for i in range(n_parties)
    ]


def beaver_round1(
    x_share: np.ndarray,
    y_share: np.ndarray,
    triple: BeaverTriple,
) -> tuple[np.ndarray, np.ndarray]:
    """Party local Round 1: compute masked shares d_i = x_i - a_i, e_i = y_i - b_i mod 2^64."""
    x_u64 = np.asarray(x_share, dtype=np.uint64)
    y_u64 = np.asarray(y_share, dtype=np.uint64)
    d_i = x_u64 - triple.a
    e_i = y_u64 - triple.b
    return d_i, e_i


def beaver_round2(
    d_open: np.ndarray,
    e_open: np.ndarray,
    triple: BeaverTriple,
    party_id: int,
) -> np.uint64:
    """Party local Round 2: compute scalar inner-product share s_i over Z_(2^64)."""
    z_i = triple.c + d_open * triple.b + e_open * triple.a
    if party_id == 0:
        z_i = z_i + d_open * e_open
    # Sum elementwise mod 2^64
    return np.uint64(np.sum(z_i, dtype=np.uint64))


def mpc_inner_product_shares(
    x_shares: Sequence[np.ndarray],
    y_shares: Sequence[np.ndarray],
    triples: Sequence[BeaverTriple],
) -> list[np.uint64]:
    """Execute 2-round Beaver inner product across N parties, returning scalar shares."""
    n_parties = len(x_shares)
    if not (len(y_shares) == n_parties == len(triples)):
        raise ValueError("Mismatched number of parties across shares and triples.")

    r1 = [beaver_round1(x_shares[i], y_shares[i], triples[i]) for i in range(n_parties)]
    d_open = additive_reconstruct_ring([item[0] for item in r1])
    e_open = additive_reconstruct_ring([item[1] for item in r1])

    return [beaver_round2(d_open, e_open, triples[i], party_id=i) for i in range(n_parties)]


def reconstruct_inner_product(
    scalar_shares: Sequence[np.uint64],
    frac_bits: int = FIXED_POINT_FRAC_BITS,
) -> float:
    """Reconstruct signed fixed-point inner product from scalar shares."""
    total_u64 = 0
    for s in scalar_shares:
        total_u64 = (total_u64 + int(s)) & 0xFFFFFFFFFFFFFFFF
    signed_val = int(np.int64(np.uint64(total_u64)))
    return float(signed_val) / float(1 << (2 * frac_bits))


def quantize_threshold_decision(
    score: float,
    threshold: float,
    n_bins: int = 4,
) -> tuple[bool, int]:
    """Phase A anti-leak: return only (accept, coarse_bin) instead of continuous score."""
    accept = score >= threshold
    clamped = max(-1.0, min(1.0, score))
    bin_idx = int(((clamped + 1.0) / 2.0) * n_bins)
    bin_idx = min(n_bins - 1, max(0, bin_idx))
    return accept, bin_idx


# ---------------------------------------------------------------------------
# Phase B (Stretch): Bit-decomposition secure comparison over F_2 Beaver triples
# ---------------------------------------------------------------------------


def _xor_share_bits(bit_val: int, n_parties: int) -> list[int]:
    """Split a single bit {0,1} into n_parties XOR shares."""
    shares = [int.from_bytes(os.urandom(1), "big") & 1 for _ in range(n_parties - 1)]
    last = bit_val & 1
    for s in shares:
        last ^= s
    shares.append(last)
    return shares


def _mpc_and_bit(
    u_shares: Sequence[int],
    v_shares: Sequence[int],
    n_parties: int,
) -> list[int]:
    """Compute XOR-shares of (u AND v) using a fresh F_2 Beaver triple."""
    a = int.from_bytes(os.urandom(1), "big") & 1
    b = int.from_bytes(os.urandom(1), "big") & 1
    c = a & b
    a_sh = _xor_share_bits(a, n_parties)
    b_sh = _xor_share_bits(b, n_parties)
    c_sh = _xor_share_bits(c, n_parties)

    d_open = 0
    e_open = 0
    for i in range(n_parties):
        d_open ^= u_shares[i] ^ a_sh[i]
        e_open ^= v_shares[i] ^ b_sh[i]

    out: list[int] = []
    for i in range(n_parties):
        z_i = c_sh[i] ^ (d_open & b_sh[i]) ^ (e_open & a_sh[i])
        if i == 0:
            z_i ^= d_open & e_open
        out.append(z_i & 1)
    return out


def _mpc_add_64_bits(
    u_bits_per_party: list[list[int]],
    v_bits_per_party: list[list[int]],
    n_parties: int,
) -> list[list[int]]:
    """Ripple-carry 64-bit adder over XOR-shared bits mod 2^64."""
    sum_bits_per_party: list[list[int]] = [[0] * 64 for _ in range(n_parties)]
    carry = [0] * n_parties

    for bit_idx in range(64):
        u = [u_bits_per_party[i][bit_idx] for i in range(n_parties)]
        v = [v_bits_per_party[i][bit_idx] for i in range(n_parties)]
        u_xor_v = [u[i] ^ v[i] for i in range(n_parties)]

        for i in range(n_parties):
            sum_bits_per_party[i][bit_idx] = u_xor_v[i] ^ carry[i]

        if bit_idx < 63:
            uv = _mpc_and_bit(u, v, n_parties)
            c_uv = _mpc_and_bit(carry, u_xor_v, n_parties)
            carry = [uv[i] ^ c_uv[i] for i in range(n_parties)]

    return sum_bits_per_party


def secure_threshold_compare_shares(
    scalar_shares: Sequence[np.uint64],
    threshold: float,
    frac_bits: int = FIXED_POINT_FRAC_BITS,
) -> bool:
    """Phase B: Secure bit-decomposition comparison on shares; reveals ONLY accept/reject bit.

    Evaluates ``sum(scalar_shares) - threshold_scaled >= 0`` in two's complement
    over Z_(2^64) by extracting only the MSB (sign bit) via F_2 Beaver triples.
    """
    n_parties = len(scalar_shares)
    if n_parties < 2:
        raise ValueError("At least 2 parties required.")

    thresh_scaled = int(round(threshold * float(1 << (2 * frac_bits))))
    delta_shares = [int(s) & 0xFFFFFFFFFFFFFFFF for s in scalar_shares]
    delta_shares[0] = (delta_shares[0] - thresh_scaled) & 0xFFFFFFFFFFFFFFFF

    # Each party XOR-shares the 64 bits of its own delta_i
    party_operands: list[list[list[int]]] = []
    for i in range(n_parties):
        val = int(delta_shares[i])
        bits_shared: list[list[int]] = [[0] * 64 for _ in range(n_parties)]
        for b in range(64):
            b_shares = _xor_share_bits((val >> b) & 1, n_parties)
            for p in range(n_parties):
                bits_shared[p][b] = b_shares[p]
        party_operands.append(bits_shared)

    acc = party_operands[0]
    for i in range(1, n_parties):
        acc = _mpc_add_64_bits(acc, party_operands[i], n_parties)

    # Reconstruct ONLY the MSB (bit 63): 0 => >= 0 (accept), 1 => < 0 (reject)
    msb = 0
    for p in range(n_parties):
        msb ^= acc[p][63]
    return msb == 0
