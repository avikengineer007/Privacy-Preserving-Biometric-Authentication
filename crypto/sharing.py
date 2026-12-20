"""Stage 3: Additive secret sharing over Z_(2^64) and Shamir t-of-N sharing over F_p."""

from __future__ import annotations

import os
import secrets
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Mersenne prime M_127 = 2^127 - 1, strictly larger than 2^64 for lossless ring embedding.
SHAMIR_PRIME: int = (1 << 127) - 1


def _random_uint64_array(shape: tuple[int, ...]) -> np.ndarray:
    """Sample a uniformly random uint64 array of ``shape`` using OS CSPRNG."""
    count = int(np.prod(shape))
    raw = os.urandom(count * 8)
    return np.frombuffer(raw, dtype=np.uint64).reshape(shape).copy()


def additive_share_ring(secret: np.ndarray, n_parties: int = 3) -> list[np.ndarray]:
    """Split a uint64 vector/array into ``n_parties`` additive shares over Z_(2^64).

    Any ``n_parties - 1`` shares are uniformly random and statistically
    independent of ``secret``.
    """
    if n_parties < 2:
        raise ValueError("n_parties must be >= 2.")
    secret_u64 = np.asarray(secret, dtype=np.uint64)
    shares: list[np.ndarray] = [
        _random_uint64_array(secret_u64.shape) for _ in range(n_parties - 1)
    ]

    acc = np.zeros(secret_u64.shape, dtype=np.uint64)
    for share in shares:
        acc = acc + share  # uint64 wraps mod 2^64
    last_share = secret_u64 - acc
    shares.append(last_share)
    return shares


def additive_reconstruct_ring(shares: Sequence[np.ndarray]) -> np.ndarray:
    """Reconstruct a uint64 vector/array from all ``n_parties`` additive shares over Z_(2^64)."""
    if len(shares) < 2:
        raise ValueError("At least 2 shares are required for reconstruction.")
    acc = np.zeros(np.asarray(shares[0], dtype=np.uint64).shape, dtype=np.uint64)
    for share in shares:
        acc = acc + np.asarray(share, dtype=np.uint64)
    return acc


@dataclass(frozen=True)
class ShamirShare:
    """A single party's Shamir share for a vector of field elements."""

    party_id: int  # 1-indexed evaluation point x in [1, n_parties]
    values: tuple[int, ...]


def _eval_poly(coeffs: Sequence[int], x: int, prime: int) -> int:
    """Evaluate polynomial at ``x`` mod ``prime`` using Horner's method."""
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % prime
    return acc


def shamir_share_vector(
    secret_ring: np.ndarray,
    threshold: int = 2,
    n_parties: int = 3,
    prime: int = SHAMIR_PRIME,
) -> list[ShamirShare]:
    """Split a 1D uint64 vector into ``n_parties`` Shamir shares with threshold ``threshold``."""
    if threshold < 2:
        raise ValueError("threshold must be >= 2.")
    if n_parties < threshold:
        raise ValueError("n_parties must be >= threshold.")
    vec = np.asarray(secret_ring, dtype=np.uint64).reshape(-1)

    party_values: list[list[int]] = [[] for _ in range(n_parties)]
    for val in vec.tolist():
        if val >= prime:
            raise ValueError("Secret element exceeds prime field modulus.")
        coeffs = [int(val)] + [secrets.randbelow(prime) for _ in range(threshold - 1)]
        for party_idx in range(n_parties):
            x = party_idx + 1
            party_values[party_idx].append(_eval_poly(coeffs, x, prime))

    return [
        ShamirShare(party_id=idx + 1, values=tuple(vals)) for idx, vals in enumerate(party_values)
    ]


def shamir_reconstruct_vector(
    shares: Sequence[ShamirShare],
    prime: int = SHAMIR_PRIME,
) -> np.ndarray:
    """Reconstruct a 1D uint64 vector from >= ``threshold`` Shamir shares via Lagrange at x=0."""
    if len(shares) < 2:
        raise ValueError("At least 2 Shamir shares are required.")
    xs = [s.party_id for s in shares]
    if len(set(xs)) != len(xs):
        raise ValueError("Duplicate party_id in Shamir shares.")
    dim = len(shares[0].values)
    for s in shares:
        if len(s.values) != dim:
            raise ValueError("All Shamir shares must have the same vector dimension.")

    # Precompute Lagrange basis coefficients lambda_i = prod_{j!=i} (-x_j) / (x_i - x_j) mod p
    lambdas: list[int] = []
    for i, x_i in enumerate(xs):
        num = 1
        den = 1
        for j, x_j in enumerate(xs):
            if i == j:
                continue
            num = (num * (-x_j)) % prime
            den = (den * (x_i - x_j)) % prime
        lambdas.append((num * pow(den, -1, prime)) % prime)

    out = np.empty(dim, dtype=np.uint64)
    for k in range(dim):
        secret_k = 0
        for i, share in enumerate(shares):
            secret_k = (secret_k + share.values[k] * lambdas[i]) % prime
        out[k] = np.uint64(secret_k)
    return out
