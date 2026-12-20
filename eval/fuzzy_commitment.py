"""Stage 6: Fuzzy Commitment baseline on binarized embeddings with Reed-Solomon ECC."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass

import numpy as np

# GF(2^8) with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256


def _init_gf256() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf256()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("GF(2^8) division by zero")
    if a == 0:
        return 0
    return _GF_EXP[(_GF_LOG[a] + 255 - _GF_LOG[b]) % 255]


def _gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    res = [0] * (len(p) + len(q) - 1)
    for j, qj in enumerate(q):
        for i, pi in enumerate(p):
            res[i + j] ^= _gf_mul(pi, qj)
    return res


def _gf_poly_eval(poly: list[int], x: int) -> int:
    y = poly[0]
    for c in poly[1:]:
        y = _gf_mul(y, x) ^ c
    return y


def _rs_generator_poly(nsym: int) -> list[int]:
    g = [1]
    for i in range(nsym):
        g = _gf_poly_mul(g, [1, _GF_EXP[i]])
    return g


def rs_encode(msg: bytes, nsym: int) -> bytes:
    """Systematic Reed-Solomon encoder over GF(2^8) adding ``nsym`` parity bytes."""
    gen = _rs_generator_poly(nsym)
    out = list(msg) + [0] * nsym
    for i in range(len(msg)):
        coef = out[i]
        if coef != 0:
            for j in range(1, len(gen)):
                out[i + j] ^= _gf_mul(gen[j], coef)
    return msg + bytes(out[len(msg) :])


def rs_decode(codeword: bytes, nsym: int) -> bytes | None:
    """Decode Reed-Solomon codeword over GF(2^8); returns original message or None on failure."""
    msg_len = len(codeword) - nsym
    if msg_len <= 0:
        raise ValueError("Codeword too short for nsym.")
    cw = list(codeword)
    synd = [_gf_poly_eval(cw, _GF_EXP[i]) for i in range(nsym)]
    if max(synd) == 0:
        return bytes(cw[:msg_len])

    # Berlekamp-Massey in ascending power order: err_loc[0] = 1
    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = synd[i]
        for j in range(1, len(err_loc)):
            delta ^= _gf_mul(err_loc[j], synd[i - j])
        old_loc = [0] + old_loc
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [_gf_mul(c, delta) for c in old_loc]
                old_loc = [_gf_mul(c, _gf_div(1, delta)) for c in err_loc]
                err_loc = new_loc
            for j in range(len(old_loc)):
                err_loc[j] ^= _gf_mul(delta, old_loc[j])

    errs = len(err_loc) - 1
    if errs == 0 or errs * 2 > nsym:
        return None

    def _eval_asc(poly: list[int], x: int) -> int:
        res = 0
        x_pow = 1
        for coef in poly:
            res ^= _gf_mul(coef, x_pow)
            x_pow = _gf_mul(x_pow, x)
        return res

    # Chien search: find positions p in [0, n-1] where Lambda(alpha^(-(n-1-p))) == 0
    n = len(cw)
    err_pos: list[int] = []
    for p in range(n):
        power = n - 1 - p
        x_inv = _GF_EXP[(255 - (power % 255)) % 255]
        if _eval_asc(err_loc, x_inv) == 0:
            err_pos.append(p)
    if len(err_pos) != errs:
        return None

    # Forney algorithm in ascending power order:
    # Omega(x) = (S(x) * Lambda(x)) mod x^nsym
    omega = [0] * nsym
    for i in range(nsym):
        for j, lj in enumerate(err_loc):
            if i + j < nsym:
                omega[i + j] ^= _gf_mul(synd[i], lj)

    # Formal derivative Lambda'(x) = sum_{odd k} Lambda[k] * x^(k-1)
    err_loc_prime = [err_loc[k] if k % 2 == 1 else 0 for k in range(1, len(err_loc))]

    for p in err_pos:
        power = n - 1 - p
        x = _GF_EXP[power % 255]
        x_inv = _GF_EXP[(255 - (power % 255)) % 255]
        y_num = _eval_asc(omega, x_inv)
        denom = _eval_asc(err_loc_prime, x_inv)
        if denom == 0:
            return None
        mag = _gf_mul(x, _gf_div(y_num, denom))
        cw[p] ^= mag

    if max(_gf_poly_eval(cw, _GF_EXP[i]) for i in range(nsym)) != 0:
        return None
    return bytes(cw[:msg_len])


def binarize_embedding(embedding: np.ndarray) -> bytes:
    """Binarize a float embedding via sign(x) and pack into bytes."""
    bits = (np.asarray(embedding, dtype=np.float32).reshape(-1) >= 0.0).astype(np.uint8)
    if bits.size % 8 != 0:
        pad = 8 - (bits.size % 8)
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


@dataclass(frozen=True)
class FuzzyCommitmentRecord:
    """Stored helper data W and cryptographic commitment hash H(K)."""

    helper_data: bytes
    key_hash: bytes
    key_len: int
    nsym: int


class FuzzyCommitmentScheme:
    """Juels-Wattenberg Fuzzy Commitment baseline using Reed-Solomon over GF(2^8)."""

    def __init__(self, embedding_dim: int = 512, key_bytes: int = 8) -> None:
        self.embedding_dim = embedding_dim
        self.codeword_bytes = (embedding_dim + 7) // 8
        if key_bytes >= self.codeword_bytes:
            raise ValueError("key_bytes must be smaller than codeword_bytes.")
        self.key_bytes = key_bytes
        self.nsym = self.codeword_bytes - key_bytes

    def enroll(self, embedding: np.ndarray) -> FuzzyCommitmentRecord:
        """Bind a random secret key to the binarized embedding."""
        b = binarize_embedding(embedding)
        key = secrets.token_bytes(self.key_bytes)
        codeword = rs_encode(key, nsym=self.nsym)
        helper = bytes(x ^ y for x, y in zip(codeword, b, strict=True))
        key_hash = hashlib.sha256(key).digest()
        return FuzzyCommitmentRecord(
            helper_data=helper,
            key_hash=key_hash,
            key_len=self.key_bytes,
            nsym=self.nsym,
        )

    def authenticate(self, probe_embedding: np.ndarray, record: FuzzyCommitmentRecord) -> bool:
        """Recover key from noisy probe and verify against commitment hash."""
        b_prime = binarize_embedding(probe_embedding)
        noisy_cw = bytes(x ^ y for x, y in zip(record.helper_data, b_prime, strict=True))
        recovered_key = rs_decode(noisy_cw, nsym=record.nsym)
        if recovered_key is None:
            return False
        return hmac.compare_digest(hashlib.sha256(recovered_key).digest(), record.key_hash)


def benchmark_fuzzy_commitment(
    enroll_embs: np.ndarray,
    probe_embs: np.ndarray,
    enroll_labels: np.ndarray,
    probe_labels: np.ndarray,
    key_bytes: int = 8,
) -> dict[str, float]:
    """Measure FAR, FRR, latency, and helper-data bytes for Fuzzy Commitment."""
    dim = int(enroll_embs.shape[1])
    fc = FuzzyCommitmentScheme(embedding_dim=dim, key_bytes=key_bytes)
    records = {
        int(lbl): fc.enroll(emb) for emb, lbl in zip(enroll_embs, enroll_labels, strict=True)
    }

    t0 = time.perf_counter()
    gen_accepts, gen_total = 0, 0
    imp_accepts, imp_total = 0, 0
    for p_emb, p_lbl in zip(probe_embs, probe_labels, strict=True):
        p_lbl_int = int(p_lbl)
        if p_lbl_int in records:
            gen_total += 1
            if fc.authenticate(p_emb, records[p_lbl_int]):
                gen_accepts += 1
        # Test against one impostor template
        for e_lbl_int, rec in records.items():
            if e_lbl_int != p_lbl_int:
                imp_total += 1
                if fc.authenticate(p_emb, rec):
                    imp_accepts += 1
                break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_auths = max(1, gen_total + imp_total)
    return {
        "frr": 1.0 - (gen_accepts / max(1, gen_total)),
        "far": imp_accepts / max(1, imp_total),
        "avg_latency_ms": elapsed_ms / total_auths,
        "bytes_per_record": float(fc.codeword_bytes + 32),
    }
