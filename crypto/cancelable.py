"""Stage 2: Key-seeded cancelable biometric transform and 16.16 fixed-point quantization."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

FIXED_POINT_FRAC_BITS: int = 16
FIXED_POINT_SCALE: int = 1 << FIXED_POINT_FRAC_BITS  # 65536
RING_MODULUS: int = 1 << 64


def generate_user_key(n_bytes: int = 32) -> bytes:
    """Generate a cryptographically random user projection key."""
    if n_bytes < 16:
        raise ValueError("User key must be at least 16 bytes.")
    return secrets.token_bytes(n_bytes)


def derive_projection_seed(user_key: bytes, key_version: int = 1, app_id: str = "default") -> int:
    """Derive a domain-separated integer seed from ``user_key``, ``key_version``, and ``app_id``."""
    if not user_key:
        raise ValueError("user_key must be non-empty.")
    if key_version < 1:
        raise ValueError("key_version must be >= 1.")
    msg = f"privbio:cancelable:v{key_version}:{app_id}".encode()
    digest = hmac.new(user_key, msg, hashlib.sha256).digest()
    return int.from_bytes(digest, byteorder="big")


@lru_cache(maxsize=256)
def build_orthogonal_projection(
    input_dim: int,
    output_dim: int,
    seed: int,
) -> np.ndarray:
    """Build a deterministic orthogonal/semi-orthogonal projection matrix of shape (output_dim, input_dim).

    When ``output_dim == input_dim``, the returned matrix is Haar-orthogonal,
    preserving inner products and L2 norms exactly in float space.
    When ``output_dim < input_dim``, rows are orthonormal.
    """
    if output_dim <= 0 or input_dim <= 0:
        raise ValueError("Dimensions must be positive.")
    if output_dim > input_dim:
        raise ValueError("output_dim must be <= input_dim for orthonormal rows.")

    rng = np.random.Generator(np.random.PCG64(seed))
    gaussian = rng.standard_normal((input_dim, output_dim), dtype=np.float64)
    q, r = np.linalg.qr(gaussian, mode="reduced")
    # Ensure sign-canonical QR (Mezzadri 2007) for Haar uniformity
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0.0] = 1.0
    q = q * diag_sign[np.newaxis, :]
    return q.T.astype(np.float64)


def to_fixed_point(vec: np.ndarray, frac_bits: int = FIXED_POINT_FRAC_BITS) -> np.ndarray:
    """Quantize a float vector to signed 16.16 fixed-point integers (int64)."""
    scale = 1 << frac_bits
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    return np.rint(arr * scale).astype(np.int64)


def from_fixed_point(qvec: np.ndarray, frac_bits: int = FIXED_POINT_FRAC_BITS) -> np.ndarray:
    """Convert signed fixed-point integers (int64) back to float32."""
    scale = float(1 << frac_bits)
    arr = np.asarray(qvec, dtype=np.int64).reshape(-1)
    return (arr.astype(np.float64) / scale).astype(np.float32)


def int64_to_ring(qvec: np.ndarray) -> np.ndarray:
    """Embed signed int64 fixed-point values into Z_(2^64) as uint64."""
    return np.asarray(qvec, dtype=np.int64).astype(np.uint64)


def ring_to_int64(rvec: np.ndarray) -> np.ndarray:
    """Interpret Z_(2^64) uint64 elements as signed two's-complement int64."""
    return np.asarray(rvec, dtype=np.uint64).astype(np.int64)


@dataclass(frozen=True)
class CancelableConfig:
    """Configuration for the key-seeded cancelable transform."""

    input_dim: int = 512
    output_dim: int | None = None
    frac_bits: int = FIXED_POINT_FRAC_BITS


class CancelableTransform:
    """Key-seeded orthogonal random projection + 16.16 fixed-point quantization."""

    def __init__(self, config: CancelableConfig | None = None) -> None:
        self.config = config or CancelableConfig()
        self.output_dim = self.config.output_dim or self.config.input_dim

    def project_float(
        self,
        embedding: np.ndarray,
        user_key: bytes,
        key_version: int = 1,
        app_id: str = "default",
    ) -> np.ndarray:
        """Apply key-seeded orthogonal projection and L2-normalize (float32)."""
        vec = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if vec.shape[0] != self.config.input_dim:
            raise ValueError(f"Expected embedding dim {self.config.input_dim}, got {vec.shape[0]}")
        seed = derive_projection_seed(user_key=user_key, key_version=key_version, app_id=app_id)
        proj = build_orthogonal_projection(
            input_dim=self.config.input_dim,
            output_dim=self.output_dim,
            seed=seed,
        )
        transformed = proj @ vec
        norm = float(np.linalg.norm(transformed))
        if norm <= 1e-12:
            raise ValueError("Transformed vector has zero norm.")
        return (transformed / norm).astype(np.float32)

    def transform(
        self,
        embedding: np.ndarray,
        user_key: bytes,
        key_version: int = 1,
        app_id: str = "default",
    ) -> np.ndarray:
        """Project and quantize ``embedding`` into signed int64 16.16 fixed-point vector."""
        projected = self.project_float(
            embedding=embedding,
            user_key=user_key,
            key_version=key_version,
            app_id=app_id,
        )
        return to_fixed_point(projected, frac_bits=self.config.frac_bits)

    def transform_ring(
        self,
        embedding: np.ndarray,
        user_key: bytes,
        key_version: int = 1,
        app_id: str = "default",
    ) -> np.ndarray:
        """Project, quantize, and embed into Z_(2^64) (uint64)."""
        return int64_to_ring(
            self.transform(
                embedding=embedding,
                user_key=user_key,
                key_version=key_version,
                app_id=app_id,
            )
        )
