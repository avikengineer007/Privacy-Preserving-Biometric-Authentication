"""Node-local encrypted-at-rest storage for biometric template secret shares.

Each node stores ONLY its own share (encrypted with a node-local AES-256-GCM
key) plus minimal metadata (user_id, key_version, enrollment_timestamp).
No raw biometric samples or plaintext embeddings are ever persisted.
"""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


@dataclass(frozen=True)
class StoredShareRecord:
    """Decrypted share record returned to the local node runtime."""

    user_id: str
    key_version: int
    enrollment_timestamp: float
    share: np.ndarray  # uint64 vector in Z_(2^64)


class NodeShareStorage:
    """SQLite + AES-256-GCM encrypted-at-rest store for a single PrivBio node."""

    def __init__(
        self,
        db_path: str | Path,
        local_key: bytes | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if local_key is None:
            local_key = AESGCM.generate_key(bit_length=256)
        if len(local_key) != 32:
            raise ValueError("Node local_key must be 32 bytes (AES-256).")
        self._aesgcm = AESGCM(local_key)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS user_shares (
                    user_id TEXT PRIMARY KEY,
                    key_version INTEGER NOT NULL,
                    enrollment_timestamp REAL NOT NULL,
                    nonce BLOB NOT NULL,
                    ciphertext BLOB NOT NULL,
                    dim INTEGER NOT NULL
                )
                """)

    def enroll(
        self,
        user_id: str,
        key_version: int,
        share: np.ndarray,
        enrollment_timestamp: float | None = None,
    ) -> float:
        """Encrypt and store (or replace on re-enrollment) a user's template share."""
        share_u64 = np.ascontiguousarray(np.asarray(share, dtype=np.uint64).reshape(-1))
        ts = float(enrollment_timestamp if enrollment_timestamp is not None else time.time())
        nonce = os.urandom(12)
        aad = f"{user_id}:{key_version}".encode()
        ciphertext = self._aesgcm.encrypt(nonce, share_u64.tobytes(), aad)

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO user_shares (user_id, key_version, enrollment_timestamp, nonce, ciphertext, dim)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    key_version = excluded.key_version,
                    enrollment_timestamp = excluded.enrollment_timestamp,
                    nonce = excluded.nonce,
                    ciphertext = excluded.ciphertext,
                    dim = excluded.dim
                """,
                (user_id, int(key_version), ts, nonce, ciphertext, int(share_u64.size)),
            )
        return ts

    def get_share(self, user_id: str) -> StoredShareRecord | None:
        """Fetch and decrypt a user's template share, or return None if not enrolled."""
        cur = self._conn.execute(
            """
            SELECT user_id, key_version, enrollment_timestamp, nonce, ciphertext, dim
            FROM user_shares
            WHERE user_id = ?
            """,
            (user_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        uid, key_version, ts, nonce, ciphertext, dim = row
        aad = f"{uid}:{key_version}".encode()
        plaintext = self._aesgcm.decrypt(nonce, ciphertext, aad)
        share_arr = np.frombuffer(plaintext, dtype=np.uint64).copy()
        if share_arr.size != dim:
            raise ValueError("Corrupted share length in storage.")
        return StoredShareRecord(
            user_id=uid,
            key_version=int(key_version),
            enrollment_timestamp=float(ts),
            share=share_arr,
        )

    def revoke(self, user_id: str) -> bool:
        """Delete a user's stored share. Returns True if a record was removed."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM user_shares WHERE user_id = ?", (user_id,))
            return cur.rowcount > 0

    def list_metadata(self) -> list[dict[str, object]]:
        """Return non-sensitive metadata for all enrolled users."""
        cur = self._conn.execute(
            "SELECT user_id, key_version, enrollment_timestamp, dim FROM user_shares ORDER BY user_id"
        )
        return [
            {
                "user_id": row[0],
                "key_version": int(row[1]),
                "enrollment_timestamp": float(row[2]),
                "dim": int(row[3]),
            }
            for row in cur.fetchall()
        ]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
