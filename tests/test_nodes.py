"""Tests for Stage 4 & 5: mTLS certs, encrypted node storage, and distributed MPC auth."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from fastapi.testclient import TestClient

from crypto.cancelable import generate_user_key
from nodes.gateway import DistributedCoordinator, RateLimiter
from nodes.server import create_node_app
from nodes.storage import NodeShareStorage
from scripts.gen_certs import generate_mtls_certs


def _unit_vec(rng: np.random.Generator, dim: int = 64) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_generate_mtls_certs(tmp_path: Path) -> None:
    certs_dir = generate_mtls_certs(certs_dir=tmp_path / "certs")
    for name in (
        "ca.crt",
        "ca.key",
        "node1.crt",
        "node1.key",
        "node2.crt",
        "node3.crt",
        "client.crt",
    ):
        assert (certs_dir / name).is_file()


def test_node_storage_encrypted_at_rest(tmp_path: Path) -> None:
    db_path = tmp_path / "node0.db"
    storage = NodeShareStorage(db_path=db_path)
    share = np.array([111111111, 222222222, 333333333, 444444444], dtype=np.uint64)
    storage.enroll(user_id="alice", key_version=1, share=share)

    rec = storage.get_share("alice")
    assert rec is not None
    assert rec.user_id == "alice"
    assert rec.key_version == 1
    assert np.array_equal(rec.share, share)

    # Raw SQLite file must not contain plaintext share bytes
    conn = sqlite3.connect(str(db_path))
    ct_blob = conn.execute("SELECT ciphertext FROM user_shares WHERE user_id='alice'").fetchone()[0]
    conn.close()
    assert share.tobytes() not in ct_blob

    # Wrong local key cannot decrypt
    other_storage = NodeShareStorage(db_path=db_path, local_key=b"\x01" * 32)
    with pytest.raises(InvalidTag):
        other_storage.get_share("alice")

    assert storage.revoke("alice") is True
    assert storage.get_share("alice") is None
    storage.close()
    other_storage.close()


def test_distributed_enroll_auth_replay_and_rate_limit(tmp_path: Path) -> None:
    clients = [
        TestClient(create_node_app(party_id=i, db_path=tmp_path / f"node_{i}.db")) for i in range(3)
    ]
    limiter = RateLimiter(max_attempts=3, window_seconds=60.0, lockout_seconds=60.0)
    coord = DistributedCoordinator(
        node_clients=clients,
        dim=64,
        threshold=0.55,
        mode="phase_b_bit",
        rate_limiter=limiter,
    )

    rng = np.random.default_rng(7)
    alice_enroll = _unit_vec(rng, 64)
    alice_key = generate_user_key()
    coord.enroll_embedding("alice", alice_enroll, user_key=alice_key, key_version=1)

    # Genuine probe -> accepted
    alice_probe = alice_enroll + rng.normal(scale=0.05, size=64).astype(np.float32)
    alice_probe = (alice_probe / np.linalg.norm(alice_probe)).astype(np.float32)
    dec = coord.authenticate_embedding("alice", alice_probe, user_key=alice_key, nonce="nonce-1")
    assert dec.accepted is True
    assert dec.mode == "phase_b_bit"

    # Replay of same nonce -> rejected (HTTP 409)
    with pytest.raises(Exception) as exc_info:
        coord.authenticate_embedding("alice", alice_probe, user_key=alice_key, nonce="nonce-1")
    assert "409" in str(exc_info.value) or "Replay" in str(exc_info.value)

    # Impostor probe -> rejected
    impostor = -alice_enroll
    dec_imp = coord.authenticate_embedding("alice", impostor, user_key=alice_key, nonce="nonce-2")
    assert dec_imp.accepted is False

    # Rate limit triggers 429 after max_attempts=3
    with pytest.raises(Exception) as rate_exc:
        coord.authenticate_embedding("alice", impostor, user_key=alice_key, nonce="nonce-3")
    assert "429" in str(rate_exc.value)

    # Revocation removes shares
    coord.revoke_user("alice")
    for c in clients:
        meta = c.get("/metadata").json()
        assert meta["users"] == []
