"""FastAPI node service for PrivBio distributed enrollment and MPC authentication."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from crypto.mpc import BeaverTriple, beaver_round1, beaver_round2
from nodes.storage import NodeShareStorage

logger = logging.getLogger("privbio.node")


class EnrollRequest(BaseModel):
    user_id: str
    key_version: int
    share: list[int]  # uint64 values in Z_(2^64)


class Round1Request(BaseModel):
    session_id: str
    nonce: str
    timestamp: float
    user_id: str
    probe_share: list[int]
    triple_a: list[int]
    triple_b: list[int]
    triple_c: list[int]


class Round1Response(BaseModel):
    party_id: int
    d_share: list[int]
    e_share: list[int]


class Round2Request(BaseModel):
    session_id: str
    d_open: list[int]
    e_open: list[int]


class Round2Response(BaseModel):
    party_id: int
    scalar_share: int


@dataclass
class _PendingSession:
    triple: BeaverTriple
    created_at: float


class NodeService:
    """Core node state machine (usable in-process or behind FastAPI)."""

    def __init__(
        self,
        party_id: int,
        storage: NodeShareStorage,
        nonce_ttl_seconds: float = 300.0,
        max_clock_skew_seconds: float = 120.0,
    ) -> None:
        self.party_id = party_id
        self.storage = storage
        self.nonce_ttl_seconds = nonce_ttl_seconds
        self.max_clock_skew_seconds = max_clock_skew_seconds
        self._seen_nonces: dict[str, float] = {}
        self._pending_sessions: dict[str, _PendingSession] = {}

    def _prune_expired(self, now: float) -> None:
        expired_nonces = [
            n for n, ts in self._seen_nonces.items() if now - ts > self.nonce_ttl_seconds
        ]
        for n in expired_nonces:
            del self._seen_nonces[n]
        expired_sess = [s for s, st in self._pending_sessions.items() if now - st.created_at > 60.0]
        for s in expired_sess:
            del self._pending_sessions[s]

    def enroll(self, user_id: str, key_version: int, share: list[int]) -> float:
        arr = np.array(share, dtype=np.uint64)
        ts = self.storage.enroll(user_id=user_id, key_version=key_version, share=arr)
        logger.info("Enrolled share for user_id=%s key_version=%d", user_id, key_version)
        return ts

    def revoke(self, user_id: str) -> bool:
        removed = self.storage.revoke(user_id)
        logger.info("Revoked user_id=%s removed=%s", user_id, removed)
        return removed

    def auth_round1(self, req: Round1Request) -> Round1Response:
        now = time.time()
        self._prune_expired(now)

        if abs(now - req.timestamp) > self.max_clock_skew_seconds:
            raise HTTPException(status_code=400, detail="Stale authentication timestamp.")
        if req.nonce in self._seen_nonces:
            raise HTTPException(status_code=409, detail="Replay detected: nonce already used.")

        record = self.storage.get_share(req.user_id)
        if record is None:
            raise HTTPException(status_code=404, detail="User not enrolled.")
        if len(req.probe_share) != record.share.size:
            raise HTTPException(status_code=400, detail="Probe share dimension mismatch.")

        self._seen_nonces[req.nonce] = now

        triple = BeaverTriple(
            party_id=self.party_id,
            a=np.array(req.triple_a, dtype=np.uint64),
            b=np.array(req.triple_b, dtype=np.uint64),
            c=np.array(req.triple_c, dtype=np.uint64),
        )
        probe_arr = np.array(req.probe_share, dtype=np.uint64)
        d_i, e_i = beaver_round1(record.share, probe_arr, triple)
        self._pending_sessions[req.session_id] = _PendingSession(triple=triple, created_at=now)
        return Round1Response(
            party_id=self.party_id,
            d_share=[int(v) for v in d_i.tolist()],
            e_share=[int(v) for v in e_i.tolist()],
        )

    def auth_round2(self, req: Round2Request) -> Round2Response:
        pending = self._pending_sessions.pop(req.session_id, None)
        if pending is None:
            raise HTTPException(status_code=404, detail="Unknown or expired session_id.")
        d_open = np.array(req.d_open, dtype=np.uint64)
        e_open = np.array(req.e_open, dtype=np.uint64)
        s_i = beaver_round2(d_open, e_open, pending.triple, party_id=self.party_id)
        return Round2Response(party_id=self.party_id, scalar_share=int(s_i))


def create_node_app(
    party_id: int | None = None,
    db_path: str | Path | None = None,
    local_key: bytes | None = None,
) -> FastAPI:
    """Create a FastAPI application for a single PrivBio node."""
    pid = party_id if party_id is not None else int(os.environ.get("PRIVBIO_PARTY_ID", "0"))
    db = Path(db_path or os.environ.get("PRIVBIO_DB_PATH", f"data/node_{pid}.db"))
    if local_key is None and "PRIVBIO_NODE_KEY_HEX" in os.environ:
        local_key = bytes.fromhex(os.environ["PRIVBIO_NODE_KEY_HEX"])

    storage = NodeShareStorage(db_path=db, local_key=local_key)
    service = NodeService(party_id=pid, storage=storage)
    app = FastAPI(title=f"PrivBio Node {pid}", version="0.1.0")
    app.state.service = service

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "party_id": service.party_id}

    @app.post("/enroll")
    def enroll(req: EnrollRequest) -> dict[str, object]:
        ts = service.enroll(req.user_id, req.key_version, req.share)
        return {"status": "enrolled", "party_id": service.party_id, "timestamp": ts}

    @app.delete("/revoke/{user_id}")
    def revoke(user_id: str) -> dict[str, object]:
        removed = service.revoke(user_id)
        return {"status": "revoked" if removed else "not_found", "party_id": service.party_id}

    @app.get("/metadata")
    def metadata() -> dict[str, object]:
        return {"party_id": service.party_id, "users": service.storage.list_metadata()}

    @app.post("/auth/round1", response_model=Round1Response)
    def auth_round1(req: Round1Request) -> Round1Response:
        return service.auth_round1(req)

    @app.post("/auth/round2", response_model=Round2Response)
    def auth_round2(req: Round2Request) -> Round2Response:
        return service.auth_round2(req)

    return app


app = create_node_app()
