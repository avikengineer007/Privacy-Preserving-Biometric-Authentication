"""Gateway & rate-limiting coordinator for PrivBio distributed authentication."""

from __future__ import annotations

import os
import secrets
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from crypto.cancelable import CancelableConfig, CancelableTransform
from crypto.mpc import (
    generate_beaver_triples,
    quantize_threshold_decision,
    reconstruct_inner_product,
    secure_threshold_compare_shares,
)
from crypto.sharing import additive_reconstruct_ring, additive_share_ring


class RateLimiter:
    """Sliding-window per-user and per-IP rate limiter with temporary lockout."""

    def __init__(
        self,
        max_attempts: int = 5,
        window_seconds: float = 60.0,
        lockout_seconds: float = 120.0,
    ) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.lockout_seconds = lockout_seconds
        self._attempts: dict[str, list[float]] = defaultdict(list)
        self._locked_until: dict[str, float] = {}

    def check_and_record(self, key: str, now: float | None = None) -> None:
        """Raise HTTPException(429) if ``key`` exceeds rate limit or is locked out."""
        ts = float(now if now is not None else time.time())
        locked_until = self._locked_until.get(key, 0.0)
        if ts < locked_until:
            raise HTTPException(status_code=429, detail="Too many failed attempts; locked out.")

        recent = [t for t in self._attempts[key] if ts - t <= self.window_seconds]
        recent.append(ts)
        self._attempts[key] = recent
        if len(recent) > self.max_attempts:
            self._locked_until[key] = ts + self.lockout_seconds
            raise HTTPException(status_code=429, detail="Rate limit exceeded; locked out.")

    def reset(self, key: str) -> None:
        """Clear attempts on successful authentication."""
        self._attempts.pop(key, None)
        self._locked_until.pop(key, None)


@dataclass(frozen=True)
class AuthDecision:
    """Authentication decision returned to the client (never leaks raw score)."""

    accepted: bool
    mode: str  # "phase_a_quantized" or "phase_b_bit"
    quantized_bin: int | None = None


class DistributedCoordinator:
    """Orchestrates enrollment, revocation, and MPC auth across N node backends."""

    def __init__(
        self,
        node_clients: list[Any],  # FastAPI TestClient, httpx.Client, or NodeService
        dim: int = 512,
        threshold: float = 0.55,
        mode: str = "phase_b_bit",
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.node_clients = node_clients
        self.n_parties = len(node_clients)
        self.dim = dim
        self.threshold = threshold
        self.mode = mode
        self.rate_limiter = rate_limiter or RateLimiter()
        self.cancelable = CancelableTransform(CancelableConfig(input_dim=dim))

    def _post(self, client: Any, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = client.post(path, json=payload)
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()

    def _delete(self, client: Any, path: str) -> dict[str, Any]:
        resp = client.delete(path)
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()

    def enroll_embedding(
        self,
        user_id: str,
        embedding: np.ndarray,
        user_key: bytes,
        key_version: int = 1,
        app_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Transform embedding locally, secret-share, and distribute to N nodes."""
        ring_template = self.cancelable.transform_ring(
            embedding=embedding,
            user_key=user_key,
            key_version=key_version,
            app_id=app_id,
        )
        shares = additive_share_ring(ring_template, n_parties=self.n_parties)
        results = []
        for idx, client in enumerate(self.node_clients):
            res = self._post(
                client,
                "/enroll",
                {
                    "user_id": user_id,
                    "key_version": key_version,
                    "share": [int(v) for v in shares[idx].tolist()],
                },
            )
            results.append(res)
        return results

    def revoke_user(self, user_id: str) -> list[dict[str, Any]]:
        """Revoke a user's template shares across all nodes."""
        return [self._delete(client, f"/revoke/{user_id}") for client in self.node_clients]

    def authenticate_embedding(
        self,
        user_id: str,
        probe_embedding: np.ndarray,
        user_key: bytes,
        key_version: int = 1,
        app_id: str = "default",
        client_ip: str = "127.0.0.1",
        nonce: str | None = None,
        timestamp: float | None = None,
    ) -> AuthDecision:
        """Transform probe, secret-share, run 2-round Beaver MPC, and return accept/reject."""
        self.rate_limiter.check_and_record(f"user:{user_id}")
        self.rate_limiter.check_and_record(f"ip:{client_ip}")

        ring_probe = self.cancelable.transform_ring(
            embedding=probe_embedding,
            user_key=user_key,
            key_version=key_version,
            app_id=app_id,
        )
        probe_shares = additive_share_ring(ring_probe, n_parties=self.n_parties)
        return self.authenticate_probe_shares(
            user_id=user_id,
            probe_shares=probe_shares,
            nonce=nonce,
            timestamp=timestamp,
        )

    def authenticate_probe_shares(
        self,
        user_id: str,
        probe_shares: list[np.ndarray],
        nonce: str | None = None,
        timestamp: float | None = None,
    ) -> AuthDecision:
        """Run 2-round Beaver MPC over already-shared probe shares."""
        session_id = secrets.token_hex(16)
        req_nonce = nonce or secrets.token_hex(16)
        req_ts = float(timestamp if timestamp is not None else time.time())
        triples = generate_beaver_triples(dim=self.dim, n_parties=self.n_parties)

        r1_responses = []
        for idx, client in enumerate(self.node_clients):
            res = self._post(
                client,
                "/auth/round1",
                {
                    "session_id": session_id,
                    "nonce": req_nonce,
                    "timestamp": req_ts,
                    "user_id": user_id,
                    "probe_share": [int(v) for v in probe_shares[idx].tolist()],
                    "triple_a": [int(v) for v in triples[idx].a.tolist()],
                    "triple_b": [int(v) for v in triples[idx].b.tolist()],
                    "triple_c": [int(v) for v in triples[idx].c.tolist()],
                },
            )
            r1_responses.append(res)

        d_open = additive_reconstruct_ring(
            [np.array(r["d_share"], dtype=np.uint64) for r in r1_responses]
        )
        e_open = additive_reconstruct_ring(
            [np.array(r["e_share"], dtype=np.uint64) for r in r1_responses]
        )
        d_list = [int(v) for v in d_open.tolist()]
        e_list = [int(v) for v in e_open.tolist()]

        scalar_shares: list[np.uint64] = []
        for client in self.node_clients:
            r2 = self._post(
                client,
                "/auth/round2",
                {"session_id": session_id, "d_open": d_list, "e_open": e_list},
            )
            scalar_shares.append(np.uint64(r2["scalar_share"]))

        if self.mode == "phase_a_quantized":
            score = reconstruct_inner_product(scalar_shares)
            accepted, qbin = quantize_threshold_decision(score, self.threshold)
            return AuthDecision(accepted=accepted, mode="phase_a_quantized", quantized_bin=qbin)

        accepted = secure_threshold_compare_shares(scalar_shares, threshold=self.threshold)
        return AuthDecision(accepted=accepted, mode="phase_b_bit", quantized_bin=None)


class GatewayAuthRequest(BaseModel):
    user_id: str
    nonce: str
    timestamp: float
    probe_shares: list[list[int]]


def create_gateway_app() -> FastAPI:
    """Create a FastAPI gateway service for Docker Compose deployment."""
    node_urls = os.environ.get(
        "PRIVBIO_NODE_URLS",
        "https://node1:8001,https://node2:8002,https://node3:8003",
    ).split(",")
    ca_cert = os.environ.get("PRIVBIO_CA_CERT", "certs/ca.crt")
    client_cert = os.environ.get("PRIVBIO_CLIENT_CERT", "certs/gateway.crt")
    client_key = os.environ.get("PRIVBIO_CLIENT_KEY", "certs/gateway.key")
    dim = int(os.environ.get("PRIVBIO_DIM", "512"))
    threshold = float(os.environ.get("PRIVBIO_THRESHOLD", "0.55"))

    clients: list[httpx.Client] = []
    for url in node_urls:
        verify_opt: str | bool = ca_cert if os.path.isfile(ca_cert) else False
        cert_opt = (
            (client_cert, client_key)
            if (os.path.isfile(client_cert) and os.path.isfile(client_key))
            else None
        )
        clients.append(
            httpx.Client(base_url=url.strip(), verify=verify_opt, cert=cert_opt, timeout=10.0)
        )

    coordinator = DistributedCoordinator(node_clients=clients, dim=dim, threshold=threshold)
    app = FastAPI(title="PrivBio Gateway", version="0.1.0")
    app.state.coordinator = coordinator

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "n_parties": coordinator.n_parties}

    @app.post("/auth")
    def auth(req: GatewayAuthRequest, request: Request) -> dict[str, object]:
        client_ip = request.client.host if request.client else "unknown"
        coordinator.rate_limiter.check_and_record(f"user:{req.user_id}")
        coordinator.rate_limiter.check_and_record(f"ip:{client_ip}")
        shares = [np.array(s, dtype=np.uint64) for s in req.probe_shares]
        decision = coordinator.authenticate_probe_shares(
            user_id=req.user_id,
            probe_shares=shares,
            nonce=req.nonce,
            timestamp=req.timestamp,
        )
        return {
            "accepted": decision.accepted,
            "mode": decision.mode,
            "quantized_bin": decision.quantized_bin,
        }

    return app
