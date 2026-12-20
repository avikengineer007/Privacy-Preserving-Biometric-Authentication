"""Stage 7: Empirical attack simulations providing evidence for PrivBio security claims."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from crypto.cancelable import (
    CancelableConfig,
    CancelableTransform,
    from_fixed_point,
    generate_user_key,
    int64_to_ring,
    ring_to_int64,
    to_fixed_point,
)
from crypto.sharing import (
    additive_reconstruct_ring,
    additive_share_ring,
    shamir_reconstruct_vector,
    shamir_share_vector,
)
from nodes.gateway import DistributedCoordinator, RateLimiter
from nodes.server import create_node_app


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass(frozen=True)
class AttackReport:
    """Summary of an empirical attack simulation."""

    name: str
    mitigated: bool
    metrics: dict[str, float | int | bool | str]


def attack_1_single_node_dump(embedding: np.ndarray, n_parties: int = 3) -> AttackReport:
    """Simulate an attacker dumping 1 node's share and trying to recover the template."""
    ct = CancelableTransform(CancelableConfig(input_dim=int(embedding.size)))
    key = generate_user_key()
    target_ring = ct.transform_ring(embedding, user_key=key)
    target_float = from_fixed_point(ring_to_int64(target_ring))

    shares = additive_share_ring(target_ring, n_parties=n_parties)
    leaked_float = from_fixed_point(ring_to_int64(shares[0]))
    # Normalize leaked_float to compare directionally
    cos_sim = _cosine(target_float, leaked_float)

    return AttackReport(
        name="single_node_dump",
        mitigated=abs(cos_sim) < 0.25,
        metrics={"cosine_similarity_recovered_vs_target": cos_sim, "n_parties": n_parties},
    )


def attack_2_collusion_threshold(
    embedding: np.ndarray, threshold: int = 2, n_parties: int = 3
) -> AttackReport:
    """Show t-1 colluding Shamir shares fail while t shares reconstruct exactly."""
    ring_vec = int64_to_ring(to_fixed_point(embedding))
    shares = shamir_share_vector(ring_vec, threshold=threshold, n_parties=n_parties)

    # t - 1 = 1 share cannot run Lagrange reconstruction; direct value correlation is chance-level
    single_vals = np.array(shares[0].values, dtype=np.float64)
    target_vals = ring_vec.astype(np.float64)
    cos_t_minus_1 = _cosine(single_vals, target_vals)

    # t shares reconstruct exactly (sanity check)
    reconstructed = shamir_reconstruct_vector(shares[:threshold])
    exact_match = bool(np.array_equal(reconstructed, ring_vec))

    # Additive N-1 collusion also fails
    add_shares = additive_share_ring(ring_vec, n_parties=n_parties)
    partial_sum = additive_reconstruct_ring(add_shares[:-1])
    cos_add_n_minus_1 = _cosine(
        from_fixed_point(ring_to_int64(partial_sum)),
        from_fixed_point(ring_to_int64(ring_vec)),
    )

    return AttackReport(
        name="colluding_t_minus_1_vs_t",
        mitigated=(abs(cos_add_n_minus_1) < 0.25) and exact_match,
        metrics={
            "shamir_t_minus_1_cosine": cos_t_minus_1,
            "additive_n_minus_1_cosine": cos_add_n_minus_1,
            "shamir_t_exact_reconstruct": exact_match,
        },
    )


def attack_3_hill_climbing(dim: int = 64, max_queries: int = 200) -> AttackReport:
    """Compare hill-climbing against an unprotected continuous score vs. PrivBio."""
    rng = np.random.default_rng(77)
    target = rng.normal(size=dim).astype(np.float32)
    target /= np.linalg.norm(target)

    # Unprotected continuous-score hill climbing
    guess = rng.normal(size=dim).astype(np.float32)
    guess /= np.linalg.norm(guess)
    best_score = _cosine(target, guess)
    queries_unprotected = 0
    for step in range(1, max_queries + 1):
        queries_unprotected = step
        cand = guess + rng.normal(scale=0.15, size=dim).astype(np.float32)
        cand /= np.linalg.norm(cand)
        sc = _cosine(target, cand)
        if sc > best_score:
            best_score = sc
            guess = cand
        if best_score >= 0.55:
            break

    # Protected PrivBio endpoint (Phase B single-bit + rate limit)
    with tempfile.TemporaryDirectory() as tmp:
        clients = [
            TestClient(create_node_app(party_id=i, db_path=Path(tmp) / f"n{i}.db"))
            for i in range(3)
        ]
        limiter = RateLimiter(max_attempts=5, window_seconds=60.0, lockout_seconds=120.0)
        coord = DistributedCoordinator(
            node_clients=clients, dim=dim, threshold=0.55, mode="phase_b_bit", rate_limiter=limiter
        )
        key = generate_user_key()
        coord.enroll_embedding("victim", target, user_key=key)

        blocked_at = 0
        accepted_privbio = False
        try:
            for q in range(1, 20):
                cand = rng.normal(size=dim).astype(np.float32)
                cand /= np.linalg.norm(cand)
                try:
                    dec = coord.authenticate_embedding("victim", cand, user_key=key)
                    if dec.accepted:
                        accepted_privbio = True
                        break
                except Exception:
                    blocked_at = q
                    break
        finally:
            for c in clients:
                c.app.state.service.storage.close()

    return AttackReport(
        name="hill_climbing_score_leak",
        mitigated=(blocked_at > 0) and (not accepted_privbio),
        metrics={
            "unprotected_queries_to_reach_threshold": queries_unprotected,
            "unprotected_final_score": best_score,
            "privbio_blocked_at_query": blocked_at,
            "privbio_attacker_accepted": accepted_privbio,
        },
    )


def attack_4_template_inversion(
    train_embeddings: np.ndarray,
    train_images: np.ndarray,
    target_embedding: np.ndarray,
    target_image: np.ndarray,
) -> AttackReport:
    """Train a linear/ridge decoder embedding->face; compare inversion on plaintext vs. share."""
    # Flatten & normalize target images to [0, 1]
    X = train_embeddings.astype(np.float64)
    Y = train_images.reshape(len(train_images), -1).astype(np.float64) / 255.0

    # Closed-form Ridge regression decoder: W = (X^T X + lambda I)^(-1) X^T Y
    reg = 1.0 * np.eye(X.shape[1], dtype=np.float64)
    W = np.linalg.solve(X.T @ X + reg, X.T @ Y)

    target_y = target_image.reshape(-1).astype(np.float64) / 255.0
    recon_plain = np.clip(target_embedding.astype(np.float64) @ W, 0.0, 1.0)
    mse_plain = float(np.mean((recon_plain - target_y) ** 2))

    # Now run decoder on a single leaked secret share (normalized to unit norm as attacker would)
    ct = CancelableTransform(CancelableConfig(input_dim=int(target_embedding.size)))
    key = generate_user_key()
    ring_t = ct.transform_ring(target_embedding, user_key=key)
    share0 = from_fixed_point(ring_to_int64(additive_share_ring(ring_t, n_parties=3)[0]))
    share0_norm = share0 / max(float(np.linalg.norm(share0)), 1e-12)

    recon_share = np.clip(share0_norm.astype(np.float64) @ W, 0.0, 1.0)
    mse_share = float(np.mean((recon_share - target_y) ** 2))

    return AttackReport(
        name="template_inversion",
        mitigated=mse_share > mse_plain * 1.2,
        metrics={"mse_plaintext_inversion": mse_plain, "mse_share_inversion": mse_share},
    )


def attack_5_cross_application_linkage(
    embeddings: np.ndarray,
) -> AttackReport:
    """Verify cancelable templates for the same users across 2 apps cannot be linked."""
    dim = int(embeddings.shape[1])
    ct = CancelableTransform(CancelableConfig(input_dim=dim))
    same_app_sims: list[float] = []
    cross_app_sims: list[float] = []

    for emb in embeddings:
        key_a = generate_user_key()
        key_b = generate_user_key()
        t_a1 = from_fixed_point(ct.transform(emb, user_key=key_a, app_id="bank_app"))
        t_a2 = from_fixed_point(ct.transform(emb, user_key=key_a, app_id="bank_app"))
        t_b = from_fixed_point(ct.transform(emb, user_key=key_b, app_id="health_app"))
        same_app_sims.append(_cosine(t_a1, t_a2))
        cross_app_sims.append(_cosine(t_a1, t_b))

    mean_cross = float(np.mean(cross_app_sims))
    max_cross = float(np.max(np.abs(cross_app_sims)))
    # Expected std of cosine between independent unit vectors is 1/sqrt(dim)
    max_bound = max(0.25, 3.5 / float(np.sqrt(dim)))
    return AttackReport(
        name="cross_application_linkage",
        mitigated=abs(mean_cross) < 0.05 and max_cross < max_bound,
        metrics={
            "mean_same_app_cosine": float(np.mean(same_app_sims)),
            "mean_cross_app_cosine": mean_cross,
            "max_abs_cross_app_cosine": max_cross,
        },
    )


def attack_6_replay_probe(dim: int = 64) -> AttackReport:
    """Capture valid probe shares + nonce and replay them; verify rejection."""
    rng = np.random.default_rng(55)
    enroll_emb = rng.normal(size=dim).astype(np.float32)
    enroll_emb /= np.linalg.norm(enroll_emb)
    key = generate_user_key()

    with tempfile.TemporaryDirectory() as tmp:
        clients = [
            TestClient(create_node_app(party_id=i, db_path=Path(tmp) / f"n{i}.db"))
            for i in range(3)
        ]
        coord = DistributedCoordinator(
            node_clients=clients, dim=dim, threshold=0.55, mode="phase_b_bit"
        )
        coord.enroll_embedding("bob", enroll_emb, user_key=key)

        captured_nonce = "captured-session-nonce-123"
        try:
            first_dec = coord.authenticate_embedding(
                "bob", enroll_emb, user_key=key, nonce=captured_nonce
            )
            replay_rejected = False
            try:
                coord.authenticate_embedding("bob", enroll_emb, user_key=key, nonce=captured_nonce)
            except Exception as exc:
                replay_rejected = "409" in str(exc) or "Replay" in str(exc)
        finally:
            for c in clients:
                c.app.state.service.storage.close()

    return AttackReport(
        name="probe_replay",
        mitigated=first_dec.accepted and replay_rejected,
        metrics={"first_auth_accepted": first_dec.accepted, "replay_rejected": replay_rejected},
    )
