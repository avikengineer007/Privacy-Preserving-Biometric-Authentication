"""Tests for Stage 7: all 6 empirical attack simulations."""

from __future__ import annotations

import numpy as np

from attacks.simulations import (
    attack_1_single_node_dump,
    attack_2_collusion_threshold,
    attack_3_hill_climbing,
    attack_4_template_inversion,
    attack_5_cross_application_linkage,
    attack_6_replay_probe,
)


def test_all_six_attack_simulations() -> None:
    rng = np.random.default_rng(2026)
    emb = rng.normal(size=64).astype(np.float32)
    emb /= np.linalg.norm(emb)

    r1 = attack_1_single_node_dump(emb, n_parties=3)
    assert r1.mitigated is True

    r2 = attack_2_collusion_threshold(emb, threshold=2, n_parties=3)
    assert r2.mitigated is True
    assert r2.metrics["shamir_t_exact_reconstruct"] is True

    r3 = attack_3_hill_climbing(dim=64)
    assert r3.mitigated is True

    # Synthetic correlated train set for inversion decoder test (N > dim so decoder fits)
    train_embs = rng.normal(size=(200, 64)).astype(np.float32)
    train_embs /= np.linalg.norm(train_embs, axis=1, keepdims=True)
    proj = rng.normal(size=(64, 32 * 32)).astype(np.float32)
    train_imgs = np.clip((train_embs @ proj) * 60.0 + 128.0, 0, 255).astype(np.uint8)
    target_img = np.clip((emb @ proj) * 60.0 + 128.0, 0, 255).astype(np.uint8)

    r4 = attack_4_template_inversion(train_embs, train_imgs, emb, target_img)
    assert r4.mitigated is True

    embs_batch = rng.normal(size=(20, 64)).astype(np.float32)
    embs_batch /= np.linalg.norm(embs_batch, axis=1, keepdims=True)
    r5 = attack_5_cross_application_linkage(embs_batch)
    assert r5.mitigated is True

    r6 = attack_6_replay_probe(dim=64)
    assert r6.mitigated is True
