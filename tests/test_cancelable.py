"""Tests for Stage 2: cancelable transform, revocability, unlinkability, and fixed-point accuracy."""

from __future__ import annotations

import numpy as np

from crypto.cancelable import (
    FIXED_POINT_FRAC_BITS,
    CancelableConfig,
    CancelableTransform,
    from_fixed_point,
    generate_user_key,
    int64_to_ring,
    ring_to_int64,
    to_fixed_point,
)


def _random_unit_vec(rng: np.random.Generator, dim: int = 512) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb))


def test_fixed_point_round_trip_bounded_error() -> None:
    rng = np.random.default_rng(10)
    vec = _random_unit_vec(rng, 512)
    q = to_fixed_point(vec, frac_bits=FIXED_POINT_FRAC_BITS)
    recovered = from_fixed_point(q, frac_bits=FIXED_POINT_FRAC_BITS)

    max_err = float(np.max(np.abs(vec - recovered)))
    # 16 fractional bits -> max rounding error <= 0.5 / 2^16 < 1e-5
    assert max_err < 1e-4

    # Ring Z_(2^64) embedding round-trip is exact for int64
    ring_vals = int64_to_ring(q)
    assert ring_vals.dtype == np.uint64
    assert np.array_equal(ring_to_int64(ring_vals), q)


def test_same_key_preserves_cosine_similarity() -> None:
    rng = np.random.default_rng(21)
    enroll = _random_unit_vec(rng, 512)
    # Genuine probe: close to enroll
    noise = rng.normal(scale=0.05, size=512).astype(np.float32)
    genuine_probe = enroll + noise
    genuine_probe = (genuine_probe / np.linalg.norm(genuine_probe)).astype(np.float32)
    # Impostor probe: independent
    impostor_probe = _random_unit_vec(rng, 512)

    key = generate_user_key()
    ct = CancelableTransform(CancelableConfig(input_dim=512))

    q_enroll = ct.transform(enroll, user_key=key, key_version=1)
    q_genuine = ct.transform(genuine_probe, user_key=key, key_version=1)
    q_impostor = ct.transform(impostor_probe, user_key=key, key_version=1)

    sim_orig_gen = _cosine(enroll, genuine_probe)
    sim_orig_imp = _cosine(enroll, impostor_probe)

    sim_priv_gen = _cosine(from_fixed_point(q_enroll), from_fixed_point(q_genuine))
    sim_priv_imp = _cosine(from_fixed_point(q_enroll), from_fixed_point(q_impostor))

    assert abs(sim_orig_gen - sim_priv_gen) < 1e-3
    assert abs(sim_orig_imp - sim_priv_imp) < 1e-3


def test_unlinkability_across_keys_and_apps() -> None:
    rng = np.random.default_rng(42)
    ct = CancelableTransform(CancelableConfig(input_dim=512))

    cross_key_sims = []
    cross_app_sims = []
    for _ in range(50):
        emb = _random_unit_vec(rng, 512)
        k1 = generate_user_key()
        k2 = generate_user_key()

        t1 = from_fixed_point(ct.transform(emb, user_key=k1, key_version=1, app_id="appA"))
        t2 = from_fixed_point(ct.transform(emb, user_key=k2, key_version=1, app_id="appA"))
        t3 = from_fixed_point(ct.transform(emb, user_key=k1, key_version=1, app_id="appB"))
        t4 = from_fixed_point(ct.transform(emb, user_key=k1, key_version=2, app_id="appA"))

        cross_key_sims.append(_cosine(t1, t2))
        cross_app_sims.append(_cosine(t1, t3))
        cross_app_sims.append(_cosine(t1, t4))

    assert abs(float(np.mean(cross_key_sims))) < 0.03
    assert float(np.max(np.abs(cross_key_sims))) < 0.20
    assert abs(float(np.mean(cross_app_sims))) < 0.03
    assert float(np.max(np.abs(cross_app_sims))) < 0.20


def test_eer_preserved_after_cancelable_transform() -> None:
    """Verify synthetic genuine/impostor EER is preserved after cancelable transform."""
    rng = np.random.default_rng(99)
    ct = CancelableTransform(CancelableConfig(input_dim=128))
    n_users = 30
    gen_orig, imp_orig = [], []
    gen_priv, imp_priv = [], []

    templates = [_random_unit_vec(rng, 128) for _ in range(n_users)]
    keys = [generate_user_key() for _ in range(n_users)]

    for i in range(n_users):
        probe_g = templates[i] + rng.normal(scale=0.15, size=128).astype(np.float32)
        probe_g = (probe_g / np.linalg.norm(probe_g)).astype(np.float32)
        gen_orig.append(_cosine(templates[i], probe_g))

        qt = from_fixed_point(ct.transform(templates[i], keys[i]))
        qp = from_fixed_point(ct.transform(probe_g, keys[i]))
        gen_priv.append(_cosine(qt, qp))

        j = (i + 1) % n_users
        imp_orig.append(_cosine(templates[i], templates[j]))
        qi = from_fixed_point(ct.transform(templates[j], keys[i]))
        imp_priv.append(_cosine(qt, qi))

    def _eer(gen: list[float], imp: list[float]) -> float:
        thresholds = np.linspace(-1.0, 1.0, 401)
        best = 1.0
        for th in thresholds:
            frr = float(np.mean(np.array(gen) < th))
            far = float(np.mean(np.array(imp) >= th))
            best = min(best, 0.5 * (far + frr))
        return best

    eer_before = _eer(gen_orig, imp_orig)
    eer_after = _eer(gen_priv, imp_priv)
    assert abs(eer_before - eer_after) < 1e-6
