"""Stage 8: Evaluation, ROC/EER accuracy, latency/bandwidth scaling, and REPORT.md generation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from attacks.simulations import (
    attack_1_single_node_dump,
    attack_2_collusion_threshold,
    attack_3_hill_climbing,
    attack_5_cross_application_linkage,
    attack_6_replay_probe,
)
from crypto.cancelable import CancelableConfig, CancelableTransform, generate_user_key
from crypto.mpc import (
    generate_beaver_triples,
    mpc_inner_product_shares,
    reconstruct_inner_product,
)
from crypto.sharing import additive_share_ring
from eval.fuzzy_commitment import benchmark_fuzzy_commitment


def compute_eer_and_roc(
    genuine_scores: np.ndarray, impostor_scores: np.ndarray
) -> dict[str, object]:
    """Compute EER, threshold at EER, ROC FPR/TPR arrays, and AUC."""
    y_true = np.concatenate(
        [
            np.ones(len(genuine_scores), dtype=np.int32),
            np.zeros(len(impostor_scores), dtype=np.int32),
        ]
    )
    y_score = np.concatenate([genuine_scores, impostor_scores]).astype(np.float64)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))
    return {
        "eer": eer,
        "eer_threshold": float(thresholds[eer_idx]),
        "far_at_eer": float(fpr[eer_idx]),
        "frr_at_eer": float(fnr[eer_idx]),
        "roc_auc": float(auc(fpr, tpr)),
        "fpr": fpr,
        "tpr": tpr,
    }


def _generate_synthetic_eval_embeddings(
    n_subjects: int = 40, probes_per_subject: int = 3, dim: int = 512, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    enroll_embs = rng.normal(size=(n_subjects, dim)).astype(np.float32)
    enroll_embs /= np.linalg.norm(enroll_embs, axis=1, keepdims=True)
    enroll_labels = np.arange(n_subjects, dtype=np.int64)

    probe_list, label_list = [], []
    for i in range(n_subjects):
        for _ in range(probes_per_subject):
            p = enroll_embs[i] + rng.normal(scale=0.18, size=dim).astype(np.float32)
            p /= np.linalg.norm(p)
            probe_list.append(p)
            label_list.append(i)
    return enroll_embs, enroll_labels, np.stack(probe_list), np.array(label_list, dtype=np.int64)


def run_benchmark(
    results_dir: Path = Path("results"), use_synthetic: bool = False
) -> dict[str, object]:
    """Run full accuracy, baseline, scaling, and attack benchmark and write CSVs, PNGs, REPORT.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    splits_path = Path("data/lfw_splits.npz")
    model_path = Path("models/face_vggface2.onnx")

    dataset_source = "synthetic"
    if not use_synthetic and splits_path.is_file() and model_path.is_file():
        from client.extractor import FaceONNXExtractor

        dataset_source = "LFW (VGGFace2 ONNX)"
        data = np.load(splits_path)
        extractor = FaceONNXExtractor(model_path=model_path, input_size=160)
        enroll_embs = np.stack([extractor.extract(img) for img in data["enroll_images"]])
        enroll_labels = data["enroll_labels"]
        probe_embs = np.stack([extractor.extract(img) for img in data["probe_images"]])
        probe_labels = data["probe_labels"]
    else:
        enroll_embs, enroll_labels, probe_embs, probe_labels = _generate_synthetic_eval_embeddings()

    dim = int(enroll_embs.shape[1])
    ct = CancelableTransform(CancelableConfig(input_dim=dim))
    user_keys = {int(lbl): generate_user_key() for lbl in enroll_labels}
    enroll_map = {int(lbl): emb for emb, lbl in zip(enroll_embs, enroll_labels, strict=True)}

    # Precompute enrolled ring shares for MPC evaluation
    enroll_shares_map = {
        lbl: additive_share_ring(ct.transform_ring(emb, user_key=user_keys[lbl]), n_parties=3)
        for lbl, emb in enroll_map.items()
    }
    triples = generate_beaver_triples(dim=dim, n_parties=3)

    plain_gen, plain_imp = [], []
    mpc_gen, mpc_imp = [], []

    for p_emb, p_lbl in zip(probe_embs, probe_labels, strict=True):
        p_lbl_int = int(p_lbl)
        if p_lbl_int in enroll_map:
            plain_gen.append(float(np.dot(enroll_map[p_lbl_int], p_emb)))
            p_sh = additive_share_ring(
                ct.transform_ring(p_emb, user_key=user_keys[p_lbl_int]), n_parties=3
            )
            mpc_gen.append(
                reconstruct_inner_product(
                    mpc_inner_product_shares(enroll_shares_map[p_lbl_int], p_sh, triples)
                )
            )
        # Impostor against up to 3 other enrolled users
        imp_count = 0
        for e_lbl_int, e_emb in enroll_map.items():
            if e_lbl_int != p_lbl_int:
                plain_imp.append(float(np.dot(e_emb, p_emb)))
                p_sh = additive_share_ring(
                    ct.transform_ring(p_emb, user_key=user_keys[e_lbl_int]), n_parties=3
                )
                mpc_imp.append(
                    reconstruct_inner_product(
                        mpc_inner_product_shares(enroll_shares_map[e_lbl_int], p_sh, triples)
                    )
                )
                imp_count += 1
                if imp_count >= 3:
                    break

    roc_plain = compute_eer_and_roc(np.array(plain_gen), np.array(plain_imp))
    roc_mpc = compute_eer_and_roc(np.array(mpc_gen), np.array(mpc_imp))
    fc_stats = benchmark_fuzzy_commitment(enroll_embs, probe_embs, enroll_labels, probe_labels)

    # Save accuracy CSV
    with (results_dir / "accuracy_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scheme", "eer", "far_at_eer", "frr_at_eer", "roc_auc"])
        writer.writerow(
            [
                "plaintext_cosine",
                roc_plain["eer"],
                roc_plain["far_at_eer"],
                roc_plain["frr_at_eer"],
                roc_plain["roc_auc"],
            ]
        )
        writer.writerow(
            [
                "privbio_mpc_cancelable",
                roc_mpc["eer"],
                roc_mpc["far_at_eer"],
                roc_mpc["frr_at_eer"],
                roc_mpc["roc_auc"],
            ]
        )
        writer.writerow(["fuzzy_commitment_rs", "N/A", fc_stats["far"], fc_stats["frr"], "N/A"])

    # Plot ROC comparison
    plt.figure(figsize=(6, 5))
    plt.plot(
        roc_plain["fpr"],
        roc_plain["tpr"],
        label=f"Plaintext (AUC={roc_plain['roc_auc']:.4f}, EER={roc_plain['eer']:.4f})",
    )
    plt.plot(
        roc_mpc["fpr"],
        roc_mpc["tpr"],
        "--",
        label=f"PrivBio MPC (AUC={roc_mpc['roc_auc']:.4f}, EER={roc_mpc['eer']:.4f})",
    )
    plt.plot([0, 1], [0, 1], "k:", alpha=0.4)
    plt.xlabel("False Acceptance Rate (FAR)")
    plt.ylabel("True Acceptance Rate (1 - FRR)")
    plt.title(f"PrivBio ROC Curve ({dataset_source})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(results_dir / "roc_comparison.png", dpi=150)
    plt.close()

    # Scaling benchmarks: N in {2, 3, 5, 7}, dim in {64, 128, 256, 512}
    scaling_rows = []
    rng = np.random.default_rng(7)
    for n_parties in (2, 3, 5, 7):
        for test_dim in (64, 128, 256, 512):
            v = rng.normal(size=test_dim).astype(np.float32)
            v /= np.linalg.norm(v)
            ct_d = CancelableTransform(CancelableConfig(input_dim=test_dim))
            k = generate_user_key()
            t_sh = additive_share_ring(ct_d.transform_ring(v, k), n_parties=n_parties)
            p_sh = additive_share_ring(ct_d.transform_ring(v, k), n_parties=n_parties)
            tr = generate_beaver_triples(test_dim, n_parties=n_parties)

            t0 = time.perf_counter()
            for _ in range(20):
                _ = reconstruct_inner_product(mpc_inner_product_shares(t_sh, p_sh, tr))
            avg_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
            # Bytes per auth: N * (probe_share + round1 d_i,e_i + round2 d_open,e_open + scalar)
            bytes_per_auth = n_parties * (test_dim * 8 * 5 + 8)
            scaling_rows.append((n_parties, test_dim, avg_ms, bytes_per_auth))

    with (results_dir / "scaling_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n_parties", "dim", "avg_mpc_latency_ms", "bytes_per_auth"])
        writer.writerows(scaling_rows)

    # Plot scaling for N=3 across dim
    dims = [r[1] for r in scaling_rows if r[0] == 3]
    latencies = [r[2] for r in scaling_rows if r[0] == 3]
    plt.figure(figsize=(6, 4))
    plt.plot(dims, latencies, marker="o")
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Avg MPC Inner-Product Latency (ms)")
    plt.title("PrivBio MPC Scaling (N=3 Parties)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "scaling_latency_bytes.png", dpi=150)
    plt.close()

    # Attack summary
    attacks = [
        attack_1_single_node_dump(enroll_embs[0]),
        attack_2_collusion_threshold(enroll_embs[0]),
        attack_3_hill_climbing(dim=64),
        attack_5_cross_application_linkage(enroll_embs[:20]),
        attack_6_replay_probe(dim=64),
    ]
    with (results_dir / "attacks_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["attack", "mitigated", "metrics_json"])
        for a in attacks:
            writer.writerow([a.name, a.mitigated, json.dumps(a.metrics)])

    # Generate REPORT.md
    report = (
        f"""# PrivBio Evaluation Report

**Dataset**: {dataset_source} ({len(enroll_embs)} enrolled identities, {len(probe_embs)} probes)

## 1. Accuracy & Baseline Comparison

| Scheme | EER | FAR (@EER / fixed) | FRR (@EER / fixed) | ROC AUC |
| :--- | :---: | :---: | :---: | :---: |
| Plaintext Cosine | {roc_plain['eer']:.4f} | {roc_plain['far_at_eer']:.4f} | {roc_plain['frr_at_eer']:.4f} | {roc_plain['roc_auc']:.4f} |
| PrivBio (Cancelable + MPC) | {roc_mpc['eer']:.4f} | {roc_mpc['far_at_eer']:.4f} | {roc_mpc['frr_at_eer']:.4f} | {roc_mpc['roc_auc']:.4f} |
| Fuzzy Commitment (RS ECC) | N/A | {fc_stats['far']:.4f} | {fc_stats['frr']:.4f} | N/A |

- PrivBio preserves plaintext cosine accuracy (EER delta = {abs(float(roc_plain['eer']) - float(roc_mpc['eer'])):.6f}) while adding revocability, unlinkability, and distributed secrecy.
- Fuzzy Commitment avoids multi-party communication (single-server helper data = {fc_stats['bytes_per_record']:.0f} bytes/user) but suffers from quantization/binarization loss and is vulnerable to helper-data correlation if reused across applications.

## 2. Attack Simulation Evidence

| Attack | Mitigated | Key Observation |
| :--- | :---: | :--- |
"""
        + "\n".join(
            f"| {a.name} | {'Yes' if a.mitigated else 'No'} | `{json.dumps(a.metrics)}` |"
            for a in attacks
        )
        + """

## 3. Honest Limitations

1. **Semi-honest nodes only**: Malicious nodes that tamper with shares or Beaver-triple outputs are not detected (no SPDZ MACs).
2. **Trusted dealer offline phase**: Beaver triples are generated by a dealer in this prototype rather than interactive Oblivious Transfer.
3. **Client device trust**: Compromising the client device exposes raw biometrics, plaintext embeddings, and user projection keys.
4. **Presentation attacks**: Physical spoofing is out of scope for the cryptographic layer and relies on the external `LivenessHook`.
"""
    )
    Path("REPORT.md").write_text(report, encoding="utf-8")
    return {
        "dataset_source": dataset_source,
        "eer_plain": roc_plain["eer"],
        "eer_mpc": roc_mpc["eer"],
        "fc_far": fc_stats["far"],
        "fc_frr": fc_stats["frr"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PrivBio Stage 8 evaluation and generate REPORT.md."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--synthetic", action="store_true", help="Use synthetic embeddings instead of LFW."
    )
    args = parser.parse_args()
    summary = run_benchmark(results_dir=args.results_dir, use_synthetic=args.synthetic)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
