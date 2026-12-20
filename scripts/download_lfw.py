"""Download LFW dataset and create deterministic train/enroll/probe splits.

Splits are subject-disjoint between ``train`` (used for auxiliary tasks such as
template-inversion decoder training) and ``eval`` (``enroll`` + ``probe``), while
``enroll`` and ``probe`` share the same enrolled identities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_lfw_people


def build_lfw_splits(
    data_dir: Path = Path("data"),
    min_faces_per_person: int = 5,
    train_subject_fraction: float = 0.4,
    seed: int = 42,
) -> dict[str, int]:
    """Fetch LFW via scikit-learn and save train/enroll/probe splits as NPZ + metadata."""
    cache_dir = data_dir / "lfw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    lfw = fetch_lfw_people(
        data_home=str(cache_dir),
        min_faces_per_person=min_faces_per_person,
        resize=1.0,
        color=True,
        funneled=True,
        download_if_missing=True,
    )

    images = lfw.images
    if images.dtype != np.uint8:
        # fetch_lfw_people returns float32 in [0, 1] or [0, 255] depending on version
        max_val = float(np.max(images))
        if max_val <= 1.0:
            images = np.clip(images * 255.0, 0, 255).astype(np.uint8)
        else:
            images = np.clip(images, 0, 255).astype(np.uint8)

    labels = lfw.target.astype(np.int64)
    target_names = [str(name) for name in lfw.target_names]

    rng = np.random.default_rng(seed)
    unique_subjects = np.unique(labels)
    shuffled_subjects = unique_subjects.copy()
    rng.shuffle(shuffled_subjects)

    n_train_subj = max(1, int(len(shuffled_subjects) * train_subject_fraction))
    train_subjects = set(shuffled_subjects[:n_train_subj].tolist())
    eval_subjects = set(shuffled_subjects[n_train_subj:].tolist())

    train_idx: list[int] = []
    enroll_idx: list[int] = []
    probe_idx: list[int] = []

    for subj in sorted(train_subjects):
        subj_indices = np.where(labels == subj)[0].tolist()
        train_idx.extend(subj_indices)

    for subj in sorted(eval_subjects):
        subj_indices = np.where(labels == subj)[0].copy()
        rng.shuffle(subj_indices)
        # First image is enrollment template; remaining images are genuine probes
        enroll_idx.append(int(subj_indices[0]))
        probe_idx.extend(int(i) for i in subj_indices[1:])

    out_npz = data_dir / "lfw_splits.npz"
    np.savez_compressed(
        out_npz,
        train_images=images[train_idx],
        train_labels=labels[train_idx],
        enroll_images=images[enroll_idx],
        enroll_labels=labels[enroll_idx],
        probe_images=images[probe_idx],
        probe_labels=labels[probe_idx],
        target_names=np.array(target_names),
    )

    summary = {
        "total_images": int(len(images)),
        "total_subjects": int(len(unique_subjects)),
        "train_subjects": len(train_subjects),
        "eval_subjects": len(eval_subjects),
        "train_images": len(train_idx),
        "enroll_images": len(enroll_idx),
        "probe_images": len(probe_idx),
        "image_shape": list(images.shape[1:]),
        "seed": seed,
    }
    (data_dir / "lfw_splits_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved LFW splits to {out_npz}: {json.dumps(summary)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download LFW and create train/enroll/probe splits."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--min-faces", type=int, default=5)
    parser.add_argument("--train-frac", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_lfw_splits(
        data_dir=args.data_dir,
        min_faces_per_person=args.min_faces,
        train_subject_fraction=args.train_frac,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
