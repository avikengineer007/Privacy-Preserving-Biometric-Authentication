"""Tests for Stage 8: EER/ROC computation and benchmark pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.benchmark import compute_eer_and_roc, run_benchmark


def test_compute_eer_and_roc_separable() -> None:
    genuine = np.array([0.8, 0.85, 0.9, 0.95])
    impostor = np.array([0.1, 0.15, 0.2, 0.25])
    res = compute_eer_and_roc(genuine, impostor)
    assert res["eer"] == 0.0
    assert res["roc_auc"] == 1.0


def test_run_benchmark_synthetic_outputs(tmp_path: Path) -> None:
    summary = run_benchmark(results_dir=tmp_path, use_synthetic=True)
    assert "eer_plain" in summary
    assert "eer_mpc" in summary
    assert (tmp_path / "accuracy_summary.csv").is_file()
    assert (tmp_path / "scaling_summary.csv").is_file()
    assert (tmp_path / "attacks_summary.csv").is_file()
    assert (tmp_path / "roc_comparison.png").is_file()
    assert (tmp_path / "scaling_latency_bytes.png").is_file()
