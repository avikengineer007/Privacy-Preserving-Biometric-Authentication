"""Pluggable liveness detection hook interface for PrivBio client."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LivenessResult:
    """Result returned by a liveness detection hook."""

    passed: bool
    confidence: float
    reason: str = ""


class LivenessHook(ABC):
    """Abstract base class for on-device presentation attack detection (PAD).

    Presentation attack defense is outside the scope of the distributed
    cryptographic layer, so callers can inject a concrete ``LivenessHook``
    before running local feature extraction.
    """

    @abstractmethod
    def check(self, sample: Any) -> LivenessResult:
        """Evaluate whether ``sample`` originates from a live subject."""


class NoOpLivenessHook(LivenessHook):
    """Pass-through hook for offline benchmark datasets (e.g., LFW)."""

    def check(self, sample: Any) -> LivenessResult:
        """Always return ``passed=True``."""
        return LivenessResult(passed=True, confidence=1.0, reason="noop")


class VarianceLivenessHook(LivenessHook):
    """Minimal sanity hook rejecting blank or constant-pixel frames.

    Note: This is NOT a secure presentation attack detector; it only guards
    against degenerate inputs (e.g., all-zero or solid-color frames).
    """

    def __init__(self, min_std: float = 2.0) -> None:
        self.min_std = min_std

    def check(self, sample: Any) -> LivenessResult:
        """Check that the input array has non-trivial pixel variance."""
        arr = np.asarray(sample, dtype=np.float32)
        if arr.size == 0:
            return LivenessResult(passed=False, confidence=0.0, reason="empty sample")
        std = float(np.std(arr))
        passed = std >= self.min_std
        confidence = min(1.0, std / (self.min_std * 10.0)) if self.min_std > 0 else 1.0
        reason = "ok" if passed else f"low pixel std ({std:.3f} < {self.min_std:.3f})"
        return LivenessResult(passed=passed, confidence=confidence, reason=reason)
