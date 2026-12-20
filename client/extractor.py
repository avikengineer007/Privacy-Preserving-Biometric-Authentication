"""Modular on-device biometric feature extraction for PrivBio.

This module MUST NOT perform any network I/O. All models and samples are
loaded from local files or in-memory arrays.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from client.liveness import LivenessHook, NoOpLivenessHook


class LivenessCheckError(RuntimeError):
    """Raised when a biometric sample fails the configured liveness hook."""


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a 1D float32 L2-normalized copy of ``vector``."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return (arr / norm).astype(np.float32)


class BiometricExtractor(ABC):
    """Abstract interface for pluggable on-device biometric extractors."""

    def __init__(self, liveness_hook: LivenessHook | None = None) -> None:
        self.liveness_hook: LivenessHook = liveness_hook or NoOpLivenessHook()

    @property
    @abstractmethod
    def modality(self) -> str:
        """Name of the biometric modality (e.g. 'face', 'fingerprint', 'voice')."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the output embedding vector."""

    @abstractmethod
    def _extract_raw(self, sample: Any) -> np.ndarray:
        """Run local model inference and return an unnormalized 1D embedding."""

    def extract(self, sample: Any) -> np.ndarray:
        """Validate liveness (if configured) and return an L2-normalized float32 embedding."""
        liveness = self.liveness_hook.check(sample)
        if not liveness.passed:
            raise LivenessCheckError(f"Liveness check failed: {liveness.reason}")
        raw = self._extract_raw(sample)
        normalized = l2_normalize(raw)
        if normalized.shape != (self.embedding_dim,):
            raise ValueError(
                f"Expected embedding shape ({self.embedding_dim},), got {normalized.shape}"
            )
        return normalized


class FaceONNXExtractor(BiometricExtractor):
    """On-device face embedding extractor backed by a local ONNX model."""

    def __init__(
        self,
        model_path: str | Path = Path("models/face_vggface2.onnx"),
        input_size: int = 160,
        liveness_hook: LivenessHook | None = None,
    ) -> None:
        super().__init__(liveness_hook=liveness_hook)
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Local ONNX model not found at '{self.model_path}'. "
                "Run scripts/prepare_models.py to export/download the model."
            )
        self.input_size = input_size
        sess_options = ort.SessionOptions()
        sess_options.inter_op_num_threads = 1
        sess_options.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        output_shape = self._session.get_outputs()[0].shape
        self._embedding_dim = int(output_shape[-1]) if output_shape and output_shape[-1] else 512

    @property
    def modality(self) -> str:
        return "face"

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _preprocess(self, sample: Any) -> np.ndarray:
        """Convert image path, PIL Image, or HWC array into NCHW float32 tensor."""
        if isinstance(sample, (str, Path)):
            img = Image.open(sample).convert("RGB")
        elif isinstance(sample, Image.Image):
            img = sample.convert("RGB")
        elif isinstance(sample, np.ndarray):
            arr = sample
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB")
        else:
            raise TypeError(f"Unsupported face sample type: {type(sample).__name__}")

        img = img.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        arr_f = np.asarray(img, dtype=np.float32)
        # Standard [-1, 1] normalization used by FaceNet / MobileFaceNet
        arr_f = (arr_f - 127.5) / 128.0
        nchw = np.transpose(arr_f, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(nchw, dtype=np.float32)

    def _extract_raw(self, sample: Any) -> np.ndarray:
        tensor = self._preprocess(sample)
        outputs = self._session.run(None, {self._input_name: tensor})
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)


class ExtractorRegistry:
    """Registry mapping biometric modality names to extractor factories."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., BiometricExtractor]] = {}

    def register(self, modality: str, factory: Callable[..., BiometricExtractor]) -> None:
        """Register a factory callable for ``modality``."""
        key = modality.strip().lower()
        if not key:
            raise ValueError("Modality name must be non-empty.")
        self._factories[key] = factory

    def create(self, modality: str = "face", **kwargs: Any) -> BiometricExtractor:
        """Instantiate a registered extractor for ``modality``."""
        key = modality.strip().lower()
        if key not in self._factories:
            raise KeyError(
                f"Unknown modality '{modality}'. Available: {self.available_modalities()}"
            )
        return self._factories[key](**kwargs)

    def available_modalities(self) -> list[str]:
        """Return sorted list of registered modality names."""
        return sorted(self._factories.keys())


default_registry = ExtractorRegistry()
default_registry.register("face", FaceONNXExtractor)


def get_extractor(modality: str = "face", **kwargs: Any) -> BiometricExtractor:
    """Convenience helper to create an extractor from the default registry."""
    return default_registry.create(modality=modality, **kwargs)
