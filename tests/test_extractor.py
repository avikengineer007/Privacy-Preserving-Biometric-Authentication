"""Tests for Stage 1: local on-device biometric feature extraction."""

from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from client.extractor import (
    BiometricExtractor,
    ExtractorRegistry,
    FaceONNXExtractor,
    LivenessCheckError,
    get_extractor,
    l2_normalize,
)
from client.liveness import VarianceLivenessHook


def _build_tiny_face_onnx(path: Path, input_size: int = 32, emb_dim: int = 64) -> Path:
    """Create a deterministic tiny ONNX model (1x3xHxW -> 1xemb_dim) for unit tests."""
    rng = np.random.default_rng(1234)
    in_features = 3 * input_size * input_size
    weights = rng.normal(0.0, 0.05, size=(in_features, emb_dim)).astype(np.float32)

    x_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, input_size, input_size]
    )
    y_info = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, emb_dim])

    shape_const = helper.make_tensor("flat_shape", TensorProto.INT64, [2], [1, in_features])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [in_features, emb_dim], weights.flatten())

    reshape_node = helper.make_node("Reshape", inputs=["input", "flat_shape"], outputs=["flat"])
    matmul_node = helper.make_node("MatMul", inputs=["flat", "W"], outputs=["embedding"])

    graph = helper.make_graph(
        [reshape_node, matmul_node],
        "tiny_face_test",
        [x_info],
        [y_info],
        initializer=[shape_const, w_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def test_extract_returns_l2_normalized_float32(tmp_path: Path) -> None:
    model_path = _build_tiny_face_onnx(tmp_path / "tiny.onnx", input_size=32, emb_dim=64)
    extractor = FaceONNXExtractor(model_path=model_path, input_size=32)

    rng = np.random.default_rng(7)
    sample = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    emb = extractor.extract(sample)

    assert emb.dtype == np.float32
    assert emb.shape == (64,)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5)


def test_no_network_calls_during_load_and_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = _build_tiny_face_onnx(tmp_path / "tiny.onnx", input_size=32, emb_dim=64)

    def _forbid_socket(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network socket creation is forbidden in client.extractor")

    monkeypatch.setattr(socket, "socket", _forbid_socket)
    monkeypatch.setattr(socket, "create_connection", _forbid_socket)

    extractor = FaceONNXExtractor(model_path=model_path, input_size=32)
    sample = np.full((32, 32, 3), 120, dtype=np.uint8)
    emb = extractor.extract(sample)
    assert emb.shape == (64,)


def test_input_types_ndarray_pil_and_path(tmp_path: Path) -> None:
    model_path = _build_tiny_face_onnx(tmp_path / "tiny.onnx", input_size=32, emb_dim=64)
    extractor = FaceONNXExtractor(model_path=model_path, input_size=32)

    rng = np.random.default_rng(99)
    arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    img_path = tmp_path / "face.png"
    pil_img.save(img_path)

    emb_arr = extractor.extract(arr)
    emb_pil = extractor.extract(pil_img)
    emb_path = extractor.extract(img_path)

    assert np.allclose(emb_arr, emb_pil, atol=1e-6)
    assert np.allclose(emb_arr, emb_path, atol=1e-6)


def test_liveness_hook_rejects_blank_image(tmp_path: Path) -> None:
    model_path = _build_tiny_face_onnx(tmp_path / "tiny.onnx", input_size=32, emb_dim=64)
    extractor = FaceONNXExtractor(
        model_path=model_path,
        input_size=32,
        liveness_hook=VarianceLivenessHook(min_std=5.0),
    )

    blank = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(LivenessCheckError):
        extractor.extract(blank)

    textured = np.random.default_rng(1).integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    emb = extractor.extract(textured)
    assert emb.shape == (64,)


def test_pluggable_modality_registry() -> None:
    class DummyFingerprintExtractor(BiometricExtractor):
        @property
        def modality(self) -> str:
            return "fingerprint"

        @property
        def embedding_dim(self) -> int:
            return 16

        def _extract_raw(self, sample: np.ndarray) -> np.ndarray:
            return np.asarray(sample, dtype=np.float32)[:16]

    registry = ExtractorRegistry()
    registry.register("fingerprint", DummyFingerprintExtractor)
    assert "fingerprint" in registry.available_modalities()

    fp = registry.create("fingerprint")
    emb = fp.extract(np.arange(1, 17, dtype=np.float32))
    assert emb.shape == (16,)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5)

    with pytest.raises(KeyError):
        registry.create("unknown_modality")

    # Default registry exposes face
    assert callable(get_extractor)


def test_l2_normalize_rejects_zero_vector() -> None:
    with pytest.raises(ValueError):
        l2_normalize(np.zeros(16, dtype=np.float32))


def test_real_pretrained_face_model_if_present() -> None:
    real_model = Path("models/face_vggface2.onnx")
    if not real_model.is_file():
        pytest.skip("Pretrained models/face_vggface2.onnx not yet exported")

    extractor = FaceONNXExtractor(model_path=real_model, input_size=160)
    rng = np.random.default_rng(42)
    img1 = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    emb1 = extractor.extract(img1)
    emb1_repeat = extractor.extract(img1)

    assert emb1.dtype == np.float32
    assert emb1.shape == (512,)
    assert np.isclose(np.linalg.norm(emb1), 1.0, atol=1e-5)
    assert np.allclose(emb1, emb1_repeat, atol=1e-6)
