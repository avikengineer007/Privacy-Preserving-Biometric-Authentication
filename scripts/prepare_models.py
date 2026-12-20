"""Export pretrained face recognition model (InceptionResnetV1 VGGFace2) to ONNX.

Run this script once during setup to populate ``models/face_vggface2.onnx``.
The runtime ``client/`` module only loads the local ONNX file and never makes
network calls.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from facenet_pytorch import InceptionResnetV1


def export_face_model(output_path: Path, opset: int = 17) -> Path:
    """Download pretrained VGGFace2 InceptionResnetV1 and export to ONNX."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = InceptionResnetV1(pretrained="vggface2").eval()

    dummy_input = torch.randn(1, 3, 160, 160, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"Exported ONNX model to {output_path} (max PyTorch vs ORT diff: {max_diff:.2e})")
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX export verification failed: max_diff={max_diff}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pretrained face ONNX model.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/face_vggface2.onnx"),
        help="Destination path for the ONNX model.",
    )
    args = parser.parse_args()
    export_face_model(args.output)


if __name__ == "__main__":
    main()
