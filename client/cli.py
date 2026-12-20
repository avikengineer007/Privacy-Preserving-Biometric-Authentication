"""PrivBio CLI: enroll, auth, revoke, and attack-demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np

from attacks.simulations import (
    attack_1_single_node_dump,
    attack_2_collusion_threshold,
    attack_3_hill_climbing,
    attack_5_cross_application_linkage,
    attack_6_replay_probe,
)
from crypto.cancelable import generate_user_key
from nodes.gateway import DistributedCoordinator


def _load_or_create_key(key_path: Path) -> bytes:
    if key_path.is_file():
        return bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
    key = generate_user_key()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(key.hex(), encoding="utf-8")
    return key


def _build_node_clients(node_urls: list[str], certs_dir: Path) -> list[httpx.Client]:
    ca_cert = certs_dir / "ca.crt"
    client_cert = certs_dir / "client.crt"
    client_key = certs_dir / "client.key"
    verify: str | bool = str(ca_cert) if ca_cert.is_file() else False
    cert = (
        (str(client_cert), str(client_key))
        if client_cert.is_file() and client_key.is_file()
        else None
    )
    return [httpx.Client(base_url=u, verify=verify, cert=cert, timeout=10.0) for u in node_urls]


def cmd_enroll(args: argparse.Namespace) -> None:
    from client.extractor import FaceONNXExtractor

    extractor = FaceONNXExtractor(model_path=args.model)
    emb = extractor.extract(args.image)
    key = _load_or_create_key(args.key_file)
    clients = _build_node_clients(args.nodes.split(","), args.certs_dir)
    coord = DistributedCoordinator(node_clients=clients, dim=extractor.embedding_dim)
    res = coord.enroll_embedding(args.user, emb, user_key=key, key_version=args.key_version)
    print(json.dumps({"action": "enroll", "user": args.user, "nodes": res}, indent=2))


def cmd_auth(args: argparse.Namespace) -> None:
    from client.extractor import FaceONNXExtractor

    extractor = FaceONNXExtractor(model_path=args.model)
    emb = extractor.extract(args.image)
    key = _load_or_create_key(args.key_file)
    clients = _build_node_clients(args.nodes.split(","), args.certs_dir)
    coord = DistributedCoordinator(
        node_clients=clients, dim=extractor.embedding_dim, threshold=args.threshold
    )
    dec = coord.authenticate_embedding(args.user, emb, user_key=key, key_version=args.key_version)
    print(
        json.dumps(
            {"action": "auth", "user": args.user, "accepted": dec.accepted, "mode": dec.mode},
            indent=2,
        )
    )


def cmd_revoke(args: argparse.Namespace) -> None:
    clients = _build_node_clients(args.nodes.split(","), args.certs_dir)
    coord = DistributedCoordinator(node_clients=clients)
    res = coord.revoke_user(args.user)
    print(json.dumps({"action": "revoke", "user": args.user, "nodes": res}, indent=2))


def cmd_attack_demo(_: argparse.Namespace) -> None:
    rng = np.random.default_rng(42)
    emb = rng.normal(size=64).astype(np.float32)
    emb /= np.linalg.norm(emb)
    batch = rng.normal(size=(20, 64)).astype(np.float32)
    batch /= np.linalg.norm(batch, axis=1, keepdims=True)

    reports = [
        attack_1_single_node_dump(emb),
        attack_2_collusion_threshold(emb),
        attack_3_hill_climbing(dim=64),
        attack_5_cross_application_linkage(batch),
        attack_6_replay_probe(dim=64),
    ]
    for rep in reports:
        status = "MITIGATED" if rep.mitigated else "VULNERABLE"
        print(f"[{status}] {rep.name}: {json.dumps(rep.metrics)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="privbio", description="PrivBio CLI")
    parser.add_argument(
        "--nodes", default="https://localhost:8001,https://localhost:8002,https://localhost:8003"
    )
    parser.add_argument("--certs-dir", type=Path, default=Path("certs"))
    parser.add_argument("--model", type=Path, default=Path("models/face_vggface2.onnx"))

    sub = parser.add_subparsers(dest="command", required=True)

    p_en = sub.add_parser("enroll", help="Enroll a user locally and distribute shares.")
    p_en.add_argument("--user", required=True)
    p_en.add_argument("--image", type=Path, required=True)
    p_en.add_argument("--key-file", type=Path, default=Path("data/user.key"))
    p_en.add_argument("--key-version", type=int, default=1)
    p_en.set_defaults(func=cmd_enroll)

    p_au = sub.add_parser("auth", help="Authenticate a user over secret shares.")
    p_au.add_argument("--user", required=True)
    p_au.add_argument("--image", type=Path, required=True)
    p_au.add_argument("--key-file", type=Path, default=Path("data/user.key"))
    p_au.add_argument("--key-version", type=int, default=1)
    p_au.add_argument("--threshold", type=float, default=0.55)
    p_au.set_defaults(func=cmd_auth)

    p_rev = sub.add_parser("revoke", help="Revoke a user's shares from all nodes.")
    p_rev.add_argument("--user", required=True)
    p_rev.set_defaults(func=cmd_revoke)

    p_atk = sub.add_parser("attack-demo", help="Run empirical attack demonstrations.")
    p_atk.set_defaults(func=cmd_attack_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
