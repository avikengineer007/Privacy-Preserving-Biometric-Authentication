# PrivBio — Privacy-Preserving Biometric Authentication

PrivBio is a distributed, privacy-preserving biometric authentication system. Raw biometrics never leave the client device: embeddings are extracted locally, transformed via a revocable key-seeded cancelable projection, and split into cryptographic secret shares across $N$ independent nodes. Authentication computes similarity over secret shares without ever reassembling the template or probe.

## Repository Structure

```text
client/          On-device ONNX feature extractor, liveness hook, and CLI
crypto/          Cancelable transform, Z_(2^64) & Shamir sharing, Beaver MPC & Phase B compare
nodes/           FastAPI node service, encrypted-at-rest SQLite storage, gateway & rate limiter
attacks/         Empirical attack simulations (dump, collusion, hill-climbing, inversion, linkage, replay)
eval/            Fuzzy commitment ECC baseline, ROC/EER/scaling benchmarks, REPORT.md generator
docs/            Threat model (THREAT_MODEL.md)
scripts/         Model export, LFW dataset split builder, dev mTLS certificate generator
tests/           Pytest suite (>80% coverage on crypto/)
results/         Generated evaluation CSVs and PNG plots
```

## Security Claims & Empirical Evidence Mapping

| Security Claim | Threat Model | Supporting Test / Attack Script |
| :--- | :--- | :--- |
| Raw biometrics & inference stay on-device (zero network calls) | T1, Client boundary | `tests/test_extractor.py::test_no_network_calls_during_load_and_extract` |
| Templates are revocable and unlinkable across keys & apps | T4 | `tests/test_cancelable.py::test_unlinkability_across_keys_and_apps`, `attacks/simulations.py::attack_5_cross_application_linkage` |
| Any $t-1$ shares are statistically independent of the secret | T1, T2 | `tests/test_sharing.py::test_additive_t_minus_1_shares_statistically_independent`, `tests/test_sharing.py::test_shamir_threshold_reconstruction_and_secrecy` |
| Single-node DB dump leaks only encrypted, chance-level share | T2 | `tests/test_nodes.py::test_node_storage_encrypted_at_rest`, `attacks/simulations.py::attack_1_single_node_dump` |
| Colluding $t-1$ nodes cannot reconstruct; $t$ nodes can | T1 | `attacks/simulations.py::attack_2_collusion_threshold` |
| Hill-climbing / score-leak blocked by Phase A/B & rate limiting | T3 | `tests/test_mpc.py::test_phase_b_secure_threshold_compare_shares`, `attacks/simulations.py::attack_3_hill_climbing` |
| Model inversion fails on leaked shares | T4 | `attacks/simulations.py::attack_4_template_inversion` |
| Replayed probe shares + nonces are rejected | T5 | `tests/test_nodes.py::test_distributed_enroll_auth_replay_and_rate_limit`, `attacks/simulations.py::attack_6_replay_probe` |

## Documentation & Evaluation

- [Threat Model](docs/THREAT_MODEL.md)
- [Security Notes & Simplifications](SECURITY_NOTES.md)
- [Evaluation Report](REPORT.md)

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate dev mTLS certs
python scripts/gen_certs.py

# 2. Run full test suite with coverage on crypto/
pytest --cov=crypto --cov-report=term-missing

# 3. Run attack demo & evaluation benchmark
python -m client.cli attack-demo
python -m eval.benchmark --synthetic
```

## Docker Compose (3 Nodes + Gateway)

```bash
python scripts/gen_certs.py
docker compose up --build
```
