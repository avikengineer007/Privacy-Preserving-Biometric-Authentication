# PrivBio Threat Model

## 1. System Overview and Trust Boundaries

PrivBio is a privacy-preserving biometric authentication system based on local feature extraction, cancelable biometric transformation, and distributed secret sharing across $N$ independent nodes (default $N = 3$, threshold $t \le N$).

### Trust Boundaries
1. **Client Device (Trusted Zone)**: Captures the raw biometric sample, runs an optional liveness check, extracts an L2-normalized feature embedding locally, applies a user-specific key-seeded cancelable transform, and splits the resulting fixed-point vector into secret shares. Raw biometrics and plaintext embeddings never leave the device.
2. **Transport Layer**: Client-to-node and node-to-node communications use mutually authenticated TLS (mTLS).
3. **Authentication Nodes ($N$ Independent Parties)**: Each node stores only its own secret share of a user's cancelable template (encrypted at rest with a node-local key) and participates in secure multi-party inner-product evaluation over shares.
4. **Offline Triple Dealer (Simplification)**: Generates correlated randomness (Beaver triples) for the semi-honest inner-product protocol. See [SECURITY_NOTES.md](../SECURITY_NOTES.md) for the path to oblivious-transfer (OT) based generation.

---

## 2. Assets to Protect

| Asset | Location | Sensitivity |
| :--- | :--- | :--- |
| Raw biometric sample (e.g., face image) | Client device (ephemeral) | Critical — irrevocable if leaked |
| Plaintext feature embedding | Client device (ephemeral) | Critical — vulnerable to model inversion |
| User projection key ($K_u$) | Client device / user secret | High — required for cancelability & unlinkability |
| Cancelable fixed-point template | Client device (ephemeral during enroll) | High — revocable if compromised |
| Template & probe secret shares | Nodes $1 \dots N$ | Low individually; Critical if $\ge t$ combined |
| Similarity score | Aggregator / MPC output | Medium — continuous scores enable hill-climbing |

---

## 3. Threats In-Scope and Mitigations

### T1. Honest-but-Curious (Semi-Honest) Colluding Nodes (up to $t-1$ of $N$)
- **Threat**: Up to $t-1$ nodes follow the protocol specification but inspect all stored data, incoming shares, and protocol transcripts to recover the user's biometric template or probe.
- **Mitigation**:
  - Additive secret sharing over $\mathbb{Z}_{2^{64}}$ requires all $N$ shares to reconstruct (for $t = N$ additive sharing), and Shamir $t$-of-$N$ sharing over a prime field $\mathbb{F}_p$ guarantees information-theoretic secrecy for any coalition of size $\le t-1$.
  - Beaver-triple masked multiplications reveal only uniformly random masked values ($x - a$, $y - b$) to each node.

### T2. Single-Node Database / Storage Dump
- **Threat**: An attacker obtains a full disk/database dump of any single node (or up to $t-1$ nodes).
- **Mitigation**:
  - Each node holds only a single secret share, which is statistically independent of the underlying template.
  - Shares are encrypted at rest using a node-local key (separate from other nodes).
  - Node metadata stores only `user_id`, `key_version`, and `enrollment_timestamp` — never raw biometrics or plaintext embeddings.

### T3. Repeated Auth Endpoint Queries (Hill-Climbing / Score-Leak Attacks)
- **Threat**: An attacker submits crafted or perturbed probes repeatedly to the authentication endpoint, using returned similarity scores to iteratively reconstruct a matching biometric vector.
- **Mitigation**:
  - **Phase A**: Reconstruct only a quantized, thresholded decision/score rather than a high-precision float.
  - **Phase B**: Secure bit-decomposition comparison on shares so only a single accept/reject bit is revealed.
  - Per-user and per-IP rate limiting with exponential backoff / lockout.
  - Per-session nonces to prevent automated replay of identical requests.

### T4. Model Inversion from Stolen Template Shares
- **Threat**: An attacker with stolen template shares attempts to run a neural decoder (embedding $\to$ face image) to reconstruct the user's face.
- **Mitigation**:
  - Fewer than $t$ shares are uniformly random and contain zero usable information for a decoder.
  - Even if a cancelable template were reconstructed (e.g., $\ge t$ shares compromised), the user-specific key-seeded random projection and fixed-point quantization scramble the embedding geometry; without $K_u$, inverting back to the original embedding space fails, and the template can be revoked and re-issued with a new key $K'_u$ (unlinkable across applications/versions).

### T5. Probe Replay Attack
- **Threat**: An attacker captures valid probe shares from a previous authentication session and replays them to impersonate the user.
- **Mitigation**:
  - Every authentication session binds a fresh cryptographic nonce (and timestamp window) verified by the nodes/gateway before accepting shares; replayed nonces are rejected.

### T6. Presentation Attacks (Out of Scope Cryptographically, Interface Provided)
- **Threat**: Physical spoofing (printed photo, screen replay, mask) presented to the camera/sensor.
- **Mitigation**: Out of scope for the distributed cryptographic protocol, but `client/` provides a pluggable `LivenessHook` interface invoked prior to feature extraction so liveness detection can be enforced on-device.

---

## 4. Explicitly NOT Protected (Out of Scope)

1. **Malicious / Active Adversary Nodes**: Nodes that deviate from the protocol, drop messages, inject corrupted shares, or forge intermediate Beaver-triple products are **not** defended against. PrivBio assumes the semi-honest model (no MACs/SPDZ-style active security).
2. **Compromised Client Device**: If the user's device is infected with malware or compromised at the OS level, the attacker can directly read the raw biometric, plaintext embedding, or user projection key $K_u$ before secret sharing occurs.
3. **Collusion of $\ge t$ Nodes**: If $t$ or more nodes collude (or $N$ nodes in additive mode), they can reconstruct the cancelable fixed-point template. (They still cannot recover the raw biometric without $K_u$, and the template can be revoked.)
4. **Compromised Trusted Dealer**: In the offline Beaver-triple generation phase, a compromised dealer could collude with nodes or learn shares if not replaced by an OT-based protocol.
5. **Physical Presentation / Spoofing Attacks**: Defending against fake biometrics at the sensor is delegated to the external `LivenessHook` implementation.
6. **Hardware / Microarchitectural Side Channels**: Beyond constant-time comparisons in sensitive Python checks, hardware side channels (e.g., Spectre, power analysis) are out of scope.
