# Security Notes & Simplifications

This document tracks every cryptographic or architectural simplification in PrivBio, why it exists, and the production upgrade path.

## 1. Trusted Dealer for Beaver Triples (Stage 5)
- **Simplification**: Beaver triples $(a, b, c)$ with $c = a \cdot b \pmod{2^{64}}$ are generated in an offline phase by a trusted dealer and distributed as shares to the $N$ nodes.
- **Impact**: A compromised dealer could learn the triple shares and, if colluding with nodes, compromise privacy.
- **Production Path**: Replace the trusted dealer with interactive Oblivious Transfer (OT) / Homomorphic Encryption (e.g., MASCOT / Overdrive offline phase) so no single party ever knows $(a, b, c)$.

## 2. Semi-Honest Adversary Model
- **Simplification**: Nodes are assumed to be honest-but-curious (follow the protocol, no active tampering).
- **Impact**: A malicious node can cause incorrect authentication results or attempt selective-failure attacks without detection.
- **Production Path**: Add information-theoretic MACs over $\mathbb{Z}_{2^{64}}$ (e.g., SPDZ2k) and zero-knowledge proofs of share consistency.

## 3. Fixed-Point Arithmetic Precision (Stage 2 & 3)
- **Simplification**: Embeddings are quantized to 16.16 signed fixed-point representation inside $\mathbb{Z}_{2^{64}}$.
- **Impact**: Small quantization error vs. float32; inner product of two 16.16 values requires a $2^{16}$ right-shift (truncation) when interpreting the result. Local truncation of secret-shared values in $\mathbb{Z}_{2^{64}}$ has a known 1-ULP wraparound probability if the secret is near $2^{63}$, which is negligible for normalized embeddings ($\|v\|_2 = 1$, values in $[-1, 1]$).

## 4. Python Constant-Time Limitations
- **Simplification**: Core ring arithmetic uses NumPy (`uint64`) and Python `hmac.compare_digest` for tag/hash/bit checks.
- **Impact**: Python/NumPy interpreters are not strictly constant-time against cache-timing attacks at the CPU instruction level.
