"""Generate development mTLS certificates (CA, 3 nodes, and client) for PrivBio."""

from __future__ import annotations

import argparse
import datetime
import ipaddress
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def _generate_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _write_pem_key(key: rsa.RSAPrivateKey, path: Path) -> None:
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )


def _write_pem_cert(cert: x509.Certificate, path: Path) -> None:
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def generate_mtls_certs(
    certs_dir: Path = Path("certs"),
    node_names: tuple[str, ...] = ("node1", "node2", "node3"),
    days_valid: int = 365,
) -> Path:
    """Create a local dev CA, node server/client certs, and a client cert in ``certs_dir``."""
    certs_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.UTC)

    # 1. Root CA
    ca_key = _generate_key()
    ca_subject = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PrivBio Dev CA"),
            x509.NameAttribute(NameOID.COMMON_NAME, "PrivBio-Root-CA"),
        ]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_subject)
        .issuer_name(ca_subject)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=days_valid))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    _write_pem_key(ca_key, certs_dir / "ca.key")
    _write_pem_cert(ca_cert, certs_dir / "ca.crt")

    # 2. Node certs (both serverAuth and clientAuth for node-to-node + client-to-node mTLS)
    for node_name in node_names:
        node_key = _generate_key()
        subject = x509.Name(
            [
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PrivBio Node"),
                x509.NameAttribute(NameOID.COMMON_NAME, node_name),
            ]
        )
        san = x509.SubjectAlternativeName(
            [
                x509.DNSName(node_name),
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            ]
        )
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(ca_subject)
            .public_key(node_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=days_valid))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(san, critical=False)
            .add_extension(
                x509.ExtendedKeyUsage(
                    [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]
                ),
                critical=False,
            )
            .sign(ca_key, hashes.SHA256())
        )
        _write_pem_key(node_key, certs_dir / f"{node_name}.key")
        _write_pem_cert(cert, certs_dir / f"{node_name}.crt")

    # 3. Client & Gateway certs
    for entity in ("client", "gateway"):
        ekey = _generate_key()
        esubject = x509.Name(
            [
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PrivBio"),
                x509.NameAttribute(NameOID.COMMON_NAME, entity),
            ]
        )
        ecert = (
            x509.CertificateBuilder()
            .subject_name(esubject)
            .issuer_name(ca_subject)
            .public_key(ekey.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=days_valid))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.DNSName(entity),
                        x509.DNSName("localhost"),
                        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    ]
                ),
                critical=False,
            )
            .add_extension(
                x509.ExtendedKeyUsage(
                    [ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]
                ),
                critical=False,
            )
            .sign(ca_key, hashes.SHA256())
        )
        _write_pem_key(ekey, certs_dir / f"{entity}.key")
        _write_pem_cert(ecert, certs_dir / f"{entity}.crt")

    return certs_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dev mTLS certificates.")
    parser.add_argument("--certs-dir", type=Path, default=Path("certs"))
    args = parser.parse_args()
    out = generate_mtls_certs(certs_dir=args.certs_dir)
    print(f"Generated mTLS certificates in {out}")


if __name__ == "__main__":
    main()
