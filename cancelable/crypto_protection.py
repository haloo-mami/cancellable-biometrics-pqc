"""Experimental template-at-rest encryption: classical, ML-KEM, and hybrid modes.

This module encrypts serialized template bytes without changing the cancellable
biometric representation or matching algorithm. It is a research prototype,
not a reviewed production protocol.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

SCHEMA = "btp-template-encryption-v1"
MODES = ("classical", "pqc", "hybrid")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(value: str) -> bytes:
    return base64.b64decode(value.encode("ascii"), validate=True)


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _kem_module():
    try:
        from pqcrypto.kem import ml_kem_768
    except ImportError as exc:
        raise RuntimeError(
            "PQC/hybrid modes require pqcrypto with ML-KEM-768 support. "
            "Install the dependency listed in requirements.txt in your project environment."
        ) from exc
    return ml_kem_768


def _derive_key(shared_parts: list[bytes], salt: bytes, mode: str) -> bytes:
    # Length-prefix every secret to avoid ambiguous concatenation.
    ikm = b"".join(len(part).to_bytes(4, "big") + part for part in shared_parts)
    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=salt,
        info=(b"btp-cancellable-template/" + mode.encode("ascii") + b"/aes-256-gcm/v1"),
    ).derive(ikm)


def _private_bundle_bytes(private: dict[str, bytes], passphrase: str) -> bytes:
    if not passphrase:
        raise ValueError("A non-empty passphrase is required to protect private keys.")
    salt, nonce = os.urandom(16), os.urandom(12)
    kdf = Scrypt(salt=salt, length=32, n=2**14, r=8, p=1)
    wrapping_key = kdf.derive(passphrase.encode("utf-8"))
    clear = _canonical({k: _b64(v) for k, v in private.items()})
    aad = b"btp-private-key-bundle-v1"
    encrypted = AESGCM(wrapping_key).encrypt(nonce, clear, aad)
    return _canonical({
        "schema": "btp-private-key-bundle-v1", "kdf": "scrypt-n16384-r8-p1",
        "salt": _b64(salt), "nonce": _b64(nonce), "aad": _b64(aad), "ciphertext": _b64(encrypted),
    })


def _load_private_bundle(path: str | Path, passphrase: str) -> dict[str, bytes]:
    try:
        bundle = json.loads(Path(path).read_text(encoding="utf-8"))
        if bundle.get("schema") != "btp-private-key-bundle-v1":
            raise ValueError("Unsupported private-key bundle format.")
        salt, nonce = _unb64(bundle["salt"]), _unb64(bundle["nonce"])
        aad = _unb64(bundle["aad"])
        wrapping_key = Scrypt(salt=salt, length=32, n=2**14, r=8, p=1).derive(passphrase.encode("utf-8"))
        clear = AESGCM(wrapping_key).decrypt(nonce, _unb64(bundle["ciphertext"]), aad)
        values = json.loads(clear.decode("utf-8"))
        return {k: _unb64(v) for k, v in values.items()}
    except Exception as exc:
        raise ValueError("Could not unlock private-key bundle; check the passphrase and file integrity.") from exc


def generate_keypair_bundle(directory: str | Path, passphrase: str) -> dict[str, str]:
    """Create public keys and a passphrase-encrypted private-key bundle."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ec_private = ec.generate_private_key(ec.SECP256R1())
    ec_private_der = ec_private.private_bytes(
        serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    ec_public_der = ec_private.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    private = {"p256_private_der": ec_private_der}
    public = {"p256_public_der": _b64(ec_public_der)}
    try:
        kem = _kem_module()
        kem_public, kem_private = kem.keygen()
        private["ml_kem_768_private"] = kem_private
        public["ml_kem_768_public"] = _b64(kem_public)
        public["ml_kem_768_available"] = True
    except RuntimeError:
        # Classical key generation remains usable without the optional PQC dependency.
        public["ml_kem_768_available"] = False
    public["schema"] = "btp-public-key-bundle-v1"
    public_path = directory / "public_keys.json"
    private_path = directory / "private_keys.encrypted.json"
    public_path.write_bytes(_canonical(public))
    private_path.write_bytes(_private_bundle_bytes(private, passphrase))
    try:
        os.chmod(private_path, 0o600)
    except OSError:
        pass
    return {"public_keys": str(public_path), "private_keys": str(private_path)}


def encrypt_bytes(plaintext: bytes, mode: str, public_key_path: str | Path) -> bytes:
    """Encrypt bytes into a self-describing JSON package."""
    if mode not in MODES:
        raise ValueError(f"Mode must be one of: {', '.join(MODES)}")
    public = json.loads(Path(public_key_path).read_text(encoding="utf-8"))
    if public.get("schema") != "btp-public-key-bundle-v1":
        raise ValueError("Unsupported public-key bundle format.")

    shared_parts: list[bytes] = []
    header: dict[str, Any] = {"schema": SCHEMA, "mode": mode, "cipher": "AES-256-GCM", "kdf": "HKDF-SHA256"}
    if mode in ("classical", "hybrid"):
        recipient_public = serialization.load_der_public_key(_unb64(public["p256_public_der"]))
        if not isinstance(recipient_public, ec.EllipticCurvePublicKey) or not isinstance(recipient_public.curve, ec.SECP256R1):
            raise ValueError("Recipient public key is not a P-256 key.")
        ephemeral = ec.generate_private_key(ec.SECP256R1())
        shared_parts.append(ephemeral.exchange(ec.ECDH(), recipient_public))
        header["ephemeral_p256_public_der"] = _b64(ephemeral.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo))
    if mode in ("pqc", "hybrid"):
        kem = _kem_module()
        if not public.get("ml_kem_768_available") or "ml_kem_768_public" not in public:
            raise RuntimeError("This key bundle has no ML-KEM-768 public key. Regenerate it with pqcrypto installed.")
        kem_ciphertext, kem_shared = kem.encaps(_unb64(public["ml_kem_768_public"]))
        shared_parts.append(kem_shared)
        header["ml_kem_768_ciphertext"] = _b64(kem_ciphertext)

    salt, nonce = os.urandom(32), os.urandom(12)
    header["salt"] = _b64(salt)
    header["nonce"] = _b64(nonce)
    aad = _canonical(header)
    key = _derive_key(shared_parts, salt, mode)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
    package = {"header": header, "ciphertext": _b64(ciphertext)}
    return _canonical(package)


def decrypt_bytes(package_bytes: bytes, mode: str, private_key_path: str | Path, passphrase: str) -> bytes:
    """Decrypt a package; authentication failure raises and no plaintext is returned."""
    try:
        package = json.loads(package_bytes.decode("utf-8"))
        header, ciphertext = package["header"], _unb64(package["ciphertext"])
        if header.get("schema") != SCHEMA or header.get("mode") != mode or mode not in MODES:
            raise ValueError("Package schema or mode mismatch.")
        if header.get("cipher") != "AES-256-GCM" or header.get("kdf") != "HKDF-SHA256":
            raise ValueError("Unsupported cipher or KDF.")
        private = _load_private_bundle(private_key_path, passphrase)
        shared_parts: list[bytes] = []
        if mode in ("classical", "hybrid"):
            ec_private = serialization.load_der_private_key(private["p256_private_der"], password=None)
            ephemeral_public = serialization.load_der_public_key(_unb64(header["ephemeral_p256_public_der"]))
            if not isinstance(ec_private, ec.EllipticCurvePrivateKey) or not isinstance(ec_private.curve, ec.SECP256R1):
                raise ValueError("Private key is not a P-256 key.")
            if not isinstance(ephemeral_public, ec.EllipticCurvePublicKey) or not isinstance(ephemeral_public.curve, ec.SECP256R1):
                raise ValueError("Ephemeral key is not a P-256 key.")
            shared_parts.append(ec_private.exchange(ec.ECDH(), ephemeral_public))
        if mode in ("pqc", "hybrid"):
            kem = _kem_module()
            shared_parts.append(kem.decaps(private["ml_kem_768_private"], _unb64(header["ml_kem_768_ciphertext"])))
        salt, nonce = _unb64(header["salt"]), _unb64(header["nonce"])
        key = _derive_key(shared_parts, salt, mode)
        return AESGCM(key).decrypt(nonce, ciphertext, _canonical(header))
    except RuntimeError:
        raise
    except Exception as exc:
        raise ValueError("Decryption failed: wrong key/passphrase, corrupted package, or authentication failure.") from exc
