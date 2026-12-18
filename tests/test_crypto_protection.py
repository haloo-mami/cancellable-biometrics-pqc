import json

import pytest

from cancelable.crypto_protection import (
    decrypt_bytes,
    encrypt_bytes,
    generate_keypair_bundle,
)


def test_classical_roundtrip_and_tamper_rejection(tmp_path):
    keys = tmp_path / "keys"
    generate_keypair_bundle(keys, "test-passphrase")
    public_path = keys / "public_keys.json"
    private_path = keys / "private_keys.encrypted.json"
    original = b'{"template":{"tags":["abc"]},"version":1}\n'

    package = encrypt_bytes(original, "classical", public_path)
    assert decrypt_bytes(package, "classical", private_path, "test-passphrase") == original

    altered = json.loads(package)
    import base64
    ciphertext = bytearray(base64.b64decode(altered["ciphertext"]))
    ciphertext[-1] ^= 0x01
    altered["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")
    with pytest.raises(ValueError, match="Decryption failed"):
        decrypt_bytes(json.dumps(altered).encode(), "classical", private_path, "test-passphrase")


def test_classical_rejects_wrong_passphrase(tmp_path):
    keys = tmp_path / "keys"
    generate_keypair_bundle(keys, "right-passphrase")
    package = encrypt_bytes(b"template", "classical", keys / "public_keys.json")
    with pytest.raises(ValueError, match="Decryption failed"):
        decrypt_bytes(package, "classical", keys / "private_keys.encrypted.json", "wrong-passphrase")


def test_pqc_mode_requires_ml_kem_dependency_or_roundtrips(tmp_path):
    keys = tmp_path / "keys"
    generate_keypair_bundle(keys, "test-passphrase")
    public = json.loads((keys / "public_keys.json").read_text())
    if not public.get("ml_kem_768_available"):
        with pytest.raises(RuntimeError, match="pqcrypto"):
            encrypt_bytes(b"template", "pqc", keys / "public_keys.json")
        return
    for mode in ("pqc", "hybrid"):
        package = encrypt_bytes(b"template", mode, keys / "public_keys.json")
        assert decrypt_bytes(package, mode, keys / "private_keys.encrypted.json", "test-passphrase") == b"template"


@pytest.mark.parametrize("mode", ["classical", "pqc", "hybrid"])
@pytest.mark.parametrize("field", ["salt", "nonce"])
def test_all_modes_reject_authenticated_header_tampering(tmp_path, mode, field):
    """Changing salt/nonce in any supported mode must invalidate AES-GCM AAD."""
    import base64

    keys = tmp_path / "keys"
    generate_keypair_bundle(keys, "test-passphrase")
    public_path = keys / "public_keys.json"
    private_path = keys / "private_keys.encrypted.json"
    public = json.loads(public_path.read_text())
    if mode in ("pqc", "hybrid") and not public.get("ml_kem_768_available"):
        pytest.skip("pqcrypto ML-KEM-768 is not installed")

    package = encrypt_bytes(b"template-header-test", mode, public_path)
    altered = json.loads(package)

    raw = bytearray(base64.b64decode(altered["header"][field]))
    raw[0] ^= 0x01
    altered["header"][field] = base64.b64encode(raw).decode("ascii")

    with pytest.raises(ValueError, match="Decryption failed"):
        decrypt_bytes(json.dumps(altered).encode(), mode, private_path, "test-passphrase")


@pytest.mark.parametrize("mode", ["classical", "pqc", "hybrid"])
def test_all_modes_reject_ciphertext_tampering(tmp_path, mode):
    """Changing encrypted payload bytes must be rejected in every mode."""
    import base64

    keys = tmp_path / "keys"
    generate_keypair_bundle(keys, "test-passphrase")
    public_path = keys / "public_keys.json"
    private_path = keys / "private_keys.encrypted.json"
    public = json.loads(public_path.read_text())
    if mode in ("pqc", "hybrid") and not public.get("ml_kem_768_available"):
        pytest.skip("pqcrypto ML-KEM-768 is not installed")

    package = encrypt_bytes(b"template-ciphertext-test", mode, public_path)
    altered = json.loads(package)
    ciphertext = bytearray(base64.b64decode(altered["ciphertext"]))
    ciphertext[-1] ^= 0x01
    altered["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")

    with pytest.raises(ValueError, match="Decryption failed"):
        decrypt_bytes(json.dumps(altered).encode(), mode, private_path, "test-passphrase")


def test_hybrid_kdf_depends_on_both_component_secrets():
    """Sanity-check that neither component alone reproduces the hybrid KDF output.

    This is a construction-level regression test, not a formal security proof
    or a substitute for cryptanalysis of the hybrid combiner.
    """
    from cancelable.crypto_protection import _derive_key

    classical_secret = b"C" * 32
    pqc_secret = b"P" * 32
    salt = b"S" * 32

    actual = _derive_key([classical_secret, pqc_secret], salt, "hybrid")
    candidate_with_unknown_pqc = _derive_key(
        [classical_secret, b"\x00" * len(pqc_secret)], salt, "hybrid"
    )
    candidate_with_unknown_classical = _derive_key(
        [b"\x00" * len(classical_secret), pqc_secret], salt, "hybrid"
    )

    assert len(actual) == 32
    assert candidate_with_unknown_pqc != actual
    assert candidate_with_unknown_classical != actual


def test_hybrid_compromise_experiment_scenarios_pass():
    """The KDF-level compromise sanity experiment has the expected outcomes."""
    from tools.hybrid_compromise_experiment import run_experiment

    result = run_experiment()
    outcomes = {scenario["id"]: scenario for scenario in result["scenarios"]}
    assert outcomes["A"]["result"] == "PASS"
    assert outcomes["A"]["candidate_matches_real_aes_key"] is False
    assert outcomes["B"]["result"] == "PASS"
    assert outcomes["B"]["candidate_matches_real_aes_key"] is False
    assert outcomes["C"]["result"] == "PASS"
    assert outcomes["C"]["candidate_matches_real_aes_key"] is True
