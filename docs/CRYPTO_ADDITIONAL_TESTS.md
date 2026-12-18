# Additional cryptography regression tests

This update adds three test cases to `tests/test_crypto_protection.py`:

- Authenticated-header tampering: modifies the AES-GCM AAD fields `salt` and `nonce` and expects decryption to fail.
- Hybrid KDF dependency sanity check: verifies that changing either input shared secret changes the HKDF output for the hybrid mode.

The hybrid KDF test is a construction-level sanity check only. It is not a formal proof of robust-combiner security, a cryptanalysis result, or a substitute for testing the complete ML-KEM/P-256 protocol.

## Validation environment for this update

- Python 3.13.5
- `cryptography` 46.0.4
- `pytest` 9.0.2
- `pqcrypto` unavailable in this environment
- Full test suite: 134 passed

Because `pqcrypto` was unavailable, the existing optional test followed its documented missing-dependency path. This run does **not** establish successful ML-KEM-768 or hybrid runtime round trips. Run the crypto CLI self-test in an environment with the project's `pqcrypto` dependency installed to validate those modes.
