# Experimental cryptographic wrapper: implementation and test report

## Added

- `cancelable/crypto_protection.py`: P-256 ECDH, ML-KEM-768, and experimental hybrid key establishment; HKDF-SHA256; AES-256-GCM encryption of serialized template bytes; passphrase-protected private-key bundle.
- `cancelable/crypto_cli.py`: key generation, encrypt, decrypt, and self-test commands.
- `tests/test_crypto_protection.py`: round-trip, tamper rejection, wrong passphrase, and optional ML-KEM dependency checks.
- `pqcrypto>=0.3.4` added to `requirements.txt`; usage instructions added to `README.md`.

## Validation performed in this environment

- Full test suite: **131 passed**.
- Actual existing input tested: `runs-one-way/NIST_SD4_embeddings/protected_template.json` (19,502 bytes).
- Classical P-256 ECDH + HKDF-SHA256 + AES-256-GCM: round-trip **PASS**; SHA-256 of recovered bytes: `a85b9b9b7e6db889941cab16f86faa441f8cd7fe5c7c4751ac66c6ce647e9380`.
- Tampered ciphertext rejection: **PASS**.
- Classical encrypted package size in this run: 26,388 bytes.
- ML-KEM-768 / hybrid: **not runtime-tested here** because `pqcrypto` is not installed and this environment could not reach the package index. The code fails with an explanatory message if these modes are selected without ML-KEM support. The added test checks that expected failure path; it does not count as a successful PQC test.

## Important scope notes

This is an experimental wrapper around a serialized template file. It does not replace or encrypt the live vault's `templates.json` in-place, because the current verification code needs its template structure in memory. It does not change cancellable-template generation or matching. The hybrid construction is experimental and has not been formally analyzed or audited. Passing round-trip and tamper tests does not prove end-to-end biometric security.
