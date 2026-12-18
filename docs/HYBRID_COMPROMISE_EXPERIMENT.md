# Hybrid component-compromise experiment

## Purpose

This experiment evaluates the hybrid key-derivation step used by
`cancelable/crypto_protection.py`. It uses the exact `_derive_key` function
that combines the P-256 ECDH and ML-KEM shared secrets through HKDF-SHA256.

## Run

From the repository root:

```bash
python tools/hybrid_compromise_experiment.py --output runs-one-way/hybrid_compromise_results.json
```

## Scenarios

- **A — P-256 secret only:** retain the P-256 secret and substitute an
  independent random guess for the unknown ML-KEM secret. The candidate key
  should not match the legitimate hybrid AES key.
- **B — ML-KEM secret only:** retain the ML-KEM secret and substitute an
  independent random guess for the unknown P-256 secret. The candidate key
  should not match the legitimate hybrid AES key.
- **C — Both secrets:** derive using both actual component secrets. The
  candidate key should match the legitimate hybrid AES key.

The salt and KDF parameters are treated as public, as they are in the
self-describing encrypted package. The experiment does not print or save the
synthetic secrets or derived AES keys.

## Interpretation and limitations

Passing A and B shows that the tested single-secret guesses do not reproduce
the derived key, while passing C confirms that the derivation is reproducible
when both component secrets are available. This is a controlled KDF-level
sanity experiment. It is **not** a cryptanalytic attack, a formal proof of a
robust hybrid combiner, or evidence that either underlying algorithm is
unbreakable. A stronger security claim requires analysis of the precise
combiner and protocol, including secret independence, transcript/context
binding, authentication, and implementation details.
