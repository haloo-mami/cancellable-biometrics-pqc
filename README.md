# Cancellable Fingerprint Templates with Post-Quantum Cryptographic Protection

Research implementation exploring cancellable fingerprint-template protection, approximate matching, lifecycle controls, security evaluation, and an experimental cryptographic wrapper for stored template records.

## What this repository contains

- Key-conditioned binary sketch generation and HMAC-tagged template protection.
- Enrollment, verification, revocation, renewal, and challenge/replay controls.
- Research workflows evaluating recognition performance, revocability, selected linkability attacks, and inversion/compromise scenarios.
- An experimental stored-template protection wrapper comparing classical P-256 ECDH, post-quantum ML-KEM-768, and hybrid key establishment, with HKDF-SHA256 and AES-256-GCM.
- Automated tests and research documentation describing assumptions, measured results, and limitations.

## Architecture at a glance

1. Supplied fingerprint embeddings are normalized and transformed using training/validation-controlled configurations.
2. A keyed transform produces binary sketch blocks.
3. Independent key material is used to generate HMAC tags.
4. The protected template vault stores tags and public context rather than the original embedding or raw sketch values.
5. Verification compares tag agreement under the active enrollment context and challenge.
6. Separate research workflows evaluate recognition, lifecycle behaviour, selected attacks, and cryptographic-wrapper performance.

See [ARCHITECTURE.md](ARCHITECTURE.md), [docs/FOUR_PROPERTY_RESEARCH.md](docs/FOUR_PROPERTY_RESEARCH.md), and [docs/SECURITY_ARGUMENT.md](docs/SECURITY_ARGUMENT.md).

## Cryptographic protection modes

The optional wrapper protects a serialized template record; it does not replace the cancellable-template generation or matching pipeline.

| Mode | Key establishment | Record encryption |
|---|---|---|
| Classical | P-256 ECDH | AES-256-GCM |
| PQC | ML-KEM-768 | AES-256-GCM |
| Hybrid | P-256 ECDH + ML-KEM-768 | AES-256-GCM |

HKDF-SHA256 derives the record-encryption key. See [docs/CRYPTO_ADDITIONAL_TESTS.md](docs/CRYPTO_ADDITIONAL_TESTS.md) and [docs/HYBRID_COMPROMISE_EXPERIMENT.md](docs/HYBRID_COMPROMISE_EXPERIMENT.md).

## Setup

Python 3.10 or newer is required. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the test suite:

```bash
python -m pytest -q
```

Run the CLI help:

```bash
python workflow.py --help
```

Research workflows require compatible fingerprint-embedding datasets and model checkpoints. Those datasets, checkpoints, vaults, generated run folders, and secret material are intentionally not included in this public repository. Consult the research protocol documentation before running experiments.

## Security and research limitations

This is an academic research prototype, not a production biometric system, cryptographic certification, or proof of unconditional biometric irreversibility or unlinkability. Results are conditional on stated assumptions and tested attacker models. The repository documents successful attacks under full-secret compromise and recognition-performance limitations; these must not be omitted when interpreting the results.

- Full-secret compromise produced accepted substitutes in the reported test targets; unconditional non-invertibility is not established.
- Selected linkability experiments do not establish general statistical unlinkability.
- Recognition results are dataset- and protocol-specific; one dataset exceeded the stated EER degradation tolerance.
- Tests validate implementation behaviour; they are not a formal cryptographic proof.
- The hybrid KDF dependency test is a sanity check, not a proof of robust-combiner security.
- ML-KEM/PQC runtime tests require the optional `pqcrypto` dependency and must be run in an environment where it is installed. The recorded Step 3 validation environment did not have `pqcrypto`, so that run does not establish successful ML-KEM/hybrid runtime round trips.

Read [docs/RESEARCH_VALIDATION.md](docs/RESEARCH_VALIDATION.md), [docs/SECURITY_VALIDATION.md](docs/SECURITY_VALIDATION.md), and [paper/VALIDATION.md](paper/VALIDATION.md) before relying on any reported claim.

## Data, credentials, and privacy

No raw fingerprint images, embedding datasets, generated vaults, private keys, peppers, local secret stores, or experiment output directories are included. Never commit real biometric data, credentials, private keys, `.env` files, or generated vaults. Use synthetic or properly licensed data for reproducible demonstrations.

## Research status

This repository is a research prototype. Experimental findings should be described with their dataset, sample size, threat model, and limitations. The source and documentation are provided for review and reproducibility, subject to the availability and provenance of the original datasets and checkpoints.
