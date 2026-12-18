# Codebase and protected-template protocol

`workflow.py`, `python -m cancelable`, and the installed `fingerprint-workflow` command all call `cancelable.cli`. Tagged protection is the default. `secure-run` forces external-secret protection and fails closed without the secret. Older float-template and commitment modules mentioned in historical documents are not present in the current source tree.

| Module | Responsibility |
|---|---|
| `cli.py` | Public commands, aliases, argument validation, and exit codes |
| `workflow.py` | Dataset selection, checkpoint reuse, training, and aggregate reports |
| `data.py` | Embeddings, labels, normalization, subject splits, and input hashes |
| `model.py`, `pipeline.py` | Training-only PCA, diffusion, four losses, and original evaluations |
| `tagged.py` | Sketch blocks, independent HMAC tags, approximate matching |
| `tagged_pipeline.py` | Validation selection, test evaluation, adaptive attack, lifecycle examples |
| `tagged_vault.py` | Authenticated registry, challenges, verification, export, and renewal |
| `secret_store.py` | DPAPI on Windows; external-key Fernet elsewhere |
| `template_secret.py` | External template secret loading, public identifier, and policy binding for `run --one-way` |
| `research.py` | Secure four-property experiment orchestration, validation-selected feature/sketch settings, linkage attackers, real lifecycle checks and reports |
| `research_metrics.py` | Histogram system linkability, balanced logistic linkage attacker, identity-weighted paired bootstrap and finite attack intervals |

## Enrollment and query flow

```mermaid
flowchart TD
    E[Distinct enrollment embeddings] --> C[Normalize enrollment centroid]
    C --> D[Key-conditioned feature transform]
    D --> B[Key-derived binary sketch blocks]
    B --> H[Independent HMAC tag key]
    H --> R[Authenticated template registry]
    K[Two fresh secret keys] --> D
    K --> H
    K --> S[Separate encrypted key stores]
    Q[Fresh query embedding] --> T[Transform and tag with active context]
    CH[Single-use expiring challenge] --> T
    T --> P[Authenticate query response]
    P --> V[Check proof and active version]
    R --> V
    V --> M[Compare matching tag fraction against policy threshold]
    M --> A[Acceptance decision]
```

Model and policy are bound by a model hash. Registry authentication covers stored templates and matching metadata. Each version has an application-specific handle, nonce, and independent transformation and tag keys. An exported template contains public context and tags, without either key, embeddings, float features, or untagged block values.

With `run --one-way`, the local tag key becomes a random seed. The tagger derives the effective HMAC key from that seed, enrollment context, nonce, configuration, and `CANCELABLE_TEMPLATE_PEPPER`. This external secret is never written to the vault. The effective key also authenticates records and query proofs. V2 policy and vault metadata bind the protection mode and public secret identifier; missing secrets and mismatches fail closed. See [ONE_WAY_PROTECTION.md](docs/ONE_WAY_PROTECTION.md).

Renewal prepares a fresh enrollment, disables the old version, and removes its keys. Challenges live in memory and are consumed once. A repeated response, old version, altered payload, or bare exported template is rejected. The local verifier creates and consumes a challenge within the same vault instance; a remote deployment must preserve challenge state within a trusted service.

## Measurement and trust boundaries

Training, validation, and test partitions contain different fingers. Configuration and thresholds come from validation. Genuine probes are separate impressions from enrollment. Impostor probes use the claimed finger's keys, preventing artificial accuracy from giving each impostor a different transformation.

Database-only and transformation-key-only privacy claims depend on keeping the independent tag key secret; reports do not invent empirical attack rates for untested cases. The both-keys-compromised audit enumerates small block values under the stolen tag key and optimizes an embedding against their sign constraints. It currently succeeds, so full irreversibility is not claimed.

The external-secret mode separately tests local-key enumeration with the pepper withheld and adaptive inversion after full-secret compromise. Blocking the former is the database-theft protection being implemented; success in the latter remains visible in the report. XOR sectors are attacked through a smooth parity objective with multiple initializations, not declared safe when individual blocks are unknown. No configuration sets `fully_irreversible` to true. The conditional hybrid argument and its explicit auxiliary-information assumption are documented in [SECURITY_ARGUMENT.md](docs/SECURITY_ARGUMENT.md).

Tests cover synthetic end-to-end training and issuance, provenance, active versions, response replay, registry modification, revocation, rotation, authenticated export, read-only evaluation, and baseline command compatibility. They verify implementation behavior rather than proving biometric security.
