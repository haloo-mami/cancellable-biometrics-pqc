# One-way template protection with an external secret

The threat model is theft of exported templates or the template database while a separately managed random 256-bit secret stays private. This is conditional protection of the stored sketch, not proof of irreversibility after every secret is compromised.

## Run

Supply `CANCELABLE_TEMPLATE_PEPPER` through a secret manager as 64 hexadecimal characters representing 32 random bytes. The application does not generate, print, or persist this secret. A human password or a public experiment seed is unsuitable. Keep the value available to the trusted tagger across process restarts.

```powershell
$env:CANCELABLE_TEMPLATE_PEPPER = "<64 hex characters from your secret manager>"
python workflow.py run --one-way
```

Outputs default to `runs-one-way/`. `--output` can select another new directory. Cached model checkpoints and their training provenance checks are retained. The generated policy selects `key-conditioned-tagged-lsh-peppered-v2`. Enrollment, verification, export, renewal, evaluation, and attack commands infer protection from that policy. Pass its matching vault explicitly with `--vault` for lifecycle commands.

An unset, malformed, or incorrect secret raises an error. A public identifier derived from the random secret detects accidental changes. No secret value appears in a command-line argument, protected record, policy, registry, report, or encrypted local key store. The identifier is a consistency check, not an authentication mechanism for a malicious policy editor.

## Construction

The diffusion and binary sketch stages remain unchanged. For each enrollment version, generate a random transformation key, a random local tag seed, and a random nonce. Derive an effective 32-byte HMAC key:

```text
effective_key = HMAC-SHA256(external_pepper,
    domain || canonical_context || canonical_configuration || nonce || local_tag_seed)
tag[index] = HMAC-SHA256(effective_key,
    tag_domain || canonical_context || canonical_configuration || nonce || index || block_value)
```

Domains are fixed versioned byte strings. Context binds application, pseudonymous handle, version, and model digest. Block tags use a distinct domain from key derivation. Registry authentication and challenge proofs also use the effective key, with their existing distinct domains. Compromise of the local tag seed alone therefore does not allow recomputing block tags or forging these authentication values.

The template contains tags and public configuration, context, nonce, and protection metadata. It contains no embedding, float feature vector, sketch values, local seed, external secret, or effective HMAC key. The local key files store the transformation key and local tag seed under the existing encrypted-store mechanism. The external secret is supplied at runtime rather than saved in either file.

For the same context and sketches, the tag equality pattern is preserved: a pair of equal block values yields equal tags. Recognition scores and calibration remain equivalent to the original scheme, except for the negligible possibility of a hash collision. The implementation verifies tag scores against raw sketch equality during evaluation. Changing enrollment context during renewal changes the sketch as before; this does not promise identical scores across enrollment versions.

HMAC security assumes a secret, randomly chosen key. See [RFC 2104, security considerations](https://www.rfc-editor.org/rfc/rfc2104.html#section-6). This construction does not derive cryptographic entropy from the biometric itself.

## Attack reporting

`secure-run` forces this protection mode and fails closed without the external
secret. See [SECURITY_ARGUMENT.md](SECURITY_ARGUMENT.md) for the conditional
hybrid argument, explicit assumptions, and research limits. XOR folding is also
audited through direct sector parity optimization; it does not change
`fully_irreversible` to true or establish security after full-secret compromise.

The audit distinguishes these cases:

| Case | Report |
|---|---|
| Database theft | Conditional design claim; no invented cryptanalytic success rate |
| Both local keys stolen, external secret private | Exhaustive block enumeration under the stolen tag seed; reports the block-recovery rate for this specific attack |
| External secret and both local keys stolen | Recover the effective key, enumerate blocks, and run the existing embedding pre-image attack |

`both_keys_compromised.success_rate` is `null` in the new mode: the enumerator is tested, but this is not an empirical measurement of every possible pre-image attack. `block_enumeration_recovery_rate` reports its actual result. `all_secrets_compromised` contains the full-compromise attack results, including successes. `fully_irreversible` remains false because the code does not establish that stronger property.

The threat model excludes a tagging oracle, compromised capture or tagger processes, secrets exposed through memory dumps, physical fingerprint reconstruction, and security of the original embedding extractor. The local environment-variable integration is not an HSM or a separately deployed service. Production isolation requires running the tagger in an appropriately protected trust domain or integrating an external key service; those integrations are outside this change.

## Existing enrollments and secret changes

Original v1 templates and policies remain readable with their existing commands and keys. New protection requires a new policy, new vault, and fresh enrollment; a secret cannot be added to an exported record without access to enrollment data. The workflow refuses to overwrite a dataset output directory with a different mode or secret. Vault loading also rejects mismatched protection metadata.

Keep the external secret unchanged during normal per-subject rotation. Rotation renews the transformation key, tag seed, nonce, handle, and version, revokes the predecessor, and removes its local keys. To change the external secret, create a new output directory and vault, then enroll again. Losing the external secret makes its enrollments unusable until it is restored; the application cannot recover it from the database.

## Verification

```powershell
python -m pytest -q
```

Tests cover matching equivalence, failure of enumeration using a stolen local seed, success after effective-key compromise, absence of the secret and effective key from persisted data, rejection of local-seed proof and registry forgeries, restart, rotation, revocation, missing and incorrect secrets, attempted downgrade, read-only evaluation, and end-to-end CLI behavior for both schemes.
