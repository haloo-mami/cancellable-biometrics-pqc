# Working protected-template mode

The default commands produce discrete, cancelable fingerprint templates with approximate matching. The earlier `tagged-*` names remain supported aliases. The BCH commitment experiment has been retired; its saved results are historical.

For the additional database-theft threat model, `run --one-way` selects a v2 scheme that derives effective tag keys from an external secret supplied as `CANCELABLE_TEMPLATE_PEPPER`. It writes to `runs-one-way/` by default and requires fresh enrollments. See [ONE_WAY_PROTECTION.md](docs/ONE_WAY_PROTECTION.md) for provisioning, security scope, and attack reporting. The measurements and files below describe the original v1 runs.

Run the complete tagged workflow:

```powershell
python workflow.py run
```

It validates and reuses existing per-dataset diffusion checkpoints, automatically trains missing checkpoints, selects settings on validation fingers, evaluates unseen test fingers, writes actual protected-template files, and exercises rotation, revocation, and replay rejection. Use `--retrain` to replace cached models intentionally.

## How the template is generated

1. Collect three distinct impressions of the same finger and combine their normalized embeddings into one enrollment centroid.
2. Transform the centroid with the existing trained key-conditioned diffusion model.
3. Apply key-derived random hyperplanes and keep only their binary signs.
4. Group the resulting bits into 256 blocks of 8 bits.
5. Replace each block value with an HMAC-SHA256 tag, using an independent secret tag key.
6. Store those 256 tags, a nonce, application-specific handle, version, and configuration. Store both keys separately in encrypted files. Enrollment embeddings, float features, and raw sketch values are not copied into the template registry.

A fresh query follows the same transform with the claimed identity's active keys and nonce. The matcher counts equal tags and compares their fraction with a validation-calibrated threshold. Unlike exact hash equality or full BCH recovery, approximate tag matching tolerates a subset of changed blocks.

The independent tag key is part of the design. It is separate from the key conditioning the diffusion transform. This is an extension of the original adaptation, not a claim that diffusion alone became irreversible.

## Measured results

All three datasets selected the diffusion feature source, 256 blocks, 8 bits per block, and three enrollment impressions. Queries use different impressions from enrollment. Parameters and thresholds were selected on validation identities; test identities remained held out.

| Dataset | Test EER | Genuine rejection at validation threshold | False acceptance at validation threshold |
|---|---:|---:|---:|
| FVC2004 DB2A | 4.31% | 3.56% | 5.20% |
| FVC2004 DB3A | 4.72% | 3.11% | 7.86% |
| NIST SD4 subset | 4.41% | 3.11% | 10.67% |

These are research operating points, not deployment-grade false-accept guarantees. `metrics.json` includes stricter validation FAR targets and their measured test rejection rates. To select and calibrate the entire workflow for a stricter target, use a new output directory:

```powershell
python workflow.py tagged-run --target-far 0.001 --output runs-tagged-strict
```

Finite validation FAR is not a guarantee about a new population. Thresholds trade false accepts against genuine rejections. Labels remain inferred as consecutive groups of eight; confirm the original extraction ordering before relying on the measurements. Original embedder training provenance remains unknown.

## Your generated template files

Each dataset now has an active example:

- `runs-tagged/FVC2004DB2A_embeddings/protected_template.json`
- `runs-tagged/FVC2004DB3A_EMBEDDING/protected_template.json`
- `runs-tagged/NIST_SD4_embeddings/protected_template.json`

The companion `protected_template_v<N>.json` files contain revoked predecessors from lifecycle runs. The active examples enroll inferred finger 8 using rows 64, 65, and 66; query row 67 is separate. `lifecycle.json` records actual outcomes, and `policy.json` records the selected configuration and threshold. The example vault retains an active enrollment, with its keys encrypted on this Windows user account.

Verify the existing DB2A example:

```powershell
python workflow.py verify --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-tagged/FVC2004DB2A_embeddings/policy.json --vault runs-tagged/FVC2004DB2A_embeddings/vault --subject finger-8 --embeddings data/FVC2004DB2A_embeddings.npy --row 67
```

Create your own enrollment in a separate vault:

```powershell
python workflow.py enroll --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-tagged/FVC2004DB2A_embeddings/policy.json --subject my-finger --embeddings data/FVC2004DB2A_embeddings.npy --rows 64,65,66
python workflow.py verify --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-tagged/FVC2004DB2A_embeddings/policy.json --subject my-finger --embeddings data/FVC2004DB2A_embeddings.npy --row 67
python workflow.py rotate --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-tagged/FVC2004DB2A_embeddings/policy.json --subject my-finger --embeddings data/FVC2004DB2A_embeddings.npy --rows 64,65,66
python workflow.py revoke --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-tagged/FVC2004DB2A_embeddings/policy.json --subject my-finger
```

The default vault is `vault-tagged/`. `enroll` and `rotate` export the generated template there; `--export` can choose another destination. Actual deployments should rotate using newly captured impressions. The examples reuse existing dataset rows because no sensor is connected.

## Revocation and query authentication

Renewal generates new transformation and tag keys, a fresh nonce, a fresh application-specific handle, and an incremented version. Revocation disables the old enrollment and removes both corresponding keys from the encrypted stores. Registry thresholds and templates are authenticated against modification.

A stored protected template is not accepted as a query by itself. The local protocol issues a random, expiring, single-use challenge. The trusted tagger creates a query and authenticates it to that challenge. The matcher checks the response proof, active version, enrollment context, and similarity threshold. Replaying a response, submitting a revoked version, changing a signed payload, or submitting the exported template directly is rejected. Operational responses disclose a decision without the matching score.

This is a local, single-writer demonstration. Challenge state is held in memory, and client/tagger/matcher roles share a Python process. A deployed service needs authenticated transport, separate trust domains, trusted capture, liveness checks, and durable/concurrent registry handling. The code does not establish those deployment properties.

## Security scope and remaining gap

Database theft reveals HMAC tags rather than floats or sketch values. With only the transformation key stolen, an attacker still lacks the independent tag key needed to evaluate guessed block tags. This privacy claim relies on keeping that tag key secret and on the security of HMAC; it is not a measured 0% attack-success claim.

The adaptive attack intentionally tests the harder case where **both keys are compromised**. It enumerates each 8-bit block under the stolen tag key, then optimizes a candidate embedding against the recovered bit inequalities. That attack succeeded on all five tested targets per dataset. The new mode therefore does not provide all-keys-compromised pre-image resistance, and must not be described as fully irreversible.

The two key stores use Windows DPAPI encryption under the current user account. They are separated logically, but reside on the same machine; a compromised user session or tagger process can access them. Outside Windows, supply an external Fernet key through `CANCELABLE_SECRET_STORE_KEY`; the implementation refuses unencrypted fallback storage.

Cross-version tags were disjoint in the renewal tests. Independent application-specific handles, keys, and nonces help prevent template-tag equality from linking enrollments across applications. This is a limited diagnostic, not a general unlinkability proof; shared public account identifiers can still identify the same person.

Tests and reports preserve the compromises and failures instead of treating successful matching as a security proof:

```powershell
python -m pytest -q
```
