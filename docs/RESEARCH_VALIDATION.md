# Four-property validation: 17 October 2026

The new embedding-based research pipeline was run on all three supplied datasets.
This record reports measured successes and failures. It does not establish all
four properties unconditionally or certify compliance with an ISO standard.

## Implementation validation

```powershell
.venv/Scripts/python.exe -m pytest -q --basetemp=.pytest-work/research-verified-20261017
```

Result: **53 passed in 16.89 seconds**.

The nine new cases include positive/negative linkability controls, a learned
attacker that detects identifier leakage, paired bootstrap consistency, split
leakage rejection, direct-embedding sketch dimensions and full-key attacks,
honest failing-requirement reports, missing-secret failure, and complete CLI
experiments with disposable and retained external secrets. End-to-end tests
observe actual vault inputs to check that renewed enrollment impressions are
disjoint from the originals and that the verification probe was never enrolled.
Existing 44 cases continue to pass.

Environment: Windows; Python 3.14.7; NumPy 2.5.4; PyTorch 2.14.1;
cryptography 50.0.2; pytest 9.1.1; Matplotlib 3.11.2. These are observed versions,
not dependency pins.

## Three-dataset experiment

```powershell
.venv/Scripts/python.exe workflow.py research-run --ephemeral-secret --output runs-research-20261017
```

Compatible trained models were reused after provenance checks. Each dataset has
70 training, 15 validation and 15 test finger labels, with eight impressions per
label. Labels remain inferred and unverified. Model/extractor provenance limits
remain in force. Twelve protection configurations were selected using validation
fingers only, at a target empirical validation FAR of 1%. Test comparisons use
three key trials, three enrollment impressions and independent genuine probes.

| Dataset | Selected source | Blocks x bits | Original EER | Protected EER | Protected test FAR | Protected test TAR |
|---|---|---|---:|---:|---:|---:|
| FVC2004 DB2A | Diffusion | 256 x 8 | 3.99% | 3.48% | 1.83% | 92.44% |
| FVC2004 DB3A | PCA | 256 x 4 | 2.94% | 4.35% | 2.56% | 92.89% |
| NIST SD4 subset | Diffusion | 1024 x 1 | 5.35% | 4.44% | 3.85% | 95.56% |

The original baseline uses exactly the same enrollment/probe comparisons, with
its own validation-calibrated threshold. EER is not overall accuracy. Observed
test FAR exceeds the requested validation FAR in these runs; calibration is not
a population guarantee.

DB2A and NIST meet the point-estimate performance tolerances (one absolute
percentage point of EER increase and five percentage points of TAR loss).
Their 95% conditional bootstrap intervals do not establish those tolerances.
DB3A fails the EER tolerance: degradation is 1.40 percentage points. Test data
were not used to revise the selection rule or relax these criteria.

## Non-invertibility

With the external pepper withheld, the tested enumeration using local tag seeds
had zero complete-sketch decoding successes on 15 targets per dataset. The audit
records success only when every tag decodes; it does not retain partial block
recovery counts. These results do not establish zero individual blocks recovered
or a general zero reconstruction probability.

After exposing the effective secrets, adaptive embedding attacks produced
accepted substitutes on **15/15 targets in each dataset**, with three
initializations and 150 gradient updates per initialization. Full-secret
non-invertibility is therefore not established. An accepted substitute is not
necessarily the exact original embedding, and physical fingerprint reconstruction
was not evaluated because raw images and the original extractor are unavailable.

The supported claim is conditional template privacy while the external secret
remains protected, under the documented HMAC/KDF assumptions and threat model.

## Revocability and unlinkability

Real encrypted-vault lifecycle checks passed for all 15 test fingers in each
dataset, in two applications. Original and renewed enrollments use disjoint
impressions and an independent probe. Old keys were removed; revoked versions,
stale responses, replays, bare templates and cross-application responses were
rejected. Genuine acceptance is reported separately as a statistical outcome.

Linkage attackers were fitted on training fingers; family and orientation were
selected on validation fingers. The following are held-out test AUCs:

| Dataset | Cross-application AUC | Cross-renewal AUC |
|---|---:|---:|
| FVC2004 DB2A | 0.543 | 0.503 |
| FVC2004 DB3A | 0.503 | 0.488 |
| NIST SD4 subset | 0.477 | 0.522 |

These results are near chance for the selected template-only attacks; they are
not proofs of general unlinkability. Reports retain all individual linkage
functions, the learned attacker, unprotected positive controls, full score
archives and the fixed-bin `D_sys` estimator. The estimator's resolution and
finite-sample limitations apply. Timing, external PII, account mappings and
tagger/matcher oracles were outside the template-only threat model.

## Artifacts and remaining research work

See [the aggregate report](../runs-research-20261017/report.md), each dataset's
`research.json` and property reports, and `artifact-audit.json`. The artifact
audit checks source hashes, required reports/plots, public export structure,
revoked demonstration records and empty local key stores.

Each dataset has 135 anonymous public template examples. All demonstration
enrollments were revoked and their local keys removed. The disposable external
secret was not persisted; these policies and exports are not active credentials.
For reusable policies and fresh live enrollments, use the retained-secret
instructions in [FOUR_PROPERTY_RESEARCH.md](FOUR_PROPERTY_RESEARCH.md).

Before stronger publication claims: verify identity labels and extractor
provenance, add independent datasets/seeds, improve DB3A performance using
validation data, enlarge statistical studies, broaden linkage/inversion attacks,
evaluate image reconstruction where possible, and seek independent analysis of
the cryptographic assumptions. No unconditional four-property claim is made.
