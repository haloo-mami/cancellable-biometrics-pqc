# Four-property cancelable fingerprint research

The pipeline evaluates non-invertibility, revocability, unlinkability and
recognition performance separately. It does not assume that a successful matcher
establishes biometric privacy, and it does not certify ISO conformance.

## Design and threat model

The protected record contains HMAC-SHA256 tags of keyed random-hyperplane sketch
blocks, with a random handle, nonce, application, model hash and version. It stores
neither the original embedding nor an encrypted copy of it. A fresh query uses
the claimed enrollment's transformation key and independent tag seed; the
matcher counts equal tags. Similar fingerprints can change some blocks without
requiring exact equality of the complete template.

The effective HMAC key depends on an independently managed 256-bit external
secret (`CANCELABLE_TEMPLATE_PEPPER`). Keep this secret separate from the template
database and local key stores. Independent per-enrollment keys and context bind
every record to its application and version. Local keys use DPAPI on Windows or
externally keyed Fernet elsewhere. The current integration supplies secrets to a
local Python process; it is not an HSM or an isolated key service.

```mermaid
flowchart TD
    E[Supplied fingerprint embeddings] --> S[Identity-disjoint train / validation / test splits]
    S --> F[Validation-selected embedding / PCA / diffusion features]
    F --> B[Keyed binary sketch blocks]
    K[Fresh enrollment transformation key] --> B
    B --> H[HMAC tags in protected runtime]
    P[External secret + independent local tag seed] --> H
    H --> V[Public template: tags + random context]
    Q[Independent query impression] --> F
    V --> M[Challenge-authenticated approximate matching]
    H --> M
    C[Validation-calibrated threshold] --> M
    M --> R[Recognition and paired baseline report]
    V --> U[Cross-application / renewal linkage tests]
    V --> A[Withheld-secret / full-secret inversion audits]
    V --> L[Revocation, fresh keys and fresh-impression renewal]
```

| Property | Design | Evidence and limits |
|---|---|---|
| Non-invertibility | Lossy sketches wrapped in independent HMAC tags; external-secret key derivation | Conditional template privacy under the documented cryptographic assumptions. Withheld-secret enumeration and full-secret adaptive inversion are measured separately. No unconditional guarantee. |
| Revocability | New transformation/tagging keys, handle, nonce and version; old keys removed | Real vaults exercise renewal, revocation, stale versions, replay and application isolation for every test finger. |
| Unlinkability | Independent enrollment secrets and random handles; application/version context binding | Cross-application and cross-renewal mated/nonmated experiments, several linkage functions and a learned attacker on disjoint fingers. Results are attack-specific estimates. |
| Performance | Select among embedding, PCA and diffusion sketches using validation fingers | Paired original/protected comparisons, EER, FAR, TAR, stricter operating points and identity-bootstrap intervals. Tolerance failures remain visible. |

Public template records have no shared subject identifier, source row, enrollment
embedding, key or creation timestamp. Private vault registries necessarily bind
an enrollment to an application-local account; sharing those account mappings,
capture timing, source filenames or external PII can defeat unlinkability.
Research score archives and lifecycle diagnostics contain experimental ground
truth and must not be confused with template-only public exports.

The explicit privacy boundary is theft of templates and local keys while the
external pepper remains secret, under the HMAC/KDF and auxiliary-information
assumptions in [SECURITY_ARGUMENT.md](SECURITY_ARGUMENT.md). Compromising the
running process, every secret or a tagging oracle is outside this boundary.
Biometrics with low intrinsic entropy and external auxiliary information require
additional analysis; a failed enumeration experiment is not a cryptographic proof.

## Run a complete disposable experiment

From the project root, with dependencies installed:

```powershell
python workflow.py research-run --ephemeral-secret --output runs-research
```

This runs all three manifest datasets. It validates and reuses compatible trained
checkpoints, trains missing ones, and creates a new experiment directory. An
existing nonempty output directory is refused. To evaluate one dataset:

```powershell
python workflow.py research-run --ephemeral-secret --dataset FVC2004DB2A_embeddings --output runs-research-db2a
```

The disposable secret exists only in process memory and is removed from the
environment on completion or failure. No secret value is printed or persisted.
All lifecycle enrollments are revoked, including when a lifecycle check fails.
The exported template examples are research artifacts, not active credentials.
Disposable-mode policies cannot be used for subsequent enrollments after the
secret is lost. Python/NumPy memory is not guaranteed to be securely erased.

## Retain a policy for fresh enrollments

Provide a random 256-bit secret through your external secret manager as 64 hex
characters in `CANCELABLE_TEMPLATE_PEPPER`, then omit `--ephemeral-secret`:

```powershell
python workflow.py research-run --dataset FVC2004DB2A_embeddings --output runs-research-retained
```

Use the resulting policy and the same external secret with a new vault:

```powershell
python workflow.py enroll --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-research-retained/FVC2004DB2A_embeddings/policy.json --vault vault-my-app --application my-app --subject local-account-1 --embeddings data/FVC2004DB2A_embeddings.npy --rows 64,65,66
python workflow.py verify --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-research-retained/FVC2004DB2A_embeddings/policy.json --vault vault-my-app --application my-app --subject local-account-1 --embeddings data/FVC2004DB2A_embeddings.npy --row 67
python workflow.py rotate --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-research-retained/FVC2004DB2A_embeddings/policy.json --vault vault-my-app --application my-app --subject local-account-1 --embeddings data/FVC2004DB2A_embeddings.npy --rows 68,69,70
python workflow.py revoke --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-research-retained/FVC2004DB2A_embeddings/policy.json --vault vault-my-app --application my-app --subject local-account-1
```

Rows above are only a reproducible example from the inferred labels. Actual
renewal should use freshly captured impressions. Use a separate vault and
application-local account identifier for each application. Bare exported templates
are rejected as authentication queries; the local protocol requires an
authenticated, expiring, single-use challenge response.

## Experimental protocol

1. Check input/label hashes against model provenance and validate row coverage and
   identity-disjoint training, validation and test partitions. Each finger needs
   at least `2 * enrollment_impressions + 1` samples (seven with the default),
   allowing disjoint original/renewed enrollments and an independent query.
2. Train missing diffusion checkpoints with PCA fitted only on training fingers.
3. On validation fingers only, compare twelve configurations: direct normalized
   embeddings, PCA and diffusion features, each using `(blocks, bits_per_block)`
   in `(256,4)`, `(256,8)`, `(512,2)`, `(1024,1)`. Enrollment uses three distinct
   impressions by default. This evaluates whether diffusion adds value rather
   than assuming it does.
4. Select the smallest validation rejection rate at the requested validation FAR
   (default 1%); use validation EER and storage as tie breakers. Calibrate the
   final policy using validation identities and separate key trials. Never use
   test fingers to select settings or thresholds.
5. Evaluate test probes with the claimed enrollment's keys for both genuine and
   impostor comparisons. Genuine probes differ from enrollment impressions.
   Compute the original-embedding cosine baseline using exactly the same
   enrollment/probe comparisons, with its own validation-calibrated threshold.
6. Check actual HMAC equality for every genuine probe and five impostor probes
   per claim/trial. The remaining recognition scores use equivalent block-code
   equality; those checks and their counts are reported explicitly.
7. Fit a class-balanced logistic linkage attacker on training fingers. Its inputs
   include aligned tag equality, tag-set overlap, bit agreement, byte-histogram
   similarity, bit-bias similarity, handle equality and nonce equality. Select
   attack family and orientation using validation fingers, then measure on test
   fingers. Also report every individual linkage function and an unprotected
   biometric cosine positive control.
8. Compare app A with app B and app A with a renewed app A enrollment. Use random
   independent real enrollment keys, nonces and handles. Measure mated/nonmated
   ROC AUC, EER and a fixed-bin estimate of the published `D_sys` linkability
   measure, with `omega=1`. Fixed 32-bin histograms have finite-sample bias; a
   result near zero is specific to that linkage function and binning. Coarse
   global bins can hide structure in narrowly concentrated scores; inspect the
   full-resolution AUC and score archives as well as the histogram estimate.
9. Exercise actual encrypted vaults in two applications for every test finger.
   Renew using different impressions and check old-key removal, stale versions,
   replay, cross-application responses, bare-template submission and revocation.
   Genuine rejection before or after rotation is reported separately from these
   operational checks. Revoke all examples on completion.
10. Audit enumeration with local tag seeds while withholding the pepper. Then
    expose all effective secrets and run adaptive embedding attacks with three
    initializations, 150 updates each, for every test identity by default. Report
    actual matching scores, cosine to the original centroid, attack success and
    a finite-sample Wilson interval. Successful substitutes are not described as
    exact original reconstruction or physical fingerprint images.

Recognition simulations use public seed-derived experiment keys for reproducible
scores; these are intentionally compromised local keys in the stated threat
model. Public template exports and vault issuance always use CSPRNG-generated
keys. Unlinkability results vary across runs because real enrollments are freshly
randomized. No production secret should be published to obtain exact reruns.

## Reports and interpretation

Each dataset directory contains:

- `report.md`, `research.json`: four-property findings, provenance and limitations.
- `performance.json`: paired baselines, EER/FAR/TAR, operating points and intervals.
- `unlinkability.json`: linkage attacks, positive controls and selected attacker.
- `revocability.json`: every test identity's actual lifecycle outcomes.
- `non-invertibility.json`: withheld-secret and full-compromise attacks.
- `policy.json`: compatible with existing enroll/verify/rotate/revoke commands.
- `recognition-scores.npz`, `linkage-scores.npz`: research comparison scores.
- `research.png`: recognition and linkage-distribution plots.
- `public-templates/`: anonymous tagged template examples, without enrollment keys.
- `private-lifecycle/`: revoked demonstration vaults, kept separate from exports.

The defaults allow at most one absolute percentage point of EER increase and
five absolute percentage points of TAR loss against the original baseline.
`--max-eer-increase` and `--max-tar-drop` change those research tolerances.
The report distinguishes a point estimate inside tolerance from a 95% interval
inside tolerance. Test FAR can exceed the requested validation FAR; this is
visible, and the request is never reported as a population guarantee.

Intervals use a paired identity-weighted bootstrap: a genuine comparison gets
its finger's resampling multiplicity; an impostor comparison gets the product
of claim/probe multiplicities. Impressions and key trials travel with their
identity. These conditional intervals do not account for model retraining,
selection uncertainty, label errors or unknown extractor provenance. They are
not independent-pair binomial intervals.

`--max-linkage-auc` defaults to 0.6 as a diagnostic cutoff for the validation-
selected attacker. This cutoff is a research setting, not a standard, a formal
indistinguishability test, or proof that untested attacks fail. A small study has
limited power to detect linkage. `all_four_unconditionally_established` always
remains false, and `publication_ready` remains false pending data validation and
independent research review.

## Standards and primary references

- [ISO/IEC 24745:2022](https://committee.iso.org/standard/75302.html?browse=tc)
  describes biometric information protection requirements. The public overview
  does not certify this construction or resolve every secret-compromise model.
- [ISO/IEC 30136:2018](https://committee.iso.org/standard/53256.html?browse=tc)
  concerns performance testing of template-protection schemes, including
  accuracy, secrecy and privacy. This implementation is informed by that scope;
  no clause-by-clause conformance assessment was performed.
- [Gomez-Barrero et al., General Framework to Evaluate Unlinkability in Biometric
  Template Protection Systems](https://arxiv.org/abs/2311.04633), published in
  IEEE TIFS (2018), defines local and system-level linkability. This code
  independently implements its discrete histogram estimator; it does not copy
  the authors' separately licensed implementation.

The supplied labels are currently inferred and unverified, and original extractor
provenance is unknown. Verify those, add more datasets and random seeds, vary
attack budgets and families, measure reconstruction with a suitable decoder/raw
images, and seek independent security analysis before stronger publication claims.
