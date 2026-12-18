# Manuscript security proof and verified evidence

See [VALIDATION.md](VALIDATION.md) for the exact checks performed on this package.

Use [formal_security.tex](formal_security.tex) as a standalone LaTeX draft, or
include [security_section.tex](security_section.tex) in your paper. The latter
needs `amsmath`, `amssymb`, `amsthm`, `hyperref` and the theorem environments from
the standalone preamble. The generated tables additionally need `booktabs`.
Adjust theorem numbering, bibliography and formatting to your paper's template.
The four citation entries are also provided in [references.bib](references.bib)
for papers that use BibTeX rather than the standalone draft's bibliography.

This is a **conditional mathematical proof draft**. It is not a machine-checked
cryptographic proof, independent peer review, ISO certification, or a proof that
all four requested properties hold. No local LaTeX compiler/proof assistant was
found, so the LaTeX source has not been compiled here. The mathematical reduction
must receive independent cryptographic review before publication.

## What the proof establishes

Let `r` be the number of distinct effective-key derivation inputs and
`lambda = 256`. Under the two explicitly stated assumptions, define

\[
\delta_r=\epsilon_{\mathrm{KDF}\mid I}
+\sum_{j=1}^{r}\epsilon_{\mathrm{PRF},j}
+\frac{r(r-1)}{2^{257}}.
\]

The assumptions are (1) KDF security **even given the published hash identifier
of the external secret**, and (2) HMAC tag pseudorandomness under uniform keys.
Ordinary HMAC PRF security alone does not establish assumption (1). The secret
must be random, protected and independent of the biometric source. These
assumptions are not measured or proved by this project's tests.

| Statement | Formal result | Boundary |
|---|---|---|
| Exported-payload privacy | Real payloads and leakage-only simulation have output-probability gap at most `delta_r` | No external secret exposure or tagger/matcher oracle; declared metadata and equality leakage |
| Reconstruction | Success is at most the best conditional prior-knowledge success plus `delta_r` | No entropy estimate establishes a small prior success probability |
| Cross-application unlinkability | Same/different-biometric worlds have output gap at most `2 delta_r`; balanced guessing excess at most `delta_r` | Both worlds must have identical public-leakage distributions |
| Matching correctness | On a fixed collection, unequal-code tag collisions occur with probability at most `M / 2^256 + delta_r` | Preserves the sketch matcher; does not prove original biometric accuracy |
| Accuracy geometry | Ideal independent Gaussian blocks have expected match fraction `(1 - theta/pi)^b` with a concentration bound | Iid/feature-independence idealization is not proved for the keyed diffusion implementation |
| Revocation/replay | Old versions and consumed challenges are rejected by guarded monotone transitions | Trusted, successful single-writer operations, no rollback, unique challenges; no MAC-forgery theorem |
| XOR algebra | A fixed XOR of `s` unconstrained `b`-bit blocks has `2^(b(s-1))` preimages | This counting fact is not a reconstruction-resistance theorem |

The claim concerns **nested protected-template payloads**. The enclosing export
from `TaggedVault.export` includes a subject identifier, which can itself link
records when reused. The public pepper identifier identifies reuse of a
deployment secret; a user-specific identifier reused across applications could
also defeat unlinkability. Registry MACs and authenticated query transcripts are
outside the exported-payload privacy theorem.

## Verify the saved evidence

From the project root:

```powershell
python tools/verify_paper_results.py
python tools/check_finite_model.py --output paper/finite_model_checks.json
python -m pytest -q
```

The first command regenerates:

- [verified_results.md](verified_results.md): readable paper tables.
- [verified_results.tex](verified_results.tex): LaTeX tables.
- [verification_manifest.json](verification_manifest.json): exact values, checked
  input hashes, source hashes and verification limits.

It recomputes recognition metrics, validation thresholds, all stored bootstrap
intervals and linkage metrics from saved scores. It checks attack decisions and
lifecycle summaries against their individual outcomes, as well as source,
model and dataset/label hashes. It refuses inconsistent or nonfinite evidence.
It does not authenticate the original captures, establish true identity labels,
replay the expensive biometric experiments, or verify cryptographic assumptions.
Only the five source modules recorded by the original run can be checked against
that historical record. Self-consistent fabricated inputs are not ruled out by
an unsigned manifest; scientific provenance remains an independent requirement.

The second command exhaustively checks small random-function cases and an
abstract finite lifecycle model. Its JSON records the tested bounds and exact
rational probabilities. This is a sanity check, not a machine-checked proof of
the HMAC construction or Python vault. The test suite separately covers actual
vault execution.

For a standalone PDF, use a local LaTeX installation from this directory:

```powershell
pdflatex formal_security.tex
pdflatex formal_security.tex
```

## Claims the results do not support

- Full-secret-compromise protection: accepted substitutes succeeded on **15/15
  targets per dataset**. Exact embedding/image reconstruction is a different
  event and was not evaluated as an experiment.
- Zero individual blocks recovered: the withheld-secret audit records only
  whether a **complete sketch** decoded; partial counts were not logged.
- Perfect unlinkability: near-chance selected-attacker AUC is finite evidence,
  and some zero histogram `D_sys` results arise from all scores falling in one bin.
- Maintained performance as an established population claim: DB3A exceeds the
  one-percentage-point EER degradation tolerance; none of the three conditional
  95% intervals establishes the EER non-inferiority margin.

The supplied identity labels remain inferred and unverified; original extractor
provenance is unknown. Those limits must accompany the empirical tables.

Suggested wording after independent review:

> Under explicit HMAC pseudorandomness and auxiliary-information KDF assumptions,
> we establish simulation-based privacy of exported template payloads up to
> declared metadata and equality leakage while an independent external secret
> remains protected. We derive metadata-matched cross-application unlinkability
> and sketch-matching correctness bounds, and separately evaluate revocation,
> linkage, recognition and full-secret accepted-substitute attacks. We make no
> unconditional biometric irreversibility or population accuracy guarantee.
