# Proof-package validation: 17 October 2026

The mathematical statements are conditional human-readable reductions. No proof
assistant or LaTeX compiler was available locally. The checks below verify
implementation behavior, saved evidence consistency and tiny abstract models;
they do not establish the HMAC/KDF assumptions or certify the manuscript.

| Check | Command from project root | Observed result |
|---|---|---|
| Full implementation and support suite | `.venv/Scripts/python.exe -m pytest -q --basetemp=.pytest-work/paper-all-20261017` | 91 passed in 20.09 seconds |
| Paper support after final table formatting | `.venv/Scripts/python.exe -m pytest -q tests/test_paper_results.py --basetemp=.pytest-work/paper-table-final-20261017` | 24 passed in 0.42 seconds |
| Recompute saved evidence and paper tables | `.venv/Scripts/python.exe tools/verify_paper_results.py` | All three datasets verified |
| Exhaustive finite sanity checks | `.venv/Scripts/python.exe tools/check_finite_model.py --output paper/finite_model_checks.json` | All bounded checks passed |
| Static LaTeX inspection | Check cross-references, citation keys and environment counts | Six unique cross-reference targets and four bibliography keys resolve; environment counts balance; compilation not checked |

The evidence verifier recalculates recognition metrics, calibration thresholds,
200-replicate bootstrap intervals and saved linkage metrics. It checks individual
attack outcomes, lifecycle flags, source hashes, model hashes, input hashes and
label hashes. It validates array alignment, finiteness and binary target labels,
and requires all five originally recorded source modules and all eleven
lifecycle check names. The manifest is unsigned and checks consistency, not
scientific authenticity or a chain of custody.

The finite checker enumerates 64 binary code matrices and 256 ideal random
function tables per matrix, for 16,384 matrix/table evaluations. Same declared
equality patterns have identical ideal output distributions. A repeated versus
changed message exposes the expected equality leakage. With 2-bit ideal tags,
a single unequal-message collision has probability 1/4 and either of two
independent block collisions has probability 7/16, below the union bound 1/2.
It enumerates 682 XOR inputs across nine tiny parameter cases, and 100 abstract
lifecycle states with 2,900 transitions. This finite model does not execute
`TaggedVault`, represent HMAC-SHA256, or establish the unbounded cryptographic
reductions.

The actual experiments remain unchanged: complete wrong-key sketch decoding
succeeded on 0/15 targets per dataset; full-effective-secret accepted substitutes
succeeded on 15/15. Partial block recovery was not logged. Near-chance selected
linkage AUC and the conditional EER intervals do not establish general
unlinkability or population accuracy non-inferiority.

See [verification_manifest.json](verification_manifest.json),
[finite_model_checks.json](finite_model_checks.json), and
[verified_results.md](verified_results.md). These artifacts may be regenerated
with the commands above. The original expensive biometric experiments were not
rerun for this proof package; their disposable secrets were deliberately not
retained.
