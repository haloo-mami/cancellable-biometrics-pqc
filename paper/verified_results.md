# Recomputed paper results

Generated from saved score arrays and checked against the experiment reports; not a cryptographic proof.

| Dataset | Original EER | Protected EER | Protected FAR | Protected TAR | EER change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---|
| FVC2004 DB2A | 3.99% | 3.48% | 1.83% | 92.44% | -0.510 | [-2.028, 1.923] |
| FVC2004 DB3A | 2.94% | 4.35% | 2.56% | 92.89% | +1.405 | [-0.896, 4.242] |
| NIST SD4 subset | 5.35% | 4.44% | 3.85% | 95.56% | -0.901 | [-2.866, 1.689] |

| Dataset | Complete decode / targets | Full-secret substitute / targets | App AUC | Renewal AUC | Lifecycle operational pass |
|---|---:|---:|---:|---:|---|
| FVC2004 DB2A | 0/15 | 15/15 | 0.543 | 0.503 | True |
| FVC2004 DB3A | 0/15 | 15/15 | 0.503 | 0.488 | True |
| NIST SD4 subset | 0/15 | 15/15 | 0.477 | 0.522 | True |

| Dataset | TAR loss (pp) | 95% interval (pp) |
|---|---:|---|
| FVC2004 DB2A | 0.889 | [-3.111, 4.444] |
| FVC2004 DB3A | 1.778 | [-0.889, 5.333] |
| NIST SD4 subset | 0.444 | [0.000, 1.344] |

Zero complete decodes does not imply zero individual blocks recovered; partial counts were not logged.
Compare interval upper bounds with predeclared margins; see the manifest for label-verification status.
Coarse histogram D_sys=0 can result from all scores occupying one bin; it does not establish perfect unlinkability.
This verifier checks the saved evidence. It does not regenerate biometric experiments or validate the PRF/KDF assumptions.
