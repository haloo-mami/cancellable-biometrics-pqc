# Security validation, 2026-10-13

## Implementation tests

Command, from the repository root with its dependencies installed:

```powershell
New-Item -ItemType Directory -Path .pytest-work -Force | Out-Null
.venv/Scripts/python.exe -m pytest -q --basetemp=.pytest-work/security-20261013-b
```

Result: **44 passed in 18.14 seconds**. The workspace temporary directory avoids
an access-denied error from an existing system pytest directory. For reruns,
choose a fresh empty basename under `.pytest-work`; pytest may clear an existing
explicit base directory.

Checks include external-secret matching equivalence, withheld-secret enumeration
failure, effective-key recovery after compromise, persistence boundaries,
fail-closed secure enrollment, response replay, revocation, rotation, parity
objective correctness, and a controlled full-compromise accepted substitute.

Environment: Windows; Python 3.14.7; NumPy 2.5.4; PyTorch 2.14.1+cpu;
pytest 9.1.1. These are the versions used for this validation, not dependency pins.

## Audit of the existing FVC2004DB2A configuration

```powershell
.venv/Scripts/python.exe workflow.py attack --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --policy runs-tagged/FVC2004DB2A_embeddings/policy.json --iterations 100 --targets 5 --restarts 3 --output runs-security-audit/FVC2004DB2A-compromised.json
```

Threat: the transformation key and effective HMAC key are known to the attacker.
Configuration: diffusion features; 256 blocks; 8 bits per block; sector size 2;
three enrollment impressions; 128 stored tags; threshold 0.03125.
The attack recovers only sector codes and optimizes their parity constraints.
It uses 100 updates per initialization and three initializations per identity.
Enrollment data is used to simulate the target and measure cosine, not as an
optimization target; the objective uses the enumerated stolen template codes.

| Test finger label | Best matching tag fraction | Initial random fraction | Cosine to enrollment centroid | Accepted substitute |
|---|---:|---:|---:|---|
| 8 | 0.9296875 | 0 | 0.9768 | Yes |
| 12 | 0.921875 | 0.0078125 | 0.9791 | Yes |
| 13 | 0.9140625 | 0 | 0.9820 | Yes |
| 14 | 0.921875 | 0.0078125 | 0.9755 | Yes |
| 19 | 0.90625 | 0.0078125 | 0.9830 | Yes |

Observed success: **5/5 tested identities**. This is a finite counterexample to
the previous claim that XOR prevents adaptive attacks after full key compromise.
It is not an estimate for all fingerprints or proof of physical fingerprint
reconstruction. The input manifest's finger labels remain statistically inferred.

The [JSON artifact](../runs-security-audit/FVC2004DB2A-compromised.json) records
model, policy, input and source hashes, attack seeds/budgets, actual tag scores,
and explicit assurance limits. This audit simulates attacks with experiment keys;
it does not retrieve the original enrollment's secret-store credentials or mutate
the existing vault. Historical metrics and templates retain their earlier values.

## Supported protection and outstanding work

`secure-run` requires the external pepper for fresh enrollment. Unit and end-to-end
tests verify that a stolen local tag seed does not decode tags in this mode while
matching, persistence, and rotation still work. The [conditional security
argument](SECURITY_ARGUMENT.md) explains the assumptions and leakage; test results
are not substituted for that argument.

No existing vault has been migrated, no production secret has been generated, and
no fully irreversible configuration is certified. Fresh external-secret enrollment
and secure secret management are needed to use that protection boundary.

Publication still requires verified labels, extractor provenance, broader attack
families and budgets, larger target sets, uncertainty analysis, a statistical
linkability study, and independent review of the security assumptions. The source
now supports auditing all test identities and configurable restart budgets.
