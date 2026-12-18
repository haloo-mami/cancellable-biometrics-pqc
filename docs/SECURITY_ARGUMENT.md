# Conditional template privacy: argument and reproducible evidence

## Claim and status

This project does **not** prove unconditional biometric irreversibility, resistance
to every attack, or security after every secret is stolen. The research claim is:

> With a uniformly random, protected external secret and the assumptions below,
> exported tags do not computationally disclose sketch values beyond public
> metadata and equality patterns within an enrollment context. Compromise of the
> database and both local keys alone does not provide an offline tag evaluator.

This is a conditional argument about the tagging construction, not an independent
cryptographic audit, a machine-checked proof, or proof of the feature extractor's
security. Finite attack failures are supporting implementation evidence only.

The [manuscript proof draft](../paper/security_section.tex) gives explicit games,
advantage conventions, a joint simulation/reconstruction statement, effective-key
collision accounting and a metadata-matched linkage theorem. Use it with the
[verified evidence package](../paper/README.md). In that draft, real-to-simulation
output gap is bounded by delta; two real challenge worlds have gap at most
2 delta, or balanced guessing excess at most delta. The informal notation below
should not be read as changing those factors or extending scope to registry MACs
and authenticated query transcripts.

## Attacker and assumptions

The attacker receives templates, public configuration/context/nonces, the model,
the transformation key, and the local tag seed. The external pepper P is sampled
uniformly from 256 bits, independently of biometrics and other keys, and remains
outside the stolen data. No tagger, enrollment, or verification oracle is available;
process memory, side channels, capture compromise, and physical fingerprint
reconstruction are outside this argument.

Assume:

1. The effective keys derived with HMAC-SHA256 under P are computationally
   indistinguishable from independent random keys for distinct derivation inputs,
   **even given the public SHA256 pepper identifier**. Ordinary HMAC PRF security
   alone does not establish this auxiliary-information condition. The argument
   explicitly assumes it; the implementation's identifier is also an offline
   guess verifier, so human passwords are unacceptable peppers.
2. HMAC-SHA256 is a pseudorandom function under independent random keys, including
   its use on the separate tag, registry-authentication, and response-proof domains.
3. Public policy and application deployment preserve the intended threat boundary.
   The local Python process can access the pepper: it is not an HSM or a remotely
   isolated secret service. The code cannot verify random entropy from key bytes.

The [HMAC specification](https://www.rfc-editor.org/rfc/rfc2104.html#section-6)
describes conditional security and random key requirements. PRF analyses of HMAC
are discussed in [Bellare, *New Proofs for NMAC and HMAC*](https://eprint.iacr.org/2006/043).
Neither reference certifies this complete biometric system.

## Construction

For local seed S, public context C, nonce N, and configuration Q:

```
K = HMAC_P(derivation_domain || encode(C) || encode(Q) || N || S)
T_i = HMAC_K(tag_domain || encode(C) || encode(Q) || N || encode(i, value_i))
```

`value_i` is a block code, or an XOR-folded sector code. Encoding follows the
canonical JSON and fixed-width integer encodings in `tagged.py`; nonces and seeds
have fixed lengths. Index and context binding separate inputs. The template's
public fields, including configuration, are not hidden by this claim.

## Hybrid argument

Define a challenge between two enrollment inputs whose public metadata and
repeated-message/equality patterns agree. For one record, the different indices
make all tag inputs distinct even if their code values coincide. For multiple
records under the same context, matching positions deliberately reveal equality;
the challenge must preserve that leakage.

H0 is the actual external-secret construction.

H1 replaces the derived effective keys with independent uniform keys, consistently
reusing a key for repeated derivation inputs. By assumption 1, distinguishing H0
from H1 costs at most epsilon_KDF, including the public pepper identifier.

H2 replaces each effective-key HMAC function with a random function, consistently
reusing outputs for repeated inputs. By assumption 2 and a hybrid over effective
keys, distinguishing H1 from H2 costs at most epsilon_PRF_total.

In H2, every distinct secret-dependent message receives a random 256-bit tag.
A simulator can generate those outputs knowing only public metadata and equality
patterns. Its distribution is the same for either challenge enrollment. Therefore:

```
Adv_template_distinguishing <= epsilon_KDF + epsilon_PRF_total
```

This is a simulation/indistinguishability argument for the stated leakage and
assumptions. It is **not** a numerical SHA256 security bound and does not imply a
2^-256 biometric guessing probability. Prior knowledge, low biometric entropy,
public identity information, and allowed equality leakage remain relevant. A MAC
unforgeability theorem by itself is insufficient to establish tag privacy; the
PRF assumptions above are needed.

## Matching correctness

Under the same active keys/context/nonce, equal values produce equal tags. In the
ideal random-function hybrid, unequal values collide with probability 2^-256 per
comparison. A union bound over m unequal comparisons gives at most m/2^256,
plus the PRF distinguishing terms for the real construction. Thus replacing
sketch comparisons by tag equality preserves the matching rule except for that
conditional collision event. It does not make false biometric matches negligible:
different fingers can share sketch values, and the policy accepts partial matches.

## Why XOR is not the proof

For s blocks of b bits, fixing their XOR leaves exactly 2^(b*(s-1)) unconstrained
block tuples: choose s-1 blocks freely and the last is determined. For two 8-bit
blocks this is **256 tuples per fixed XOR**, not 65,536. The latter counts every
pair across all XOR outputs. Real embeddings also constrain which tuples are
possible, so this counting argument does not establish reconstruction resistance.

An attacker who knows the effective tag key can enumerate each value in at most
2^b HMAC trials per tag. For sectors, recovered XOR bits impose parity constraints
on the projected embedding. `sector_parity_loss` attacks these directly using
products of smooth bit signs, without assuming the original blocks are recovered.
The full-compromise audit optimizes candidate embeddings across independent
initializations and checks real tags after every update. A successful accepted
substitute is a break of matching resistance even if it is not the original input.

There is also a basic limit on universal accepted-substitute claims. If an
attacker's independent candidate distribution has actual acceptance probability
p > 0 and the attacker can evaluate verification after full-secret compromise,
q independent attempts succeed with probability 1-(1-p)^q. This follows by
computing the probability that every attempt fails. Neither an empirical FAR
estimate nor a zero count on a finite sample proves p=0. Approximate matching
and key secrecy must therefore be analyzed separately from exact reconstruction.

## Reproduction and reporting

Install dependencies and run:

```powershell
python -m pytest -q
```

The regression suite checks parity-objective correctness and that an accepted
substitute can be found in a controlled full-compromise projection example.
It also checks external-secret enumeration failure, full-effective-key recovery,
secret persistence boundaries, rotation, replay, and fail-closed policy loading.

With a random externally managed `CANCELABLE_TEMPLATE_PEPPER` already supplied:

```powershell
python workflow.py secure-run --dataset FVC2004DB2A_embeddings --output runs-secure
```

`secure-run` forces external-secret mode, including when XOR folding is requested.
It fails before training or artifact creation if the secret is absent or invalid.
Supply the same external secret when loading its policy/vault. Do not put it in
the template output directory. Existing local templates require fresh enrollment;
this command does not retrofit protection onto exported tags.

The Python audit API exposes `iterations`, `restarts`, and `attack_seed` on
`attack_both_keys`; reports record those settings and the random baseline. Use
`secure-run --attack-targets 0 --attack-restarts 10` to audit all test identities
with ten initializations; the standalone `attack` command accepts `--targets 0`
and `--restarts 10`. The
default dataset audit tests only five test identities, three restarts each: that
sample is a demonstration, not a complete research evaluation. Publication needs
verified finger labels, documented extractor training provenance, larger target
sets, varied seeds/budgets and attack families, uncertainty intervals, and a
separate evaluation of reconstruction, accepted substitutes, and statistical
linkability. Those broader experiments and peer review remain outstanding.

Historical `runs-*` reports were produced by earlier code. Their irreversibility
flags and XOR attack success rates are not updated or certified by this change.
The static presentation files may also contain historical claims.

## Suggested paper wording

"We implement cancelable keyed biometric sketches with conditional template
privacy under a protected external secret and explicit PRF/key-derivation
assumptions. A hybrid argument establishes indistinguishability up to public
metadata and within-context equality leakage. We separately evaluate adaptive
accepted-substitute attacks under full-secret compromise; no unconditional or
full-compromise irreversibility claim is made."
