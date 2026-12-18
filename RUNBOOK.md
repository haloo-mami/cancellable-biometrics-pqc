# Runbook: sketch-aware transform experiments

Everything here runs from the project root with the project's own virtual
environment. Phase 0 has already been executed and its results are committed
under `runs-exp-phase0/`; the remaining phases need torch and are the ones to
run on your machine.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Hard rules for every command below

These exist because the credibility of this project rests on its measurement
discipline, not on its numbers.

1. **Never pass `--retrain`.** The checkpoints in `runs/` are the validated ones
   referenced by saved evidence. New objectives go to a new `--models-root`.
2. **Never write into an existing `runs-*` directory.** Every command below uses
   a fresh output directory.
3. **Never edit** `tools/verify_paper_results.py`, `tools/check_finite_model.py`,
   `paper/verification_manifest.json`, or `paper/finite_model_checks.json`.
   The five modules pinned by that manifest (`research.py`,
   `research_metrics.py`, `tagged.py`, `tagged_pipeline.py`, `tagged_vault.py`)
   are also untouched by this work and should stay that way.
4. **Report every run, not the best one.** If a sweep has six settings, all six
   go in the results table.
5. **If a number is worse, record it as worse.** A negative result here is a
   publishable finding; a tuned-until-pretty number is not.

---

## What was added

| File | Purpose |
|---|---|
| `cancelable/sketch.py` | Torch-free mirror of the sketch maths, plus `bit_error_stats` for per-bit intra-class error rate (BER) and the bit-independence check |
| `cancelable/sketch_loss.py` | The sketch-aware training objective `(1 - theta/pi)**w`, and `losses_for_mode` dispatch |
| `tools/repeated_eval.py` | Repeated-split evaluation harness with t-based 95% intervals |
| `tests/test_sketch_mirror.py` | Asserts the mirror cannot drift from `tagged.py`; checks the objective's closed form, gradients, and that `loss_mode="cosine"` reproduces `four_losses` exactly |

Changed, additively and with behaviour-preserving defaults (none of these are
manifest-pinned): `pipeline.train` gained `loss_mode` / `bits_per_block`,
`workflow.ensure_model` and `run_workflow` forward them, and the CLI gained
`--loss-mode` / `--loss-bits-per-block`. The default is `cosine`, so every
existing command behaves exactly as before.

---

## Step 1 — confirm the tests pass with torch available

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp=.pytest-work/sketch
```

Expect the existing suite plus 24 new tests. Without torch, 8 of the new tests
pass and 16 skip; with torch all 24 must pass. **If
`test_hyperplanes_match_tagged_bytewise` or `test_pack_blocks_matches_codes_from_features`
fails, stop** — the torch-free mirror has drifted from `tagged.py` and every
number from the harness is suspect.

---

## Step 2 — add the diffusion source to the Phase 0 comparison

Phase 0 already covers `embedding` and `projection` (no torch needed). This adds
the existing cosine-trained checkpoint as a third arm, so all three are measured
under the *same* repeated-split protocol.

```powershell
# one dataset at a time, because each needs its own checkpoint
.venv\Scripts\python.exe tools\repeated_eval.py --dataset FVC2004DB2A_embeddings `
    --splits 20 --sources embedding,projection,diffusion `
    --model runs\FVC2004DB2A_embeddings\T25_D128\model.pt `
    --output runs-exp-phase1-db2a

.venv\Scripts\python.exe tools\repeated_eval.py --dataset FVC2004DB3A_EMBEDDING `
    --splits 20 --sources embedding,projection,diffusion `
    --model runs\FVC2004DB3A_EMBEDDING\T25_D128\model.pt `
    --output runs-exp-phase1-db3a

.venv\Scripts\python.exe tools\repeated_eval.py --dataset NIST_SD4_embeddings `
    --splits 20 --sources embedding,projection,diffusion `
    --model runs\NIST_SD4_embeddings\T25_D128\model.pt `
    --output runs-exp-phase1-nist
```

Roughly 4-6 seconds per split per source on CPU, so about 5-8 minutes per
dataset. Read `repeated_eval.md` in each output directory.

> **Note on a caveat worth stating in the paper.** The checkpoint was trained on
> one specific split (seed 42) whose training identities are *not* disjoint from
> the test identities of the other 20 splits. The `embedding` and `projection`
> arms have no such leakage. This biases the comparison **in favour of
> diffusion**, so if diffusion still fails to win, that conclusion is safe; if it
> wins narrowly, the win is not yet established. Step 5 removes the leakage.

### Gate 1

Compare the three arms' `bit_error_rate` and `test_frr` intervals.

Phase 0 is complete for all three datasets, 20 splits each:

| Dataset | Source | Test EER | Test FRR | Bit error rate |
|---|---|---|---|---|
| DB2A | embedding | 0.0361 [0.0307, 0.0415] | 0.0824 [0.0626, 0.1023] | 0.1260 [0.1230, 0.1289] |
| DB2A | projection | 0.0376 [0.0312, 0.0441] | 0.0831 [0.0632, 0.1031] | 0.1546 [0.1508, 0.1583] |
| DB3A | embedding | 0.0384 [0.0316, 0.0452] | 0.1293 [0.0900, 0.1687] | 0.1049 [0.1015, 0.1083] |
| DB3A | projection | 0.0469 [0.0392, 0.0546] | 0.1420 [0.0973, 0.1867] | 0.1555 [0.1488, 0.1622] |
| NIST | embedding | 0.0409 [0.0346, 0.0472] | 0.0818 [0.0654, 0.0981] | 0.1151 [0.1116, 0.1185] |
| NIST | projection | 0.0400 [0.0341, 0.0459] | 0.0842 [0.0682, 0.1002] | 0.1429 [0.1385, 0.1474] |

Two things follow, and both hold on all three datasets:

* **EER and FRR are statistically indistinguishable** between the two sources.
  Every pair of EER intervals overlaps, and the sign of the difference is not
  even consistent (projection is nominally worse on DB2A and DB3A, nominally
  better on NIST). The original single-split selection between feature sources
  was indeed noise.
* **BER is significantly worse under PCA projection**, and this one is not
  noise: the intervals do not overlap on any dataset. Reducing 512 dimensions to
  128 costs about 2.9 (DB2A), 5.1 (DB3A) and 2.8 (NIST) percentage points of bit
  stability. Note that this costs bit stability while buying no measurable EER —
  so PCA is justified on compute and interpretability grounds, not accuracy.

The measured `iid_gap` is small and consistently positive across all three
datasets and both sources (+0.008 to +0.028), so the independent-bit
idealisation behind `(1 - theta/pi)**w` is slightly conservative rather than
wrong. That is a measurement of an assumption `paper/README.md` explicitly flags
as unproved, and it supports using the identity as a training objective.

The saved BCH run reports mean genuine bit errors of about 115 of 509 bits,
i.e. **22.6%**, on 128-dimensional model features. If Step 2 confirms a
diffusion BER near that figure, then the current cosine-trained transform is
making bit stability substantially *worse* than doing nothing at all. That is
the hypothesis Step 3 is designed to overturn.

---

## Step 3 — train with the sketch-aware objective

New models root, so the validated checkpoints are untouched.

```powershell
foreach ($d in 'FVC2004DB2A_embeddings','FVC2004DB3A_EMBEDDING','NIST_SD4_embeddings') {
  .venv\Scripts\python.exe workflow.py train --dataset $d `
      --output runs-sketch --loss-mode sketch --loss-bits-per-block 8
  .venv\Scripts\python.exe workflow.py train --dataset $d `
      --output runs-combined --loss-mode combined --loss-bits-per-block 8
}
```

About 5-10 seconds per model. `--loss-bits-per-block` must match the block width
you will evaluate with (8 below), because the objective is the block-width power
of the bit agreement probability.

Then evaluate each new checkpoint under the same harness:

```powershell
.venv\Scripts\python.exe tools\repeated_eval.py --dataset FVC2004DB2A_embeddings `
    --splits 20 --sources diffusion `
    --model runs-sketch\FVC2004DB2A_embeddings\T25_D128\model.pt `
    --output runs-exp-phase3-sketch-db2a

.venv\Scripts\python.exe tools\repeated_eval.py --dataset FVC2004DB2A_embeddings `
    --splits 20 --sources diffusion `
    --model runs-combined\FVC2004DB2A_embeddings\T25_D128\model.pt `
    --output runs-exp-phase3-combined-db2a
```

Repeat for the other two datasets.

### Gate 3 — the decision that settles the architecture

Compare the sketch-trained diffusion arm against the **projection** arm from
Step 2, on the same datasets and splits.

| Outcome | Reading | Action |
|---|---|---|
| Sketch-trained BER and FRR intervals both clearly below projection's | The transform earns its place once trained for the right metric | Keep diffusion; this is the paper's main result |
| Intervals overlap | The transform still adds nothing measurable | Report the ablation honestly; move novelty to Steps 4-5 |
| Sketch-trained worse than cosine-trained | The objective is misconfigured, not refuted | Check `--loss-bits-per-block` matches the evaluated block width, then try `combined` before concluding |

"Clearly below" means non-overlapping 95% intervals, not a better mean.

### Gate 3 verdict as measured

Run with `tools/ablate_loss.py --seeds 10`, one transform trained per split seed
so no test identity is ever seen in training. Results in `runs-exp-gate3/`.
Bit error rate, mean with 95% interval over 10 seeds:

| Arm | DB2A | DB3A | NIST |
|---|---|---|---|
| embedding (no transform) | 0.1240 [0.1201, 0.1278] | 0.1030 [0.0982, 0.1079] | 0.1153 [0.1092, 0.1213] |
| projection (PCA only) | 0.1532 [0.1476, 0.1589] | 0.1535 [0.1446, 0.1623] | 0.1429 [0.1348, 0.1509] |
| diffusion, cosine loss | 0.1322 [0.1269, 0.1374] | 0.1323 [0.1246, 0.1400] | 0.1241 [0.1168, 0.1314] |
| diffusion, sketch loss | 0.1318 [0.1266, 0.1370] | 0.1322 [0.1247, 0.1397] | 0.1235 [0.1164, 0.1307] |
| diffusion, combined | 0.1323 [0.1270, 0.1376] | 0.1326 [0.1250, 0.1402] | 0.1241 [0.1167, 0.1316] |

Three conclusions, and two of them are negative results that belong in the paper.

**1. The learned transform beats PCA on bit stability, significantly, on all
three datasets.** Every learned arm sits about 0.019 to 0.021 below projection
with non-overlapping intervals, 3/3 datasets. So if the pipeline is going to
reduce 512 dimensions to 128 at all, the key-conditioned transform is a
measurably better way to do it than plain PCA. This is the defensible claim for
keeping the transform, and it is the first time the comparison has been made
without split leakage.

**2. The sketch-aware objective does not improve on the cosine objective.**
The differences are -0.0004 (DB2A), -0.0001 (DB3A) and -0.0006 (NIST) in bit
error rate, against interval half-widths of roughly 0.005. That is an order of
magnitude inside the noise. The train/test mismatch argument in
`cancelable/sketch_loss.py` is sound in principle and the objective is
mathematically correct — the closed form is unit-tested — but on this data it
buys nothing measurable. Report it as a negative result, not as a contribution.

**3. No arm improves FRR or EER at all.** Every FRR interval overlaps every
other, on every dataset, and the same is true of EER. Bit stability moves while
the operating-point metric does not, which is itself informative: at 256 blocks
of 8 bits the score is already far enough above threshold that a 2-point BER
change does not cross it.

**What this means for the architecture.** The transform cannot be justified on
recognition accuracy, because the raw 512-dimensional embedding matches or beats
every transformed arm (and beats the learned arms outright on DB3A). Its
justification has to be the thing this ablation does not measure: key diversity
and unlinkability. With `feature_source="embedding"` the only key-dependent step
left is the hyperplane draw, and the trained transform becomes vestigial — so
the open question is whether raw-embedding sketches remain as unlinkable as the
measured cross-application AUC of 0.543 and cross-renewal AUC of 0.503. That is
the next experiment, and it is the one that decides the final design:

```powershell
# does the no-transform variant keep its unlinkability?
.venv\Scripts\python.exe workflow.py research-run --dataset FVC2004DB2A_embeddings `
    --ephemeral-secret --output runs-research-embedding-db2a
```

then compare `unlinkability.json` against the saved diffusion run. If raw
embedding is equally unlinkable, the honest conclusion is that the transform is
unnecessary and the scheme reduces to keyed-hyperplane sketching plus HMAC. If
it is not, the transform has a measured job and belongs in the design.

---

## Step 4 — re-check the standing invariants

**Do not skip this.** The transform changed, so cancelability has to be
re-measured rather than assumed. Point `research-run` at the new checkpoint.

```powershell
$env:CANCELABLE_TEMPLATE_PEPPER = "<64 hex characters>"
.venv\Scripts\python.exe workflow.py research-run `
    --dataset FVC2004DB2A_embeddings `
    --model runs-sketch\FVC2004DB2A_embeddings\T25_D128\model.pt `
    --output runs-research-sketch-db2a
```

Or use `--ephemeral-secret` instead of providing a pepper. Then confirm, in
`runs-research-sketch-db2a/<dataset>/`:

| Invariant | Required |
|---|---|
| `unlinkability.json` cross-application test AUC | <= 0.60 |
| `unlinkability.json` cross-renewal test AUC | <= 0.60 |
| `revocability.json` vault checks | all pass |
| `non-invertibility.json` withheld-pepper recovery | still 0 |

If any invariant moves, the accuracy gain is not free and the trade-off belongs
in the paper rather than being quietly accepted.

---

## Step 5 — remove the training-split leakage (needed before publication)

The harness re-splits identities per seed, but a checkpoint is trained once on
one split. For a clean comparison the transform must be retrained per split.
This is the honest version of Gate 3 and the one a reviewer will ask for.

Train one checkpoint per split seed into a per-seed models root and evaluate
that seed only:

```powershell
foreach ($s in 1000..1009) {
  .venv\Scripts\python.exe workflow.py train --dataset FVC2004DB2A_embeddings `
      --output runs-sketch-seed$s --loss-mode sketch --seed $s
  .venv\Scripts\python.exe tools\repeated_eval.py --dataset FVC2004DB2A_embeddings `
      --splits 2 --base-seed $s --sources diffusion `
      --model runs-sketch-seed$s\FVC2004DB2A_embeddings\T25_D128\model.pt `
      --output runs-exp-phase5-seed$s
}
```

Note that `workflow.py train --seed $s` makes the model's own split match the
harness seed, so the transform never sees the identities it is tested on. Ten
seeds is about two minutes of training plus ten minutes of evaluation. Take the
first split of each run and aggregate the ten leakage-free numbers.

---

## Step 6 — the BCH revival, if and only if BER drops

The saved fuzzy-commitment run failed with FRR 63-89% because genuine scans
differ by 75-115 bits of roughly 509, and no code of that length corrects the
95th-percentile error count. The binary-symmetric-channel capacity at the
measured BER bounds what any code could extract:

| Measured BER | Capacity x 509 bits |
|---|---|
| 22.6% (saved commitment run) | about 117 bits |
| 15.5% (projection, measured) | about 170 bits |
| 12.6% (embedding, measured) | about 231 bits |

These assume independent bit errors, which the measured `iid_gap` of about
+0.015 suggests is close but slightly conservative, so treat them as indicative.
The figure that governs FRR is the 95th percentile of the error count, not the
mean, so re-run the commitment search only once a feature source shows a clearly
lower BER, and report the percentile alongside the mean.

---

## What to write up regardless of how the gates land

These are findings already in hand and do not depend on any remaining run.

1. **The single-split selections were inside the noise.** At 150 validation
   pairs the binomial standard error on FRR is about 2.1 percentage points,
   larger than every feature-source difference the candidate search acted on.
   The selection flipping from diffusion to projection on DB3A is consistent
   with noise, not with a real dataset-specific preference.
2. **PCA projection measurably costs bit stability**: BER 0.1260 [0.1230, 0.1289]
   without it versus 0.1546 [0.1508, 0.1583] with it, on DB2A over 20 splits.
3. **The bit-independence idealisation is approximately sound.** Observed
   genuine block match exceeds the `(1 - BER)^w` prediction by about 0.015-0.018,
   so the formal analysis is slightly conservative rather than wrong. This
   measures an assumption `paper/README.md` explicitly flags as unproved.
4. **Full-secret substitute success is a scope boundary, not a gap**, and the
   measured substitute cosine of 0.98 to the enrolled centroid shows the
   acceptance region is tight enough that substitute search approximates
   embedding recovery. That is a result, not an apology.
5. **XOR sector folding should be reported as a negative result.** It yields the
   theoretical `2**(b(s-1))` preimage count, yet the saved audit still reaches
   substitute cosine 0.98 against the folded V3 mode, while halving the tag
   count. Measured cost, no measured benefit.
6. **The sketch bit budget controls irreversibility, and the field has been
   operating in its worst regime.** A full-secret attacker learns every sign bit,
   so recovery is one-bit compressed sensing: the achievable angular error
   shrinks as the number of bits `N` grows relative to the feature dimension `d`.
   Measured with `tools/bit_budget_attack.py` on 15 targets per dataset:

   | Blocks x bits | N | N / d | Substitute cosine (DB2A / DB3A / NIST) | Block match |
   |---|---:|---:|---|---:|
   | 512 x 8 | 4096 | 8.0 | 0.971 / 0.970 / 0.970 | 0.78 |
   | 256 x 8 | 2048 | 4.0 | 0.934 / 0.935 / 0.934 | 0.84 |
   | 256 x 4 | 1024 | 2.0 | 0.834 / 0.832 / 0.829 | 1.00 |
   | 256 x 2 | 512 | 1.0 | 0.665 / 0.672 / 0.663 | 1.00 |
   | 256 x 1 | 256 | 0.5 | **0.484 / 0.491 / 0.482** | 1.00 |

   The relationship is monotone and agrees across all three datasets to within
   0.01, because it is a property of the sketch geometry rather than of the data.
   Note the distinction this forces: forging an accepted substitute stays
   possible at every budget, since block match reaches 1.00 in the
   under-determined regime — that is the scope boundary and it is not tunable.
   What the budget controls is **how much the forged vector reveals about the
   original embedding**, which is the ISO irreversibility property, and that is
   tunable by roughly 0.5 in cosine.

   What is still missing before adopting a low budget is the other half of the
   trade-off: recognition accuracy at each budget. Run
   `tools/repeated_eval.py --bits-per-block 1` (and 2, 4) against the current
   `--bits-per-block 8` numbers in `runs-exp-phase0/`, then plot the two curves
   together. A back-of-envelope check is encouraging — 256 single-bit
   comparisons at the measured 12.6% bit error rate separate genuine from
   impostor by roughly twelve standard deviations — but it is not a measurement,
   and the 95th percentile of the error count is what governs FRR.
