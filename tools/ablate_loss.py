"""Leakage-free ablation of feature source and training objective (Gate 3).

Why a separate driver
---------------------
``tools/repeated_eval.py`` re-splits identities per seed, but a checkpoint is
trained once on one split. Evaluating one checkpoint across many splits leaks:
identities in the model's training set reappear as test identities, and the leak
flatters the learned transform while the ``embedding`` and ``projection`` arms
have no equivalent advantage.

This driver removes the leak. For every split seed it trains a fresh transform
with that same seed, so ``pipeline.train``'s internal ``split_subjects(y, seed)``
matches the split the harness then evaluates. The transform therefore never sees
the identities it is tested on, and all arms are compared on identical splits.

Arms
----
``embedding``   normalized embedding, no learned transform (BioHashing-style)
``projection``  training-fitted PCA only, no learned transform
``cosine``      diffusion trained with the original ``four_losses``
``sketch``      diffusion trained with the block-match objective
``combined``    diffusion trained with both

Reading the result
------------------
Gate 3 asks whether a trained transform beats plain PCA once trained for the
metric that is actually reported. "Beats" means non-overlapping 95% intervals on
bit error rate and FRR, not a better mean. Every arm is reported whatever it
shows; there is no best-of-N selection anywhere in this script.

Usage
-----
    python tools/ablate_loss.py --dataset FVC2004DB2A_embeddings --seeds 10 \
        --output runs-exp-gate3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cancelable.data import load_dataset, split_subjects, write_json
from tools.repeated_eval import evaluate_split, make_feature_fn, summarize

LEARNED_ARMS = ("cosine", "sketch", "combined")
PLAIN_ARMS = ("embedding", "projection")


def train_arm(manifest, dataset, seed, loss_mode, bits_per_block, models_root, epochs,
              steps, projection_dim, device):
    """Train one transform whose internal split matches ``seed``."""
    from cancelable.pipeline import train
    output = Path(models_root) / loss_mode / f"seed{seed}" / dataset / f"T{steps}_D{projection_dim}"
    if (output / "model.pt").exists():
        return output / "model.pt"
    train(manifest, dataset, output, epochs=epochs, steps=steps, projection_dim=projection_dim,
          seed=seed, device=device, loss_mode=loss_mode, bits_per_block=bits_per_block)
    return output / "model.pt"


def run(dataset, manifest, arms, seeds, base_seed, blocks, bits_per_block, sector_size,
        enrollment_impressions, trials, target_far, projection_dim, epochs, steps, device,
        models_root, output, keep_models):
    x, y, entry = load_dataset(manifest, dataset)
    model_id = entry["actual_sha256"]
    seed_list = [base_seed + i for i in range(seeds)]
    collected = {arm: [] for arm in arms}
    started = time.perf_counter()
    for seed in seed_list:
        split = split_subjects(y, seed)
        train_rows = np.asarray(split["train"])
        for arm in arms:
            if arm in PLAIN_ARMS:
                features_fn, dimension, note = make_feature_fn(arm, x, train_rows,
                                                               projection_dim, None)
            else:
                path = train_arm(manifest, dataset, seed, arm, bits_per_block, models_root,
                                 epochs, steps, projection_dim, device)
                features_fn, dimension, note = make_feature_fn("diffusion", x, train_rows,
                                                               projection_dim, str(path))
            record = evaluate_split(features_fn, dimension, x, y, split, seed, blocks,
                                    bits_per_block, sector_size, enrollment_impressions,
                                    trials, target_far, model_id)
            record["arm"] = arm
            record["note"] = note
            collected[arm].append(record)
            print(f"  {dataset} {arm} seed={seed}: EER={record['test']['eer']:.4f} "
                  f"FRR={record['test']['frr']:.4f} FAR={record['test']['far']:.4f} "
                  f"BER={record['bit_errors']['bit_error_rate']:.4f}", flush=True)
    results = {"schema_version": 1, "dataset": dataset,
               "dataset_sha256": entry["actual_sha256"],
               "labels_sha256": entry["labels_sha256"],
               "label_spec": entry["labels"],
               "config": {"blocks": blocks, "bits_per_block": bits_per_block,
                          "sector_size": sector_size, "trials": trials,
                          "enrollment_impressions": enrollment_impressions,
                          "target_validation_far": target_far,
                          "projection_dim": projection_dim, "epochs": epochs, "steps": steps},
               "split_seeds": seed_list,
               "protocol": ("One transform trained per split seed, with the transform's own "
                            "train/validation/test split equal to the evaluated split, so no test "
                            "identity is ever seen during training. All arms share identical "
                            "splits. Thresholds calibrated on validation identities only. Every "
                            "arm is reported; no best-of-N selection."),
               "arms": {}}
    for arm in arms:
        aggregate = {}
        for metric in ("eer", "frr", "far", "tar", "roc_auc"):
            aggregate[f"test_{metric}"] = summarize([r["test"][metric] for r in collected[arm]])
        for metric in ("bit_error_rate", "block_match_observed", "block_match_iid_prediction",
                       "iid_gap"):
            aggregate[metric] = summarize([r["bit_errors"][metric] for r in collected[arm]])
        results["arms"][arm] = {"per_seed": collected[arm], "aggregate": aggregate,
                                "learned": arm in LEARNED_ARMS}
    results["seconds"] = time.perf_counter() - started
    if output:
        folder = Path(output) / dataset
        write_json(folder / "ablation.json", results)
        (folder / "ablation.md").write_text(render(results), encoding="utf-8")
    if not keep_models and Path(models_root).exists():
        shutil.rmtree(models_root, ignore_errors=True)
    return results


def _interval(value):
    if value is None:
        return "-"
    if value.get("ci95_low") is None:
        return f"{value['mean']:.4f}"
    return f"{value['mean']:.4f} [{value['ci95_low']:.4f}, {value['ci95_high']:.4f}]"


def _disjoint(a, b):
    """True when two 95% intervals do not overlap."""
    if a is None or b is None or a.get("ci95_low") is None or b.get("ci95_low") is None:
        return False
    return a["ci95_high"] < b["ci95_low"] or b["ci95_high"] < a["ci95_low"]


def render(results):
    cfg = results["config"]
    n = len(results["split_seeds"])
    lines = [f"# Leakage-free loss/feature ablation: {results['dataset']}", "",
             f"{n} split seeds, blocks {cfg['blocks']} x {cfg['bits_per_block']} bits, "
             f"sector size {cfg['sector_size']}, {cfg['enrollment_impressions']} enrolment "
             f"impressions, {cfg['trials']} key trials, validation FAR target "
             f"{cfg['target_validation_far']}.", "", results["protocol"], "",
             "## Test metrics (mean with t-based 95% interval over seeds)", "",
             "| Arm | Learned | Test EER | Test FRR | Test FAR | Bit error rate |",
             "|---|---|---|---|---|---|"]
    for arm, payload in results["arms"].items():
        agg = payload["aggregate"]
        lines.append(f"| {arm} | {'yes' if payload['learned'] else 'no'} | "
                     f"{_interval(agg['test_eer'])} | {_interval(agg['test_frr'])} | "
                     f"{_interval(agg['test_far'])} | {_interval(agg['bit_error_rate'])} |")
    arms = results["arms"]
    if "projection" in arms:
        reference = arms["projection"]["aggregate"]
        lines += ["", "## Gate 3: each learned arm against the projection baseline", "",
                  "A learned transform only earns its place when its interval sits clear of the "
                  "baseline's, not merely when its mean is better.", "",
                  "| Arm | BER vs projection | Intervals disjoint | FRR vs projection | Intervals disjoint |",
                  "|---|---|---|---|---|"]
        for arm in LEARNED_ARMS:
            if arm not in arms:
                continue
            agg = arms[arm]["aggregate"]
            ber_delta = agg["bit_error_rate"]["mean"] - reference["bit_error_rate"]["mean"]
            frr_delta = agg["test_frr"]["mean"] - reference["test_frr"]["mean"]
            lines.append(
                f"| {arm} | {ber_delta:+.4f} | "
                f"{'yes' if _disjoint(agg['bit_error_rate'], reference['bit_error_rate']) else 'no'} | "
                f"{frr_delta:+.4f} | "
                f"{'yes' if _disjoint(agg['test_frr'], reference['test_frr']) else 'no'} |")
        lines += ["", "Negative deltas favour the learned arm.", ""]
    lines += ["## Bit-independence check", "",
              "| Arm | Observed genuine block match | iid prediction (1-BER)^w | Gap |",
              "|---|---|---|---|"]
    for arm, payload in results["arms"].items():
        agg = payload["aggregate"]
        lines.append(f"| {arm} | {agg['block_match_observed']['mean']:.4f} | "
                     f"{agg['block_match_iid_prediction']['mean']:.4f} | "
                     f"{agg['iid_gap']['mean']:+.4f} |")
    lines += ["", "## Limits", "",
              "- Intervals describe seed-to-seed variation of this protocol on this finite "
              "dataset with correlated impressions, not population accuracy.",
              f"- Identity labels: {results['label_spec'].get('mode')}, "
              f"verified={results['label_spec'].get('verified', False)}.",
              "- Recognition and bit stability only. The training objective is an accuracy "
              "objective and carries no inversion-resistance claim: a differentiable transform "
              "stays differentiable for a key-holding attacker.",
              "- Cancelability invariants (cross-application and cross-renewal linkage, "
              "revocation, withheld-pepper recovery) are not measured here and must be "
              "re-checked with `research-run` on any checkpoint that is adopted.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--manifest", default="datasets.json")
    parser.add_argument("--arms", default="embedding,projection,cosine,sketch,combined")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--blocks", type=int, default=256)
    parser.add_argument("--bits-per-block", type=int, default=8)
    parser.add_argument("--sector-size", type=int, default=1)
    parser.add_argument("--enrollment-impressions", type=int, default=3)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--models-root", default="runs-ablation-models",
                        help="Scratch root for per-seed checkpoints; never 'runs'")
    parser.add_argument("--keep-models", action="store_true",
                        help="Keep per-seed checkpoints instead of deleting them afterwards")
    parser.add_argument("--output", default="runs-exp-gate3")
    args = parser.parse_args(argv)

    if args.seeds < 2:
        parser.error("Use at least two seeds; the comparison needs an interval.")
    if Path(args.models_root).resolve() == Path("runs").resolve():
        parser.error("--models-root must not be 'runs'; validated checkpoints live there.")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(arms) - set(LEARNED_ARMS) - set(PLAIN_ARMS)
    if unknown:
        parser.error(f"Unknown arms: {sorted(unknown)}")
    names = args.dataset
    if not names:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        names = [entry["name"] for entry in manifest["datasets"]]
    summary = []
    for name in names:
        print(f"{name}: {args.seeds} seeds x {len(arms)} arms", flush=True)
        result = run(name, args.manifest, arms, args.seeds, args.base_seed, args.blocks,
                     args.bits_per_block, args.sector_size, args.enrollment_impressions,
                     args.trials, args.target_far, args.projection_dim, args.epochs,
                     args.steps, args.device, args.models_root, args.output, args.keep_models)
        summary.append({"dataset": name,
                        "arms": {arm: {"test_frr": payload["aggregate"]["test_frr"],
                                       "bit_error_rate": payload["aggregate"]["bit_error_rate"]}
                                 for arm, payload in result["arms"].items()}})
    if args.output:
        write_json(Path(args.output) / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
