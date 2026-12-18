"""Phase 0/1 harness: repeated-split sketch evaluation with confidence intervals.

Why this exists
---------------
Every recognition comparison in ``runs-research-20261017`` rests on a single
70/15/15 identity split with 150 genuine validation pairs. At FRR ~= 0.07 the
binomial standard error on that estimate is about 2.1 percentage points, which
is *larger* than any of the diffusion-vs-projection differences the candidate
search used to pick a winner. Those selections are therefore inside the noise,
and the selection flipped from diffusion to projection on DB3A exactly as noise
would predict.

This harness repeats the whole protocol over many disjoint-identity splits and
reports mean +/- a t-based 95% interval, so that a claimed difference between
feature sources can be distinguished from sampling noise. It also logs the
per-bit intra-class error rate (BER), which is the quantity that actually drives
both the sketch FRR and the feasibility of any error-correcting construction,
and which no existing run recorded as a first-class metric.

Scope and honesty notes
-----------------------
* This measures *recognition behaviour of the sketch*. It does not issue
  templates, run the vault, or make any security claim.
* ``embedding`` and ``projection`` sources need only numpy. ``diffusion``
  requires torch and a trained checkpoint, and is skipped with an explicit
  message when either is unavailable, rather than silently omitted.
* Thresholds are calibrated on validation identities only, then applied
  unchanged to disjoint test identities, matching ``research.py``.
* Nothing here is tuned per split. The same configuration is evaluated on every
  split; no best-of-N selection is performed.

Usage
-----
    python tools/repeated_eval.py --dataset FVC2004DB2A_embeddings --splits 10 \
        --sources embedding,projection --output runs-exp-phase0

    # with torch available, include the trained transform
    python tools/repeated_eval.py --dataset FVC2004DB2A_embeddings --splits 10 \
        --sources embedding,projection,diffusion \
        --model runs/FVC2004DB2A_embeddings/T25_D128/model.pt --output runs-exp-phase0
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cancelable.data import load_dataset, split_subjects, write_json, normalize
from cancelable.metrics import calibrate, describe
from cancelable.sketch import (bit_error_stats, centroid, context_bytes, experiment_key,
                               hyperplanes, pack_blocks, sector_fold)

# Two-sided 95% t critical values by degrees of freedom (n-1); 1.96 beyond df=29.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
        23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045}


def t_critical(n):
    if n < 2:
        return float("nan")
    return _T95.get(n - 1, 1.96)


def summarize(values):
    """Mean with a t-based 95% interval across splits (not across pairs)."""
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    n = len(values)
    if n == 0:
        return None
    mean = float(values.mean())
    if n == 1:
        return {"mean": mean, "sd": None, "se": None, "ci95_low": None, "ci95_high": None, "n": 1}
    sd = float(values.std(ddof=1))
    se = sd / np.sqrt(n)
    half = t_critical(n) * se
    return {"mean": mean, "sd": sd, "se": float(se), "ci95_low": mean - half,
            "ci95_high": mean + half, "n": n}


def make_feature_fn(source, x, train_rows, projection_dim, model_path):
    """Return (features_fn, dimension, note). features_fn maps raw rows -> feature matrix."""
    if source == "embedding":
        # No transform at all: the sketch runs on the normalized embedding.
        # This is the keyed-random-projection (BioHashing-style) baseline.
        return (lambda rows: normalize(rows)), x.shape[1], "normalized embedding, no learned transform"

    if source == "projection":
        # PCA fitted on TRAINING identities only, reproducing Protector.fit_projection.
        train = normalize(x[train_rows])
        center = train.mean(axis=0)
        if projection_dim >= x.shape[1]:
            matrix = np.eye(x.shape[1], dtype=np.float32)
        else:
            _, _, vt = np.linalg.svd(train - center, full_matrices=False)
            if projection_dim > len(vt):
                raise ValueError("PCA dimension exceeds training sample count.")
            matrix = np.ascontiguousarray(vt[:projection_dim].T, dtype=np.float32)

        def project(rows):
            z = normalize(rows)
            return normalize((z - center) @ matrix)

        return project, (projection_dim if projection_dim < x.shape[1] else x.shape[1]), \
            f"training-fitted PCA to {projection_dim} dimensions"

    if source == "diffusion":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "feature_source 'diffusion' needs torch. Install the project requirements and "
                "re-run, or drop 'diffusion' from --sources."
            ) from exc
        if not model_path:
            raise RuntimeError("feature_source 'diffusion' needs --model pointing at a checkpoint.")
        from cancelable.model import load_model
        from cancelable.pipeline import protect_numpy
        model, metadata = load_model(model_path)
        note = (f"trained key-conditioned diffusion from {model_path} "
                f"(best epoch {metadata.get('best_epoch')}); checkpoint splits are NOT reused here")

        def transform(rows):
            key = experiment_key(0, "phase0:diffusion:fixed-transform-key")
            return protect_numpy(model, normalize(rows), [key] * len(rows))

        return transform, model.config.projection_dim, note

    raise ValueError(f"Unknown feature source: {source}")


def protocol_once(features_fn, dimension, x, y, seed, domain, blocks, bits_per_block,
                  sector_size, enrollment_impressions, trials, model_id):
    """One pass of the enrolment/probe protocol used by research.evaluate_protocol.

    For every identity: the first ``enrollment_impressions`` rows form the
    enrolled centroid, and every other row in the split (that identity's
    remaining impressions plus all other identities' rows) is a probe scored
    against that centroid with the claimed enrolment's key.
    """
    scores, targets, ber_records = [], [], []
    for trial in range(trials):
        for identity in np.unique(y):
            own = np.flatnonzero(y == identity)
            enrolled = own[:enrollment_impressions]
            if len(own) <= len(enrolled):
                raise ValueError("Enrollment and probe impressions must differ.")
            prefix = f"phase0:{domain}:{trial}:{identity}"
            key = experiment_key(seed, prefix + ":transform")
            nonce = experiment_key(seed, prefix + ":nonce")
            context = {"application": "phase0-harness",
                       "handle": hashlib.sha256(prefix.encode()).hexdigest(),
                       "version": 1, "model_sha256": model_id}
            center = centroid(x[enrolled])
            features = features_fn(np.vstack((center[None, :] if center.ndim == 1 else center, x)))
            if features.shape[1] != dimension:
                raise ValueError("Feature dimension does not match the hyperplane geometry.")
            matrix = hyperplanes(key, nonce, context_bytes(context), dimension,
                                 blocks * bits_per_block)
            bits = (np.asarray(features, dtype=np.float32) @ matrix) >= 0
            codes = sector_fold(pack_blocks(bits, blocks, bits_per_block), sector_size)
            query = np.setdiff1d(np.arange(len(x)), enrolled)
            values = np.mean(codes[1:] == codes[0], axis=1)
            scores.extend(values[query].tolist())
            targets.extend((y[query] == identity).astype(int).tolist())
            genuine = query[y[query] == identity]
            if len(genuine):
                ber_records.append(bit_error_stats(bits[0], bits[1:][genuine],
                                                   blocks, bits_per_block))
    aggregated_ber = {
        "bit_error_rate": float(np.mean([r["bit_error_rate"] for r in ber_records])),
        "block_match_observed": float(np.mean([r["block_match_observed"] for r in ber_records])),
        "block_match_iid_prediction": float(np.mean([r["block_match_iid_prediction"] for r in ber_records])),
        "enrolments_measured": len(ber_records),
    }
    aggregated_ber["iid_gap"] = (aggregated_ber["block_match_observed"]
                                 - aggregated_ber["block_match_iid_prediction"])
    return np.asarray(scores), np.asarray(targets), aggregated_ber


def evaluate_split(features_fn, dimension, x, y, splits, seed, blocks, bits_per_block,
                   sector_size, enrollment_impressions, trials, target_far, model_id):
    val_rows = np.asarray(splits["validation"])
    test_rows = np.asarray(splits["test"])
    val_s, val_t, _ = protocol_once(features_fn, dimension, x[val_rows], y[val_rows], seed,
                                    "validation", blocks, bits_per_block, sector_size,
                                    enrollment_impressions, trials, model_id)
    theta = calibrate(val_s, val_t, target_far)
    test_s, test_t, ber = protocol_once(features_fn, dimension, x[test_rows], y[test_rows], seed,
                                        "test", blocks, bits_per_block, sector_size,
                                        enrollment_impressions, trials, model_id)
    validation = describe(val_s, val_t, theta)
    test = describe(test_s, test_t, theta)
    return {"split_seed": seed, "threshold": theta,
            "validation": {k: validation[k] for k in ("eer", "frr", "far", "tar", "roc_auc",
                                                      "genuine_pairs", "impostor_pairs")},
            "test": {k: test[k] for k in ("eer", "frr", "far", "tar", "roc_auc",
                                          "genuine_pairs", "impostor_pairs")},
            "bit_errors": ber,
            "test_fingers": int(len(np.unique(y[test_rows])))}


def run(dataset, manifest, sources, splits, base_seed, blocks, bits_per_block, sector_size,
        enrollment_impressions, trials, target_far, projection_dim, model_path, output):
    x, y, entry = load_dataset(manifest, dataset)
    model_id = entry["actual_sha256"]
    results = {"schema_version": 1, "dataset": dataset,
               "dataset_sha256": entry["actual_sha256"],
               "labels_sha256": entry["labels_sha256"],
               "label_spec": entry["labels"],
               "config": {"blocks": blocks, "bits_per_block": bits_per_block,
                          "sector_size": sector_size,
                          "enrollment_impressions": enrollment_impressions,
                          "trials": trials, "target_validation_far": target_far,
                          "projection_dim": projection_dim},
               "protocol": ("Repeated disjoint-identity splits. Thresholds calibrated on validation "
                            "identities at the target FAR, then applied unchanged to disjoint test "
                            "identities. Identical configuration on every split; no per-split tuning "
                            "and no best-of-N selection."),
               "interval_method": ("Mean over splits with a two-sided t-based 95% interval on the "
                                   "across-split standard error. Intervals describe split-to-split "
                                   "variation of this protocol on this data, not population accuracy."),
               "sources": {}, "skipped": {}}
    seeds = [base_seed + i for i in range(splits)]
    started = time.perf_counter()
    for source in sources:
        per_split, failed = [], None
        for seed in seeds:
            split = split_subjects(y, seed)
            try:
                features_fn, dimension, note = make_feature_fn(source, x, np.asarray(split["train"]),
                                                               projection_dim, model_path)
            except RuntimeError as exc:
                failed = str(exc)
                break
            per_split.append(evaluate_split(features_fn, dimension, x, y, split, seed, blocks,
                                            bits_per_block, sector_size, enrollment_impressions,
                                            trials, target_far, model_id))
            print(f"  {dataset} {source} seed={seed}: test EER={per_split[-1]['test']['eer']:.4f} "
                  f"FRR={per_split[-1]['test']['frr']:.4f} FAR={per_split[-1]['test']['far']:.4f} "
                  f"BER={per_split[-1]['bit_errors']['bit_error_rate']:.4f}", flush=True)
        if failed:
            print(f"  {dataset} {source}: SKIPPED - {failed}", flush=True)
            results["skipped"][source] = failed
            continue
        aggregate = {}
        for metric in ("eer", "frr", "far", "tar", "roc_auc"):
            aggregate[f"test_{metric}"] = summarize([r["test"][metric] for r in per_split])
            aggregate[f"validation_{metric}"] = summarize([r["validation"][metric] for r in per_split])
        for metric in ("bit_error_rate", "block_match_observed", "block_match_iid_prediction", "iid_gap"):
            aggregate[metric] = summarize([r["bit_errors"][metric] for r in per_split])
        results["sources"][source] = {"note": note, "feature_dimension": dimension,
                                      "per_split": per_split, "aggregate": aggregate}
    results["seconds"] = time.perf_counter() - started
    if output:
        folder = Path(output) / dataset
        write_json(folder / "repeated_eval.json", results)
        (folder / "repeated_eval.md").write_text(render(results), encoding="utf-8")
    return results


def render(results):
    cfg = results["config"]
    lines = [f"# Repeated-split sketch evaluation: {results['dataset']}", "",
             f"Blocks {cfg['blocks']} x {cfg['bits_per_block']} bits, sector size "
             f"{cfg['sector_size']}, {cfg['enrollment_impressions']} enrolment impressions, "
             f"{cfg['trials']} key trials, validation FAR target {cfg['target_validation_far']}.", "",
             results["protocol"], "", results["interval_method"], ""]
    if results["sources"]:
        first = next(iter(results["sources"].values()))
        n = first["aggregate"]["test_eer"]["n"]
        lines += [f"## Test metrics over {n} splits", "",
                  "| Feature source | Test EER | Test FRR | Test FAR | Bit error rate |",
                  "|---|---|---|---|---|"]
        for name, payload in results["sources"].items():
            agg = payload["aggregate"]

            def cell(key):
                value = agg[key]
                if value is None:
                    return "-"
                if value["ci95_low"] is None:
                    return f"{value['mean']:.4f}"
                return f"{value['mean']:.4f} [{value['ci95_low']:.4f}, {value['ci95_high']:.4f}]"

            lines.append(f"| {name} | {cell('test_eer')} | {cell('test_frr')} | "
                         f"{cell('test_far')} | {cell('bit_error_rate')} |")
        lines += ["", "## Bit-independence check", "",
                  "| Feature source | Observed genuine block match | iid prediction (1-BER)^w | Gap |",
                  "|---|---|---|---|"]
        for name, payload in results["sources"].items():
            agg = payload["aggregate"]
            lines.append(f"| {name} | {agg['block_match_observed']['mean']:.4f} | "
                         f"{agg['block_match_iid_prediction']['mean']:.4f} | "
                         f"{agg['iid_gap']['mean']:+.4f} |")
        lines += ["", "A positive gap means the sign bits are correlated, so the independent-bit "
                      "idealisation in the formal analysis understates real matching. This is a "
                      "measurement of that assumption, not a proof about it.", ""]
    for name, reason in results["skipped"].items():
        lines += [f"**{name}: skipped.** {reason}", ""]
    lines += ["## Limits", "",
              "- Intervals come from repeated splits of the same finite dataset with correlated "
              "impressions; they are conditional on this data, not population guarantees.",
              f"- Identity labels: {results['label_spec'].get('mode')}, "
              f"verified={results['label_spec'].get('verified', False)}.",
              "- Recognition only. No template issuance, vault operation, or security claim.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", default=None,
                        help="Dataset name; repeat for several. Default: all in the manifest.")
    parser.add_argument("--manifest", default="datasets.json")
    parser.add_argument("--sources", default="embedding,projection",
                        help="Comma-separated: embedding, projection, diffusion.")
    parser.add_argument("--splits", type=int, default=10, help="Number of disjoint-identity splits.")
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--blocks", type=int, default=256)
    parser.add_argument("--bits-per-block", type=int, default=8)
    parser.add_argument("--sector-size", type=int, default=1)
    parser.add_argument("--enrollment-impressions", type=int, default=3)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--model", default=None, help="Checkpoint for the diffusion source.")
    parser.add_argument("--output", default="runs-exp-phase0")
    args = parser.parse_args(argv)

    if args.splits < 2:
        parser.error("Use at least two splits; the point of this harness is an interval.")
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    if not sources:
        parser.error("Select at least one feature source.")
    names = args.dataset
    if not names:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        names = [entry["name"] for entry in manifest["datasets"]]
    summary = []
    for name in names:
        print(f"{name}: {args.splits} splits x {len(sources)} sources", flush=True)
        result = run(name, args.manifest, sources, args.splits, args.base_seed, args.blocks,
                     args.bits_per_block, args.sector_size, args.enrollment_impressions,
                     args.trials, args.target_far, args.projection_dim, args.model, args.output)
        summary.append({"dataset": name,
                        "sources": {s: p["aggregate"]["test_eer"] for s, p in result["sources"].items()},
                        "skipped": result["skipped"]})
    if args.output:
        write_json(Path(args.output) / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
