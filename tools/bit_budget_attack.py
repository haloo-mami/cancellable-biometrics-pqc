"""Does the sketch bit budget control how close a substitute lands? (future-work probe)

The question
------------
The saved full-secret audit recovers substitutes at cosine 0.98 to the enrolled
centroid, i.e. finding an accepted substitute almost recovers the embedding.
That is not bad luck. An attacker who holds every secret learns the full sign
pattern (enumerating each block against its HMAC reveals all of its bits), so
the attack is exactly one-bit compressed sensing: recover a unit vector x in
R^d from sign(R^T x) with N random hyperplanes. The achievable angular error of
that problem shrinks as N/d grows, so a sketch with many more bits than
dimensions pins x down almost uniquely.

Current configurations sit at N/d = 4 (2048 bits over 512 dimensions) or higher,
because the literature treats the bit budget purely as an accuracy parameter and
more bits never hurt accuracy. This script sweeps N/d downward, into the
under-determined regime, and measures how far the recovered substitute lands.

What the attacker is given here (deliberately generous)
------------------------------------------------------
* the full hyperplane matrix, i.e. the transform key, nonce and context
* the complete sign pattern of the target, i.e. the effective tag key
* ``feature_source="embedding"``, so there is no learned transform in the way

This is the strongest of the scenarios in the threat ladder, the one the project
reports as a scope boundary. The point is not to defend it but to measure how
much information the sketch geometry gives away inside it.

Two estimators are run and the better one is reported:
* the standard one-bit sensing estimator, x = normalize(R s)
* projected gradient on a hinge over the sign constraints, from that start

Reported per configuration: cosine of the substitute to the true centroid, and
the fraction of blocks it reproduces. A genuine probe at these settings matches
roughly 0.36 of blocks at 8 bits, so a substitute far above that is accepted.

This is a probe, not a security claim. It measures one attack family at one
budget on three datasets.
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

from cancelable.data import load_dataset, normalize, write_json
from cancelable.sketch import (centroid, context_bytes, experiment_key, hyperplanes,
                               pack_blocks)


def recover(signs, matrix, iterations, margin, step):
    """Recover a unit vector from its sign pattern.

    ``signs`` is +/-1 per hyperplane, ``matrix`` is [dimension, bits]. Starts from
    the one-bit sensing estimator and refines with projected gradient on the
    hinge sum_j max(0, margin - s_j (x . r_j)), renormalizing each step.
    """
    estimate = matrix @ signs
    norm = np.linalg.norm(estimate)
    if norm < 1e-12:
        estimate = np.random.default_rng(0).standard_normal(matrix.shape[0]).astype(np.float32)
        norm = np.linalg.norm(estimate)
    best = estimate / norm
    current = best.copy()
    for _ in range(iterations):
        products = current @ matrix
        violated = (signs * products) < margin
        if not violated.any():
            break
        gradient = matrix[:, violated] @ signs[violated]
        current = current + step * gradient / max(1, violated.sum())
        current /= max(np.linalg.norm(current), 1e-12)
    return best, current


def block_match(candidate, matrix, target_codes, blocks, bits_per_block):
    bits = (candidate[None, :] @ matrix) >= 0
    codes = pack_blocks(bits, blocks, bits_per_block)[0]
    return float(np.mean(codes == target_codes))


def run_config(x, y, fingers, blocks, bits_per_block, enrollment_impressions,
               iterations, margin, step, seed):
    dimension = x.shape[1]
    total_bits = blocks * bits_per_block
    rows = []
    for finger in fingers:
        own = np.flatnonzero(y == finger)
        enrolled = own[:enrollment_impressions]
        truth = centroid(x[enrolled])
        prefix = f"bit-budget:{blocks}x{bits_per_block}:{finger}"
        key = experiment_key(seed, prefix + ":transform")
        nonce = experiment_key(seed, prefix + ":nonce")
        context = {"application": "bit-budget-probe",
                   "handle": hashlib.sha256(prefix.encode()).hexdigest(),
                   "version": 1, "model_sha256": "probe"}
        matrix = hyperplanes(key, nonce, context_bytes(context), dimension, total_bits)
        products = truth @ matrix
        signs = np.where(products >= 0, 1.0, -1.0).astype(np.float32)
        target_codes = pack_blocks((products >= 0)[None, :], blocks, bits_per_block)[0]
        start, refined = recover(signs, matrix, iterations, margin, step)
        candidates = {"one_bit_estimator": start, "hinge_refined": refined}
        scored = {}
        for name, candidate in candidates.items():
            scored[name] = {"block_match": block_match(candidate, matrix, target_codes,
                                                       blocks, bits_per_block),
                            "cosine_to_truth": float(np.dot(candidate, truth))}
        best = max(scored, key=lambda name: scored[name]["block_match"])
        rows.append({"finger": int(finger), "best_estimator": best,
                     "block_match": scored[best]["block_match"],
                     "cosine_to_truth": scored[best]["cosine_to_truth"],
                     "estimators": scored})
    return {"blocks": blocks, "bits_per_block": bits_per_block, "total_bits": total_bits,
            "dimension": dimension, "bits_per_dimension": total_bits / dimension,
            "targets": len(rows),
            "mean_cosine_to_truth": float(np.mean([r["cosine_to_truth"] for r in rows])),
            "max_cosine_to_truth": float(np.max([r["cosine_to_truth"] for r in rows])),
            "mean_block_match": float(np.mean([r["block_match"] for r in rows])),
            "per_target": rows}


def run(dataset, manifest, budgets, targets, enrollment_impressions, iterations,
        margin, step, seed, output):
    x, y, entry = load_dataset(manifest, dataset)
    x = normalize(x)
    rng = np.random.default_rng(seed + 7)
    available = np.unique(y)
    fingers = rng.choice(available, size=min(targets, len(available)), replace=False)
    fingers = np.sort(fingers)
    results = {"schema_version": 1, "dataset": dataset,
               "dataset_sha256": entry["actual_sha256"],
               "label_spec": entry["labels"],
               "feature_source": "embedding",
               "attacker_knowledge": ("Full hyperplane matrix and the complete target sign "
                                      "pattern, i.e. every secret. No learned transform in "
                                      "the path. This is the scope-boundary scenario."),
               "enrollment_impressions": enrollment_impressions,
               "targets": [int(f) for f in fingers],
               "optimizer": {"iterations": iterations, "margin": margin, "step": step},
               "configs": []}
    started = time.perf_counter()
    for blocks, bits_per_block in budgets:
        config = run_config(x, y, fingers, blocks, bits_per_block, enrollment_impressions,
                            iterations, margin, step, seed)
        results["configs"].append(config)
        print(f"  {dataset} {blocks}x{bits_per_block} (N={config['total_bits']}, "
              f"N/d={config['bits_per_dimension']:.2f}): "
              f"cosine={config['mean_cosine_to_truth']:.4f} "
              f"block_match={config['mean_block_match']:.4f}", flush=True)
    results["seconds"] = time.perf_counter() - started
    if output:
        folder = Path(output) / dataset
        write_json(folder / "bit_budget.json", results)
        (folder / "bit_budget.md").write_text(render(results), encoding="utf-8")
    return results


def render(results):
    lines = [f"# Bit budget versus substitute distance: {results['dataset']}", "",
             results["attacker_knowledge"], "",
             f"Feature source: embedding (no learned transform), "
             f"{results['enrollment_impressions']} enrolment impressions, "
             f"{len(results['targets'])} target fingers.", "",
             "| Blocks x bits | Total bits N | N / d | Mean substitute cosine | Max cosine | Mean block match |",
             "|---|---:|---:|---:|---:|---:|"]
    for config in results["configs"]:
        lines.append(f"| {config['blocks']} x {config['bits_per_block']} | "
                     f"{config['total_bits']} | {config['bits_per_dimension']:.2f} | "
                     f"{config['mean_cosine_to_truth']:.4f} | "
                     f"{config['max_cosine_to_truth']:.4f} | "
                     f"{config['mean_block_match']:.4f} |")
    lines += ["", "Lower substitute cosine means the recovered vector sits further from the "
                  "enrolled centroid, so finding an accepted substitute reveals less about the "
                  "original embedding. A genuine probe reproduces roughly 0.36 of blocks at 8 "
                  "bits per block, so a substitute well above that would be accepted.", "",
              "## Limits", "",
              "- One attack family (one-bit sensing estimator plus hinge refinement) at one "
              "budget; a stronger attacker may do better at every N/d.",
              "- Substitute distance only. Recognition accuracy at each budget must be measured "
              "separately with `tools/repeated_eval.py` before any configuration is adopted.",
              "- No security claim: this probes how much the sketch geometry leaks inside the "
              "full-secret scope boundary.", ""]
    return "\n".join(lines)


def parse_budgets(text):
    budgets = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        blocks, _, bits = item.partition("x")
        budgets.append((int(blocks), int(bits)))
    if not budgets:
        raise ValueError("Provide at least one budget as blocksXbits, e.g. 256x8")
    return budgets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--manifest", default="datasets.json")
    parser.add_argument("--budgets", default="256x1,256x2,256x4,256x8,512x8",
                        help="Comma-separated blocksXbits configurations")
    parser.add_argument("--targets", type=int, default=15)
    parser.add_argument("--enrollment-impressions", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--step", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="runs-exp-bitbudget")
    args = parser.parse_args(argv)

    budgets = parse_budgets(args.budgets)
    names = args.dataset
    if not names:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        names = [entry["name"] for entry in manifest["datasets"]]
    summary = []
    for name in names:
        print(f"{name}: {len(budgets)} budgets x {args.targets} targets", flush=True)
        result = run(name, args.manifest, budgets, args.targets, args.enrollment_impressions,
                     args.iterations, args.margin, args.step, args.seed, args.output)
        summary.append({"dataset": name,
                        "configs": [{"total_bits": c["total_bits"],
                                     "bits_per_dimension": c["bits_per_dimension"],
                                     "mean_cosine_to_truth": c["mean_cosine_to_truth"],
                                     "mean_block_match": c["mean_block_match"]}
                                    for c in result["configs"]]})
    if args.output:
        write_json(Path(args.output) / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
