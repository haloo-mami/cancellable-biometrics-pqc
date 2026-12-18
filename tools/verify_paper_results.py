"""Recompute paper tables from saved experiments; this does not prove cryptography."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORDED_SOURCE = {"research.py", "research_metrics.py", "tagged.py", "tagged_pipeline.py", "tagged_vault.py"}
LIFECYCLE_CHECKS = {"replay_rejected", "stale_response_rejected", "old_version_rejected", "old_keys_removed",
                    "nonce_changed", "handle_changed", "tags_changed", "bare_template_rejected",
                    "cross_app_response_rejected", "other_application_still_active", "revoked_enrollment_rejected"}
sys.path.insert(0, str(ROOT))
from cancelable.data import load_dataset
from cancelable.metrics import calibrate, describe
from cancelable.research_metrics import linkability, paired_bootstrap, rate_interval


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def same(actual, expected, location="value"):
    """Compare complete metric trees, rejecting missing fields and nonfinite values."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{location}: fields differ")
        for key, value in expected.items():
            same(actual[key], value, f"{location}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{location}: list differs")
        for index, (a, e) in enumerate(zip(actual, expected)):
            same(a, e, f"{location}[{index}]")
    elif isinstance(expected, bool):
        require(actual is expected, f"{location}: boolean differs")
    elif isinstance(expected, (int, float)):
        require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and math.isfinite(actual) and math.isfinite(expected)
                and math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12), f"{location}: numeric mismatch")
    else:
        require(actual == expected, f"{location}: value differs")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vector(values, name, length=None, binary=False, bounds=None):
    values = np.asarray(values)
    require(values.ndim == 1 and len(values) > 0 and values.dtype.kind in "biuf"
            and np.isfinite(values).all(), f"{name}: need a finite numeric vector")
    require(length is None or len(values) == length, f"{name}: length differs")
    if binary:
        require(set(np.unique(values)) == {0, 1}, f"{name}: need both binary classes")
    if bounds:
        require(values.min() >= bounds[0] and values.max() <= bounds[1], f"{name}: score outside range")
    return values


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_dataset(folder, project=ROOT):
    folder, project = Path(folder), Path(project)
    report, performance = load(folder/"research.json"), load(folder/"performance.json")
    linkage, attacks, lifecycle = [load(folder/name) for name in ("unlinkability.json", "non-invertibility.json", "revocability.json")]
    same(report["performance"], performance, "embedded performance")
    same(report["unlinkability"], linkage, "embedded linkage")
    same(report["non_invertibility"], attacks, "embedded attacks")
    same(report["revocability"], lifecycle, "embedded lifecycle")
    require(report["dataset"] == folder.name, "Dataset directory and report disagree")
    inputs = [folder/name for name in ("research.json", "performance.json", "policy.json", "unlinkability.json",
                                      "non-invertibility.json", "revocability.json", "recognition-scores.npz", "linkage-scores.npz")]
    require(set(report["provenance"]["source_sha256"]) == RECORDED_SOURCE, "Recorded source module set differs")
    for name, digest in report["provenance"]["source_sha256"].items():
        require(Path(name).name == name, "Invalid source file name")
        require(sha(project/"cancelable"/name) == digest, f"Source hash differs: {name}")
    model_path = Path(report["model_path"])
    if not model_path.is_file():
        matches = list((project/"runs"/report["dataset"]).glob("*/model.pt"))
        matches = [path for path in matches if sha(path) == report["provenance"]["model_sha256"]]
        require(len(matches) == 1, "Cannot locate the recorded model uniquely")
        model_path = matches[0]
    require(sha(model_path) == report["provenance"]["model_sha256"], "Model hash differs")
    _, _, entry = load_dataset(project/"datasets.json", report["dataset"])
    for source, recorded in (("actual_sha256", "dataset_sha256"), ("labels_sha256", "labels_sha256")):
        require(entry[source] == report["provenance"][recorded], f"Input hash differs: {recorded}")
    policy = load(folder/"policy.json")
    same(policy["model_sha256"], report["provenance"]["model_sha256"], "policy model")
    with np.load(folder/"recognition-scores.npz", allow_pickle=False) as scores:
        val_y, test_y = scores["validation_targets"], scores["test_targets"]
        for split in ("validation", "test"):
            targets = vector(scores[f"{split}_targets"], f"{split} targets", binary=True)
            for source in ("protected", "original", "float"):
                vector(scores[f"{split}_{source}"], f"{split} {source}", len(targets),
                       bounds=(0, 1) if source == "protected" else (-1.000001, 1.000001))
            for role in ("claims", "probes"):
                ids = vector(scores[f"{split}_{role}"], f"{split} {role}", len(targets))
                require(np.equal(ids, np.floor(ids)).all(), "Identity labels must be integral")
            require(np.array_equal(targets, (scores[f"{split}_claims"] == scores[f"{split}_probes"]).astype(int)), "Claim/probe identity labels disagree")
        target_far = performance["target_validation_far"]
        theta = calibrate(scores["validation_protected"], val_y, target_far)
        original_theta = calibrate(scores["validation_original"], val_y, target_far)
        same(theta, policy["threshold"], "policy calibration")
        for field, source in (("protected", "protected"), ("original_embedding_baseline", "original"), ("transformed_float_baseline", "float")):
            threshold = calibrate(scores[f"validation_{source}"], val_y, target_far)
            same(describe(scores[f"test_{source}"], test_y, threshold), performance[field], field)
        same(describe(scores["validation_protected"], val_y, theta), performance["validation"], "validation")
        uncertainty = performance["uncertainty"]
        recomputed = paired_bootstrap(scores["test_protected"], scores["test_original"], test_y,
                                     scores["test_claims"], scores["test_probes"], theta, original_theta,
                                     uncertainty["requested_repetitions"], uncertainty["seed"])
        same(recomputed, uncertainty, "bootstrap")
        same(performance["protected"]["eer"]-performance["original_embedding_baseline"]["eer"], performance["eer_increase"], "EER difference")
        same(performance["original_embedding_baseline"]["tar"]-performance["protected"]["tar"], performance["tar_drop"], "TAR difference")
        for point in performance["operating_points"]:
            for field, source in (("protected_test", "protected"), ("original_test", "original")):
                threshold = calibrate(scores[f"validation_{source}"], val_y, point["target_validation_far"])
                same(describe(scores[f"test_{source}"], test_y, threshold), point[field], "operating point")
    links = {}
    with np.load(folder/"linkage-scores.npz", allow_pickle=False) as scores:
        for relation in ("cross_application", "cross_renewal"):
            item = linkage[relation]
            y = vector(scores[f"{relation}_targets"], f"{relation} targets", binary=True).astype(bool)
            require(item["selected_attack"] == max(item["validation_auc"], key=item["validation_auc"].get), "Attack selection differs from validation rule")
            for name, metric in item["attacks"].items():
                values = vector(scores[f"{relation}_{name}"], f"{relation} {name}", len(y), bounds=(0, 1))
                same(linkability(values[y], values[~y], bins=metric["bins"]), metric, f"{relation}.{name}")
            same(item["selected_test"], item["attacks"][item["selected_attack"]], "selected linkage metric")
            occupied = int(np.count_nonzero(np.asarray(item["selected_test"]["mated_mass"])+np.asarray(item["selected_test"]["nonmated_mass"])))
            links[relation] = {"attacker": item["selected_attack"], "auc": item["selected_test"]["roc_auc"],
                               "d_sys": item["selected_test"]["d_sys"], "occupied_bins": occupied,
                               "mated_comparisons": int(y.sum()), "nonmated_comparisons": int((~y).sum())}
    local, full = attacks["both_keys_compromised"], attacks["all_secrets_compromised"]
    require(local["targets"] > 0 and full["targets"] > 0, "Attack target sets must be nonempty")
    require(all(type(row["block_codes_recovered"]) is bool for row in local["outcomes"]), "Decode flags must be booleans")
    require(all(type(row["protected_match_success"]) is bool for row in full["outcomes"]), "Attack success flags must be booleans")
    complete_decodes = sum(row["block_codes_recovered"] for row in local["outcomes"])
    require(len(local["outcomes"]) == local["targets"], "Local attack count differs")
    same(complete_decodes/local["targets"], local["block_enumeration_recovery_rate"], "complete-decoding rate")
    successes = sum(row["protected_match_success"] for row in full["outcomes"])
    require(len(full["outcomes"]) == full["targets"], "Full attack count differs")
    same(successes/full["targets"], full["success_rate"], "full-secret attack rate")
    same(rate_interval(successes, full["targets"]), full["success_rate_95pct_wilson"], "attack interval")
    for row in full["outcomes"]:
        same(row["score"] >= theta, row["protected_match_success"], "accepted-substitute threshold")
        same(row["original_centroid_cosine"] >= original_theta, row["accepted_by_original_cosine_threshold"], "original cosine threshold")
    require(lifecycle["tested_identities"] > 0 and len(lifecycle["outcomes"]) == lifecycle["tested_identities"], "Lifecycle count differs or is empty")
    for row in lifecycle["outcomes"]:
        require(set(row["operational_checks"]) == LIFECYCLE_CHECKS, "Lifecycle check names differ")
        require(all(type(flag) is bool for flag in row["operational_checks"].values()), "Lifecycle flags must be booleans")
        require(type(row["genuine_before"]) is bool and type(row["genuine_after"]) is bool, "Genuine flags must be booleans")
    operational = all(all(row["operational_checks"].values()) for row in lifecycle["outcomes"])
    same(operational, lifecycle["all_operational_checks_passed"], "lifecycle summary")
    return {"dataset": report["dataset"], "inputs": {str(path.relative_to(folder)): sha(path) for path in inputs},
            "recorded_source_hashes_verified": report["provenance"]["source_sha256"],
            "original": performance["original_embedding_baseline"], "protected": performance["protected"],
            "target_validation_far": performance["target_validation_far"],
            "eer_change": performance["eer_increase"], "tar_drop": performance["tar_drop"],
            "intervals": performance["uncertainty"]["intervals"], "linkage": links,
            "local_complete_decode_successes": complete_decodes, "local_targets": local["targets"],
            "partial_block_recovery_counts": "not logged", "full_secret_successes": successes, "full_secret_targets": full["targets"],
            "full_secret_success_interval": full["success_rate_95pct_wilson"],
            "lifecycle_targets": lifecycle["tested_identities"], "operational_pass": operational,
            "genuine_before": sum(row["genuine_before"] for row in lifecycle["outcomes"]),
            "genuine_after": sum(row["genuine_after"] for row in lifecycle["outcomes"]),
            "data_labels_verified": entry["labels"].get("verified", entry["labels"]["mode"] == "file")}


def write_tables(rows, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    aliases = {"FVC2004DB2A_embeddings": "FVC2004 DB2A", "FVC2004DB3A_EMBEDDING": "FVC2004 DB3A", "NIST_SD4_embeddings": "NIST SD4 subset"}
    md = ["# Recomputed paper results", "", "Generated from saved score arrays and checked against the experiment reports; not a cryptographic proof.", "",
          "| Dataset | Original EER | Protected EER | Protected FAR | Protected TAR | EER change (pp) | 95% interval (pp) |",
          "|---|---:|---:|---:|---:|---:|---|" ]
    tex = [r"% GENERATED by tools/verify_paper_results.py; do not transcribe values manually.",
           r"\begin{table}[ht]\centering\small", r"\caption{Held-out recognition; thresholds are calibrated on validation fingers at their recorded FAR targets. EER is not overall accuracy.}\label{tab:recognition}",
           r"\begin{tabular}{lrrrr}\toprule Dataset & Original EER & Protected EER & Test FAR & Test TAR\\\midrule"]
    for row in rows:
        name = aliases.get(row["dataset"], row["dataset"].replace("_", " "))
        p, b = row["protected"], row["original"]
        ci = row["intervals"]["eer_increase"]
        md.append(f"| {name} | {b['eer']:.2%} | {p['eer']:.2%} | {p['far']:.2%} | {p['tar']:.2%} | {100*row['eer_change']:+.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] |")
        tex.append(f"{name} & {100*b['eer']:.2f}\\% & {100*p['eer']:.2f}\\% & {100*p['far']:.2f}\\% & {100*p['tar']:.2f}\\% \\\\")
    tex.extend([r"\bottomrule\end{tabular}\end{table}", r"\begin{table}[ht]\centering\small",
                r"\caption{Evidence limits: complete decoding with the external secret withheld; accepted substitutes with effective secrets exposed; selected test linkage AUC.}\label{tab:security-evidence}",
                r"\begin{tabular}{lrrrr}\toprule Dataset & Decode & Substitute & App AUC & Renewal AUC\\\midrule"])
    md.extend(["", "| Dataset | Complete decode / targets | Full-secret substitute / targets | App AUC | Renewal AUC | Lifecycle operational pass |", "|---|---:|---:|---:|---:|---|"])
    for row in rows:
        name = aliases.get(row["dataset"], row["dataset"].replace("_", " "))
        app, renewal = row["linkage"]["cross_application"]["auc"], row["linkage"]["cross_renewal"]["auc"]
        local, full = f"{row['local_complete_decode_successes']}/{row['local_targets']}", f"{row['full_secret_successes']}/{row['full_secret_targets']}"
        md.append(f"| {name} | {local} | {full} | {app:.3f} | {renewal:.3f} | {row['operational_pass']} |")
        tex.append(f"{name} & {local} & {full} & {app:.3f} & {renewal:.3f} \\\\")
    tex.extend([r"\bottomrule\end{tabular}\end{table}",
                r"\begin{table}[ht]\centering\small",
                r"\caption{Paired changes in percentage points (pp) and conditional 95\% identity-bootstrap intervals. Model, selection and calibration are held fixed.}\label{tab:uncertainty}",
                r"\begin{tabular}{lrrrr}\toprule Dataset & EER change & 95\% interval & TAR loss & 95\% interval\\\midrule"])
    md.extend(["", "| Dataset | TAR loss (pp) | 95% interval (pp) |", "|---|---:|---|"])
    for row in rows:
        name = aliases.get(row["dataset"], row["dataset"].replace("_", " "))
        eci, tci = row["intervals"]["eer_increase"], row["intervals"]["tar_drop"]
        tex.append(f"{name} & {100*row['eer_change']:+.3f} & [{100*eci[0]:.3f}, {100*eci[1]:.3f}] & {100*row['tar_drop']:.3f} & [{100*tci[0]:.3f}, {100*tci[1]:.3f}] \\\\")
        md.append(f"| {name} | {100*row['tar_drop']:.3f} | [{100*tci[0]:.3f}, {100*tci[1]:.3f}] |")
    tex.extend([r"\bottomrule\end{tabular}\end{table}",
                r"\noindent Partial block-recovery counts were not logged. Compare performance intervals with predeclared margins. Near-chance linkage AUC does not prove unlinkability. Label-verification status is recorded in the manifest."])
    md.extend(["", "Zero complete decodes does not imply zero individual blocks recovered; partial counts were not logged.",
               "Compare interval upper bounds with predeclared margins; see the manifest for label-verification status.",
               "Coarse histogram D_sys=0 can result from all scores occupying one bin; it does not establish perfect unlinkability.",
               "This verifier checks the saved evidence. It does not regenerate biometric experiments or validate the PRF/KDF assumptions.", ""])
    (output/"verified_results.md").write_text("\n".join(md), encoding="utf-8")
    (output/"verified_results.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT/"runs-research-20261017")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"paper")
    args = parser.parse_args(argv)
    directories = sorted(path.parent for path in args.results_root.glob("*/research.json"))
    require(bool(directories), "No research reports found")
    rows = [verify_dataset(path) for path in directories]
    manifest = {"schema_version": 1, "scope": "Saved-evidence consistency check; not a cryptographic or machine-checked proof",
                "verifier_sha256": sha(__file__), "datasets": rows,
                "limits": ["Inputs can be self-consistent without being scientifically valid; no signatures or chain of custody are established.",
                           "Original labels and extractor provenance are unverified.",
                           "This does not replay secret-dependent experiments; ephemeral secrets were deliberately not retained.",
                           "Only the five source modules recorded by the original experiment can be checked against that original record."]}
    write_tables(rows, args.output_dir)
    (args.output_dir/"verification_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"verified_datasets": len(rows), "output": str(args.output_dir), "cryptographic_assumptions_verified": False}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EvidenceError, KeyError, OSError, ValueError) as error:
        print(f"Evidence verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
