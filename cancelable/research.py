"""End-to-end four-property experiments; findings never become security proofs."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import secrets
import time

import numpy as np
import torch

from .data import digest_file, load_dataset, write_json
from .metrics import calibrate, describe, roc
from .model import key_material, load_model
from .pipeline import check_provenance, experiment_key
from .research_metrics import (fit_linkage_attacker, linkability, linkage_predictions,
                               paired_bootstrap, rate_interval)
from .tagged import TaggedConfig, TaggedProtector, centroid, hyperplanes
from .tagged_pipeline import audit_attacks
from .tagged_vault import TaggedVault
from .template_secret import EXTERNAL, PEPPER_ENV, load_template_pepper
from .workflow import dataset_names, ensure_model


FEATURE_NAMES = ["aligned_tag_equality", "tag_set_overlap", "tag_bit_agreement",
                 "byte_histogram_cosine", "bit_bias_similarity", "handle_equality", "nonce_equality"]
POPCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


@contextmanager
def experiment_secrets(ephemeral=False):
    """Temporary secrets exist only for an explicitly requested disposable run."""
    previous = os.environ.get(PEPPER_ENV)
    storage_previous = os.environ.get("CANCELABLE_SECRET_STORE_KEY")
    if ephemeral and previous is not None:
        raise ValueError("An external pepper is already set; omit --ephemeral-secret to use it.")
    try:
        if ephemeral:
            os.environ[PEPPER_ENV] = secrets.token_hex(32)
            if os.name != "nt" and storage_previous is None:
                from cryptography.fernet import Fernet
                os.environ["CANCELABLE_SECRET_STORE_KEY"] = Fernet.generate_key().decode()
        pepper = load_template_pepper()
        if os.name != "nt":
            from .secret_store import SecretStore
            SecretStore._fernet()  # Fail before training/artifacts without encrypted storage.
        yield pepper
    finally:
        if previous is None:
            os.environ.pop(PEPPER_ENV, None)
        else:
            os.environ[PEPPER_ENV] = previous
        if storage_previous is None:
            os.environ.pop("CANCELABLE_SECRET_STORE_KEY", None)
        else:
            os.environ["CANCELABLE_SECRET_STORE_KEY"] = storage_previous
        hyperplanes.cache_clear()
        key_material.cache_clear()


def validate_splits(metadata, identities, sample_count, enrollment_count):
    rows, subjects = {}, {}
    for name in ("train", "validation", "test"):
        values = np.asarray(metadata["splits"][name])
        if (values.ndim != 1 or values.dtype.kind not in "iu" or not len(values)
                or values.min() < 0 or values.max() >= sample_count or len(np.unique(values)) != len(values)):
            raise ValueError("Model splits must contain distinct valid sample rows.")
        rows[name], subjects[name] = values, set(identities[values].tolist())
        _, counts = np.unique(identities[values], return_counts=True)
        if counts.min() < 2*enrollment_count+1:
            raise ValueError("Every split needs two disjoint enrollment sets and an independent probe (2*enrollment_impressions+1 samples per finger).")
    if (subjects["train"] & subjects["validation"] or subjects["train"] & subjects["test"]
            or subjects["validation"] & subjects["test"]):
        raise ValueError("Training, validation and test finger identities overlap.")
    if len(np.unique(np.concatenate(list(rows.values())))) != sample_count:
        raise ValueError("Model splits must cover the input dataset exactly once.")
    if len(subjects["test"]) < 3:
        raise ValueError("Need at least three held-out test fingers.")
    return rows


def evaluate_protocol(model, config, x, y, seed, domain, model_id, pepper, trials=3, check_tags=False):
    """Same claimed keys for genuine/impostor probes; original baseline is paired."""
    protector = TaggedProtector(model, config, EXTERNAL, pepper)
    scores, original, floating, targets, claims, probes = [], [], [], [], [], []
    checked_genuine = checked_impostor = 0
    for trial in range(trials):
        for identity in np.unique(y):
            own = np.flatnonzero(y == identity)
            enrolled = own[:config.enrollment_impressions]
            if len(own) <= len(enrolled):
                raise ValueError("Enrollment and probe impressions must differ.")
            # Publicly reproducible SIMULATION keys; real issued templates below use secrets.token_bytes.
            prefix = f"four-property:{domain}:{trial}:{identity}"
            key, tag_key, nonce = [experiment_key(seed, prefix+suffix) for suffix in (":transform", ":tag", ":nonce")]
            context = {"application": "research-matching", "handle": hashlib.sha256(prefix.encode()).hexdigest(),
                       "version": 1, "model_sha256": model_id}
            center = centroid(x[enrolled])
            features = protector.features(np.vstack((center, x)), key)
            codes = protector.codes_from_features(features, key, nonce, context)
            values = np.mean(codes[1:] == codes[0], axis=1)
            query = np.setdiff1d(np.arange(len(x)), enrolled)
            scores.extend(values[query])
            original.extend((x @ center)[query])
            floating.extend((features[1:] @ features[0])[query])
            targets.extend((y[query] == identity).astype(int))
            claims.extend([int(identity)]*len(query))
            probes.extend(y[query])
            if check_tags:
                enrolled_tags = protector.tags_for_codes(codes[0], tag_key, nonce, context)
                genuine = query[y[query] == identity]
                impostor = query[y[query] != identity][:5]
                for row in np.r_[genuine, impostor]:
                    tags = protector.tags_for_codes(codes[row+1], tag_key, nonce, context)
                    if sum(a == b for a, b in zip(tags, enrolled_tags))/config.num_tags != values[row]:
                        raise RuntimeError("HMAC matching differs from sketch matching.")
                checked_genuine += len(genuine)
                checked_impostor += len(impostor)
    return {"protected": np.asarray(scores), "original": np.asarray(original), "float": np.asarray(floating),
            "targets": np.asarray(targets), "claims": np.asarray(claims), "probes": np.asarray(probes),
            "tag_checks": {"genuine": checked_genuine, "impostor": checked_impostor,
                           "scope": "All genuine probes and five impostor probes per claimed enrollment/trial; all other scores use equivalent code equality."}}


def _signature(record):
    raw = np.frombuffer(bytes.fromhex("".join(record["tags"])), dtype=np.uint8)
    hist = np.bincount(raw, minlength=256).astype(float)
    hist /= np.linalg.norm(hist)
    return {"record": record, "raw": raw, "tags": set(record["tags"]), "hist": hist,
            "bias": float(POPCOUNT[raw].mean()/8)}


def pair_features(left, right):
    """An attacker sees tags and public handles/nonces, not keys or embeddings."""
    a, b = left["record"], right["record"]
    return [sum(x == y for x, y in zip(a["tags"], b["tags"]))/len(a["tags"]),
            len(left["tags"] & right["tags"])/len(a["tags"]),
            1-float(POPCOUNT[np.bitwise_xor(left["raw"], right["raw"])].mean()/8),
            float(np.clip(left["hist"] @ right["hist"], 0, 1)),
            1-abs(left["bias"]-right["bias"]),
            float(a["context"]["handle"] == b["context"]["handle"]), float(a["nonce"] == b["nonce"])]


def linkage_samples(model, config, x, y, model_id, pepper, trials, export=None):
    protector = TaggedProtector(model, config, EXTERNAL, pepper)
    datasets = {name: {"features": [], "targets": [], "raw_control": []}
                for name in ("cross_application", "cross_renewal")}
    for _ in range(trials):
        banks, centers = [[], [], []], [[], [], []]
        subjects = np.unique(y)
        for identity in subjects:
            own = np.flatnonzero(y == identity)
            count = config.enrollment_impressions
            for bank, selected in enumerate((own[:count], own[-count:], own[count:2*count])):
                center = centroid(x[selected])
                context = {"application": "research-app-b" if bank == 1 else "research-app-a",
                           "handle": secrets.token_hex(16), "version": 2 if bank == 2 else 1,
                           "model_sha256": model_id}
                record = protector.protect(center, secrets.token_bytes(32), secrets.token_bytes(32),
                                           secrets.token_bytes(32), context)
                banks[bank].append(_signature(record))
                centers[bank].append(center)
                if export is not None:
                    # Random file names and handles; no source identity, row, key, timestamp, or common account ID.
                    write_json(Path(export)/context["application"]/f"{context['handle']}.json", record)
        for name, bank in (("cross_application", 1), ("cross_renewal", 2)):
            for i in range(len(subjects)):
                for j in range(len(subjects)):
                    datasets[name]["features"].append(pair_features(banks[0][i], banks[bank][j]))
                    datasets[name]["targets"].append(int(i == j))
                    datasets[name]["raw_control"].append(float(np.clip((centers[0][i] @ centers[bank][j]+1)/2, 0, 1)))
    return {name: {field: np.asarray(values) for field, values in sample.items()}
            for name, sample in datasets.items()}


def evaluate_linkage(model, config, x, y, splits, model_id, pepper, trials, output):
    print("  Testing cross-application and cross-renewal linkage on disjoint fingers", flush=True)
    banks = {}
    for split in ("train", "validation", "test"):
        rows = splits[split]
        banks[split] = linkage_samples(model, config, x[rows], y[rows], model_id, pepper, trials,
                                       Path(output)/"public-templates" if split == "test" else None)
    report = {"scope": "Template-only attackers; no external pepper, matcher/tagger oracle, shared account ID, timing or capture metadata.",
              "general_unlinkability_proven": False, "feature_names": FEATURE_NAMES,
              "trials": trials, "independent_test_fingers": len(np.unique(y[splits["test"]])),
              "reference": "https://arxiv.org/abs/2311.04633",
              "estimator": "Fixed 32-bin histogram D_sys with omega=1; finite-sample bias and attack-family limitations apply."}
    arrays = {}
    for relation in ("cross_application", "cross_renewal"):
        train, val, test = [banks[s][relation] for s in ("train", "validation", "test")]
        attacker = fit_linkage_attacker(train["features"], train["targets"])
        validation = {name: val["features"][:, col] for col, name in enumerate(FEATURE_NAMES)}
        testing = {name: test["features"][:, col] for col, name in enumerate(FEATURE_NAMES)}
        validation["learned_logistic"] = linkage_predictions(attacker, val["features"])
        testing["learned_logistic"] = linkage_predictions(attacker, test["features"])
        oriented, validation_metrics = {}, {}
        for name, scores in validation.items():
            labels = val["targets"].astype(bool)
            metric = linkability(scores[labels], scores[~labels])
            reverse = metric["roc_auc"] < 0.5
            oriented[name] = reverse
            validation_metrics[name] = metric["orientation_free_auc"]
        selected = max(validation_metrics, key=validation_metrics.get)
        metrics = {}
        labels = test["targets"].astype(bool)
        for name, scores in testing.items():
            if oriented[name]:
                scores = 1-scores
            metrics[name] = linkability(scores[labels], scores[~labels])
            arrays[f"{relation}_{name}"] = scores
        raw = test["raw_control"]
        arrays[f"{relation}_targets"] = test["targets"]
        report[relation] = {"attacks": metrics, "attacker": attacker,
                            "selected_attack": selected, "selection_source": "validation identities only",
                            "validation_auc": validation_metrics, "reversed_using_validation": oriented,
                            "selected_test": metrics[selected],
                            "unprotected_positive_control": linkability(raw[labels], raw[~labels])}
    np.savez_compressed(Path(output)/"linkage-scores.npz", **arrays)
    return report


def evaluate_lifecycle(model_path, policy_path, x, y, output):
    """Exercise actual encrypted vaults for every test finger; revoke all examples."""
    vaults = [TaggedVault(Path(output)/"private-lifecycle"/f"app-{i}", model_path, policy_path,
                         application=f"research-app-{i}") for i in range(2)]
    outcomes = []
    for index, identity in enumerate(np.unique(y)):
        own = np.flatnonzero(y == identity)
        count = vaults[0].config.enrollment_impressions
        if len(own) < 2*count+1:
            raise ValueError("Lifecycle checks need disjoint original/renewed enrollments and an independent probe.")
        enrollment, fresh = x[own[:count]], x[own[count:2*count]]
        probe = x[own[2*count]]
        subjects = [secrets.token_hex(16), secrets.token_hex(16)]
        a, b = vaults
        sa, sb = subjects
        try:
            first = a.enroll(sa, enrollment)
            b.enroll(sb, enrollment)
            before = a.verify(sa, probe)
            response = a.make_response(sa, probe, a.issue_challenge(sa))
            a.verify_response(sa, response)
            replay = a.verify_response(sa, response)
            pending = a.make_response(sa, probe, a.issue_challenge(sa))
            old_key = a.active(sa)["key_id"]
            renewed = a.rotate(sa, fresh)
            stale = a.verify_response(sa, pending)
            old_version = a.verify(sa, probe, version=first["version"])
            after = a.verify(sa, probe)
            bare = a.verify_protected(sa, renewed["protected_template"])
            transplanted = b.verify_response(sb, pending)
            other_active = b.active(sb) is not None
            removed = old_key not in a.transform_store.load() and old_key not in a.tag_store.load()
            old, new = first["protected_template"], renewed["protected_template"]
            a.revoke(sa)
            revoked = a.verify(sa, probe)
            checks = {"replay_rejected": not replay["accepted"], "stale_response_rejected": not stale["accepted"],
                      "old_version_rejected": not old_version["accepted"], "old_keys_removed": removed,
                      "nonce_changed": old["nonce"] != new["nonce"],
                      "handle_changed": old["context"]["handle"] != new["context"]["handle"],
                      "tags_changed": old["tags"] != new["tags"],
                      "bare_template_rejected": not bare["accepted"], "cross_app_response_rejected": not transplanted["accepted"],
                      "other_application_still_active": other_active, "revoked_enrollment_rejected": not revoked["accepted"]}
            outcomes.append({"target_index": index, "operational_checks": checks,
                             "genuine_before": before["accepted"], "genuine_after": after["accepted"]})
        finally:
            for vault, subject in zip(vaults, subjects):
                if vault.active(subject) is not None:
                    vault.revoke(subject)
    return {"tested_identities": len(outcomes), "applications": 2,
            "all_operational_checks_passed": all(all(r["operational_checks"].values()) for r in outcomes),
            "outcomes": outcomes, "active_examples_retained": False,
            "renewal_uses_fresh_impressions": True, "renewal_probe_overlap": False,
            "scope": "Local single-writer vault; genuine acceptance is a separate statistical performance result."}


def _requirements(performance, linkage, lifecycle, attacks, max_eer_increase, max_tar_drop, max_linkage_auc):
    intervals = performance["uncertainty"]["intervals"]
    point = performance["eer_increase"] <= max_eer_increase and performance["tar_drop"] <= max_tar_drop
    supported = point and intervals["eer_increase"][1] <= max_eer_increase and intervals["tar_drop"][1] <= max_tar_drop
    linked = any(linkage[r]["selected_test"]["roc_auc"] > max_linkage_auc for r in ("cross_application", "cross_renewal"))
    local = attacks["both_keys_compromised"]["block_enumeration_recovery_rate"]
    full = attacks["all_secrets_compromised"]["success_rate"]
    return {"non_invertibility": {"status": "conditional", "fully_irreversible": False,
                    "local_seed_enumeration_recovery_rate": local, "full_secret_substitute_success_rate": full,
                    "condition": "External 256-bit pepper remains protected; HMAC/KDF assumptions, no tagging oracle or process compromise.",
                    "physical_fingerprint_reconstruction": "not evaluated; raw images and extractor are unavailable"},
            "revocability": {"status": "demonstrated" if lifecycle["all_operational_checks_passed"] else "failed",
                              "operational_checks_passed": lifecycle["all_operational_checks_passed"]},
            "unlinkability": {"status": "linkage_detected" if linked else "no_linkage_detected_by_selected_attacks",
                              "maximum_selected_attack_auc": max_linkage_auc, "general_unlinkability_proven": False,
                              "condition": "Independent enrollment keys, nonces and handles; template-only threat model."},
            "performance": {"status": "supported_within_tolerance" if supported else ("point_estimate_within_tolerance" if point else "outside_tolerance"),
                            "point_estimate_meets_tolerance": point, "intervals_meet_tolerance": supported,
                            "maximum_absolute_eer_increase": max_eer_increase, "maximum_absolute_tar_drop": max_tar_drop},
            "all_four_unconditionally_established": False}


def run_dataset(manifest, model_path, output, pepper, target_far=0.01, enrollment_impressions=3,
                trials=3, unlink_trials=3, bootstrap=200, attack_iterations=150, attack_targets=0,
                attack_restarts=3, max_eer_increase=0.01, max_tar_drop=0.05, max_linkage_auc=0.6):
    output = Path(output)
    model, metadata = load_model(model_path)
    x, y, entry = load_dataset(manifest, metadata["dataset"])
    check_provenance(metadata, entry)
    splits = validate_splits(metadata, y, len(x), enrollment_impressions)
    model_id, seed = digest_file(model_path), model.config.seed
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    candidates = []
    for source in ("embedding", "projection", "diffusion"):
        for blocks, width in ((256, 4), (256, 8), (512, 2), (1024, 1)):
            config = TaggedConfig(blocks, width, enrollment_impressions, source)
            val = splits["validation"]
            sample = evaluate_protocol(model, config, x[val], y[val], seed, "selection", model_id, pepper, trials=2)
            theta = calibrate(sample["protected"], sample["targets"], target_far)
            candidates.append({"config": asdict(config), "validation": describe(sample["protected"], sample["targets"], theta)})
    selected = min(candidates, key=lambda row: (row["validation"]["frr"], row["validation"]["eer"], row["config"]["blocks"]))
    config = TaggedConfig(**selected["config"])
    print(f"  Selected on validation: {asdict(config)}", flush=True)
    samples = {}
    for split in ("validation", "test"):
        rows = splits[split]
        samples[split] = evaluate_protocol(model, config, x[rows], y[rows], seed, split, model_id, pepper, trials, check_tags=True)
    val, test = samples["validation"], samples["test"]
    theta = calibrate(val["protected"], val["targets"], target_far)
    raw_theta = calibrate(val["original"], val["targets"], target_far)
    protected = describe(test["protected"], test["targets"], theta)
    original = describe(test["original"], test["targets"], raw_theta)
    protector = TaggedProtector(model, config, EXTERNAL, pepper)
    policy = {"scheme": protector.scheme, "model_sha256": model_id, "config": asdict(config), "threshold": theta,
              "target_far": target_far, "calibration_source": "validation fingers only",
              "security_model": protector.security_model, "protection": protector.protection_metadata}
    write_json(output/"policy.json", policy)
    performance = {"protected": protected, "original_embedding_baseline": original,
                   "transformed_float_baseline": describe(test["float"], test["targets"], calibrate(val["float"], val["targets"], target_far)),
                   "eer_increase": protected["eer"]-original["eer"], "tar_drop": original["tar"]-protected["tar"],
                   "target_validation_far": target_far, "validation": describe(val["protected"], val["targets"], theta),
                   "tag_checks": test["tag_checks"],
                   "uncertainty": paired_bootstrap(test["protected"], test["original"], test["targets"], test["claims"], test["probes"],
                                                    theta, raw_theta, bootstrap, seed),
                   "operating_points": []}
    for far in (0.001, 0.01, 0.05):
        performance["operating_points"].append({"target_validation_far": far,
                "protected_test": describe(test["protected"], test["targets"], calibrate(val["protected"], val["targets"], far)),
                "original_test": describe(test["original"], test["targets"], calibrate(val["original"], val["targets"], far))})
    np.savez_compressed(output/"recognition-scores.npz", **{f"{split}_{k}": v for split, data in samples.items()
                                                         for k, v in data.items() if isinstance(v, np.ndarray)})
    write_json(output/"performance.json", performance)
    linkage = evaluate_linkage(model, config, x, y, splits, model_id, pepper, unlink_trials, output)
    write_json(output/"unlinkability.json", linkage)
    print("  Testing revocation and fresh-impression renewal for every test identity", flush=True)
    rows = splits["test"]
    lifecycle = evaluate_lifecycle(model_path, output/"policy.json", x[rows], y[rows], output)
    write_json(output/"revocability.json", lifecycle)
    print("  Auditing withheld-secret enumeration and full-secret adaptive inversion", flush=True)
    attacks = audit_attacks(model, config, x[rows], y[rows], seed, model_id, theta, attack_iterations,
                           EXTERNAL, pepper, attack_targets, attack_restarts)
    compromised = attacks["all_secrets_compromised"]
    successes = sum(r["protected_match_success"] for r in compromised["outcomes"])
    compromised["success_rate_95pct_wilson"] = rate_interval(successes, compromised["targets"])
    compromised["interpretation"] = "Accepted substitute embedding; neither exact original recovery nor physical fingerprint reconstruction."
    for outcome in compromised["outcomes"]:
        outcome["accepted_by_original_cosine_threshold"] = outcome["original_centroid_cosine"] >= raw_theta
    attacks["physical_fingerprint_reconstruction"] = "not evaluated: no raw images, decoder or original extractor"
    write_json(output/"non-invertibility.json", attacks)
    requirements = _requirements(performance, linkage, lifecycle, attacks, max_eer_increase, max_tar_drop, max_linkage_auc)
    report = {"schema_version": 1, "dataset": metadata["dataset"], "requirements": requirements,
              "model_path": str(Path(model_path).resolve()), "policy": "policy.json", "config": asdict(config),
              "performance": performance, "unlinkability": linkage, "revocability": lifecycle, "non_invertibility": attacks,
              "validation_candidates": candidates, "label_specification": entry["labels"],
              "provenance": {"model_sha256": model_id, "dataset_sha256": entry["actual_sha256"], "labels_sha256": entry["labels_sha256"],
                             "source_sha256": {name: digest_file(Path(__file__).parent/name) for name in
                                               ("research.py", "research_metrics.py", "tagged.py", "tagged_pipeline.py", "tagged_vault.py")}},
              "protocol": {"splits": {s: {"impressions": len(rows), "fingers": len(np.unique(y[rows]))} for s, rows in splits.items()},
                           "recognition_key_trials": trials, "enrollment_probe_overlap": False,
                           "selection_and_thresholds": "validation identities only", "linkage_attacker_fit": "training identities only",
                           "matching_simulation_keys": "Public seed-derived experiment keys; never used for issued/public templates.",
                           "issued_template_keys": "CSPRNG, independent per application/enrollment/version"},
              "limitations": ["Conditional external-secret protection, not unconditional non-invertibility or standards certification.",
                              "Only the listed linkage and inversion attack families/budgets were measured.",
                              "No raw-image reconstruction experiment or trusted capture/liveness service.",
                              "Verify identity labels and original extractor provenance before publication.",
                              "Finite test fingers and correlated impressions; confidence intervals are conditional on this experiment.",
                              "Research diagnostics contain labels/scores; restrict them separately from public template exports.",
                              "Python memory is not securely erased; local vaults are single-writer demonstrations."],
              "seconds": time.perf_counter()-started, "publication_ready": False}
    write_json(output/"research.json", report)
    write_report(output, report)
    plot_research(output, samples, linkage)
    return report


def write_report(output, report):
    p, req = report["performance"], report["requirements"]
    lines = [f"# Four-property research: {report['dataset']}", "",
             "This is an evaluated research implementation, not certification or a proof that all four properties hold unconditionally.", "",
             "| Property | Finding |", "|---|---|"]
    for name in ("non_invertibility", "revocability", "unlinkability", "performance"):
        lines.append(f"| {name.replace('_', ' ')} | {req[name]['status']} |")
    lines.extend(["", "## Recognition", "", "Thresholds and settings selected on disjoint validation fingers.", "",
                  "| Method | Test EER | Test FAR | Test TAR |", "|---|---:|---:|---:|",
                  *[f"| {name} | {p[key]['eer']:.2%} | {p[key]['far']:.2%} | {p[key]['tar']:.2%} |"
                    for name, key in (("Original embedding", "original_embedding_baseline"), ("Protected template", "protected"))],
                  "", f"EER change: {p['eer_increase']:+.2%}; TAR drop: {p['tar_drop']:+.2%} (absolute percentage-point differences).",
                  f"95% paired identity-bootstrap EER-change interval: {p['uncertainty']['intervals']['eer_increase']}.", "",
                  "## Non-invertibility", "", req["non_invertibility"]["condition"],
                  f"Withheld-pepper local-seed enumeration recovery: {req['non_invertibility']['local_seed_enumeration_recovery_rate']:.2%}.",
                  f"Full-secret accepted-substitute success: {req['non_invertibility']['full_secret_substitute_success_rate']:.2%}.",
                  "Substitute acceptance is not exact biometric recovery. Physical fingerprint reconstruction was not evaluated.", "",
                  "## Unlinkability", "", "Attacker fitted on training fingers; attack family/orientation selected on validation fingers; reported here on test fingers.", "",
                  "| Relationship | Selected attack | Test AUC | D_sys |", "|---|---|---:|---:|"])
    for relation in ("cross_application", "cross_renewal"):
        link = report["unlinkability"][relation]
        lines.append(f"| {relation} | {link['selected_attack']} | {link['selected_test']['roc_auc']:.3f} | {link['selected_test']['d_sys']:.3f} |")
    lines.extend(["", "AUC near 0.5 and D_sys near 0 indicate weak linkage for the tested attacker only. These are finite estimates, not general unlinkability proofs.",
                  "", "## Revocability", "",
                  f"Actual encrypted-vault checks passed: {report['revocability']['all_operational_checks_passed']}; every held-out finger was tested in two applications.",
                  "Fresh impressions are used for renewal; old keys are removed; stale/replayed/cross-application responses and revoked versions are rejected.",
                  "All demonstration enrollments are revoked at the end. Public template exports contain no source identity or embedding.",
                  "", "## Limits", "", *[f"- {line}" for line in report["limitations"]], "",
                  "See performance.json, unlinkability.json, revocability.json, non-invertibility.json, research.json and the score archives for the measurements.",
                  "", "Method references: [ISO/IEC 24745:2022](https://committee.iso.org/standard/75302.html?browse=tc), "
                  "[ISO/IEC 30136:2018](https://committee.iso.org/standard/53256.html?browse=tc), "
                  "[Gomez-Barrero et al., unlinkability framework](https://arxiv.org/abs/2311.04633).", ""])
    (Path(output)/"report.md").write_text("\n".join(lines), encoding="utf-8")


def plot_research(output, samples, linkage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    test = samples["test"]
    for source, label in (("original", "Original embedding"), ("protected", "Protected template")):
        _, far, tar = roc(test[source], test["targets"])
        axes[0].plot(far, tar, label=label)
    axes[0].set(xlabel="False acceptance rate", ylabel="True acceptance rate", title="Held-out recognition", xlim=(0, 0.2), ylim=(0, 1))
    axes[0].legend()
    for ax, relation in zip(axes[1:], ("cross_application", "cross_renewal")):
        result = linkage[relation]
        selected = result["selected_test"]
        edges = np.asarray(selected["bin_edges"])
        ax.step(edges[:-1], selected["mated_mass"], where="post", label="Same finger")
        ax.step(edges[:-1], selected["nonmated_mass"], where="post", label="Different finger")
        ax.set(xlabel="Validation-selected attack score", ylabel="Probability mass", title=f"{relation.replace('_', ' ')}: AUC={selected['roc_auc']:.3f}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(Path(output)/"research.png", dpi=160)
    plt.close(fig)


def run_research(manifest="datasets.json", dataset=None, output="runs-research", models_root="runs",
                 model_path=None, data_dir="data", ephemeral_secret=False, epochs=30, steps=25,
                 projection_dim=128, seed=42, batch_subjects=12, learning_rate=0.001, device="cpu",
                 key_mixing=True, retrain=False, **settings):
    if not 0 < settings.get("target_far", 0.01) < 1:
        raise ValueError("Research target FAR must be strictly between zero and one.")
    for field, minimum in (("trials", 1), ("unlink_trials", 1), ("bootstrap", 20), ("enrollment_impressions", 1),
                           ("attack_iterations", 1), ("attack_targets", 0), ("attack_restarts", 1)):
        if settings.get(field, minimum) < minimum:
            raise ValueError(f"Invalid research setting: {field}.")
    for field in ("max_eer_increase", "max_tar_drop"):
        if not 0 <= settings.get(field, 0.01) <= 1:
            raise ValueError(f"{field} must be in [0,1].")
    if not 0.5 <= settings.get("max_linkage_auc", 0.6) <= 1:
        raise ValueError("Maximum linkage AUC must be in [0.5,1].")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Research output must be new or empty; choose a new --output directory.")
    if model_path and retrain:
        raise ValueError("--model cannot be combined with --retrain.")
    with experiment_secrets(ephemeral_secret) as pepper:
        names = dataset_names(manifest, dataset, data_dir)
        if model_path:
            _, meta = load_model(model_path)
            if meta["dataset"] not in names:
                raise ValueError("Explicit model does not belong to the selected dataset.")
            names = [meta["dataset"]]
        reports = []
        for name in names:
            print(f"{name}: four-property research workflow", flush=True)
            model = Path(model_path) if model_path else ensure_model(
                manifest, name, models_root, epochs, steps, projection_dim, seed, batch_subjects,
                learning_rate, device, key_mixing, retrain)
            report = run_dataset(manifest, model, output/name, pepper, **settings)
            report["secret_lifecycle"] = {"ephemeral": ephemeral_secret, "persisted": False,
                                           "all_demonstration_enrollments_revoked": True,
                                           "policy_reusable_for_new_enrollment": not ephemeral_secret}
            write_json(output/name/"research.json", report)
            reports.append({"dataset": name, "requirements": report["requirements"],
                            "protected_eer": report["performance"]["protected"]["eer"],
                            "original_eer": report["performance"]["original_embedding_baseline"]["eer"],
                            "report": str((output/name/"report.md").resolve())})
        write_json(output/"summary.json", reports)
        lines = ["# Cancelable fingerprint research pipeline", "",
                 "All four properties are evaluated separately. External-secret privacy is conditional; no unconditional four-property guarantee or ISO certification is claimed.", "",
                 "| Dataset | Original EER | Protected EER | Revocability | Performance finding |", "|---|---:|---:|---|---|"]
        for result in reports:
            lines.append(f"| {result['dataset']} | {result['original_eer']:.2%} | {result['protected_eer']:.2%} | {result['requirements']['revocability']['status']} | {result['requirements']['performance']['status']} |")
        lines.extend(["", "Disposable secret: " + str(ephemeral_secret) + ". All demonstration enrollments are revoked; no secret is stored in these artifacts.",
                      "Each dataset directory contains the full property reports, score archives, public templates, policy and research.png.", ""])
        (output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    return reports
