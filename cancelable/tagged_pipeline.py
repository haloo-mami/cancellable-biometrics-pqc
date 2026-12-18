from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .tagged import canonical
from .data import load_dataset, digest_file, write_json, normalize
from .metrics import calibrate, describe
from .model import load_model
from .pipeline import check_provenance, experiment_key
from .tagged import TaggedConfig, TaggedProtector, centroid
from .tagged_vault import TaggedVault
from .template_secret import LOCAL, EXTERNAL, load_template_pepper, policy_protection


def collect_scores(model, config, embeddings, identities, seed, domain, model_id, trials=2, check_tags=False,
                   protection=LOCAL, pepper=None):
    protector = TaggedProtector(model, config, protection, pepper)
    scores, targets, float_scores, original_scores = [], [], [], []
    for trial in range(trials):
        for identity in np.unique(identities):
            own = np.flatnonzero(identities == identity)
            count = config.enrollment_impressions
            if len(own) <= count:
                raise ValueError("Each finger needs enrollment impressions plus at least one independent query impression.")
            key = experiment_key(seed, f"tagged:{domain}:key:{trial}:{identity}")
            nonce = experiment_key(seed, f"tagged:{domain}:nonce:{trial}:{identity}")
            context = {"application": "tagged-evaluation", "handle": str(int(identity)), "version": 1, "model_sha256": model_id}
            center = centroid(embeddings[own[:count]])
            samples = np.vstack((center, embeddings))
            features = protector.features(samples, key)
            codes = protector.codes_from_features(features, key, nonce, context)
            if config.sector_size > 1:
                sector_codes = protector.sector_fold(codes)
                values = np.mean(sector_codes[1:] == sector_codes[0], axis=1)
            else:
                values = np.mean(codes[1:] == codes[0], axis=1)
            query_rows = np.setdiff1d(np.arange(len(embeddings)), own[:count])
            scores.extend(values[query_rows])
            targets.extend((identities[query_rows] == identity).astype(int))
            float_scores.extend((features[1:] @ features[0])[query_rows])
            original_scores.extend((embeddings @ center)[query_rows])
            if check_tags:
                tag_key = experiment_key(seed, f"tagged:{domain}:tag-key:{trial}:{identity}")
                if config.sector_size > 1:
                    enrolled_sc = protector.sector_fold(codes[0:1])[0]
                    enrolled_tags = protector.tags_for_sector_codes(enrolled_sc, tag_key, nonce, context)
                else:
                    enrolled_tags = protector.tags_for_codes(codes[0], tag_key, nonce, context)
                for row in query_rows[:3]:
                    if config.sector_size > 1:
                        query_sc = protector.sector_fold(codes[row+1:row+2])[0]
                        query_tags = protector.tags_for_sector_codes(query_sc, tag_key, nonce, context)
                    else:
                        query_tags = protector.tags_for_codes(codes[row+1], tag_key, nonce, context)
                    tag_score = sum(a == b for a, b in zip(query_tags, enrolled_tags)) / config.num_tags
                    if tag_score != values[row]:
                        raise RuntimeError("Tag scores and discrete-sketch scores disagree.")
    return np.array(scores), np.array(targets), np.array(float_scores), np.array(original_scores)


def sector_parity_loss(logits, sector_codes, config, temperature=2.0):
    """Smooth XOR parity objective, requiring only recovered sector codes.

    A hard bit is 1 when its logit is nonnegative. Its (-1)**bit sign is
    approximated by -tanh(temperature*logit); products implement XOR parity.
    This avoids assuming that an attacker must recover individual blocks.
    """
    signed_bits = -torch.tanh(temperature * logits).reshape(
        len(logits), config.num_tags, config.sector_size, config.bits_per_block)
    parity = signed_bits.prod(dim=2)
    bits = ((np.asarray(sector_codes)[:, None] >> np.arange(config.bits_per_block)) & 1)
    target = torch.as_tensor(1 - 2*bits.astype(np.float32), device=logits.device)
    return -torch.log(((1 + parity*target)/2).clamp(min=1e-6)).mean()


def attack_both_keys(model, config, enrollment, transform_key, tag_key, nonce, context, threshold, iterations=150,
                     protection=LOCAL, pepper=None, restarts=3, attack_seed=811):
    if iterations < 1 or restarts < 1:
        raise ValueError("Attack iterations and restarts must be positive.")
    protector = TaggedProtector(model, config, protection, pepper)
    center = centroid(enrollment)
    target = protector.protect(center, transform_key, tag_key, nonce, context)
    # This is deliberately a FULL-secret-compromise test in external-pepper mode.
    effective_key = protector.effective_tag_key(tag_key, nonce, context)
    recovered = protector.recover_codes_with_tag_key(target, effective_key)

    bits = ((recovered[:, None] >> np.arange(config.bits_per_block)) & 1).reshape(-1)
    signs = torch.from_numpy((2*bits.astype(np.float32)-1)).reshape(1, -1)
    matrix = torch.from_numpy(protector.planes(transform_key, nonce, context))
    generator = torch.Generator().manual_seed(attack_seed)
    best_score, best_cosine, random_score = -1.0, 0.0, 0.0
    for restart in range(restarts):
        candidate = F.normalize(torch.randn(1, model.config.input_dim, generator=generator), dim=-1).requires_grad_()
        optimizer = torch.optim.Adam([candidate], lr=0.03)
        for step in range(iterations+1):
            recovered_emb = candidate.detach().numpy()[0]
            query = protector.protect(recovered_emb, transform_key, tag_key, nonce, context)
            score = protector.score(query, target)
            if restart == 0 and step == 0:
                random_score = score
            if score > best_score:
                best_score, best_cosine = score, float(recovered_emb @ center)
            if step == iterations:
                break
            optimizer.zero_grad(set_to_none=True)
            if config.feature_source == "diffusion":
                features = model(candidate, [transform_key])
            elif config.feature_source == "embedding":
                features = F.normalize(candidate, dim=-1)
            else:
                features = model.project(candidate)
            logits = features @ matrix * np.sqrt(matrix.shape[0])
            if config.sector_size > 1:
                loss = sector_parity_loss(logits, recovered, config, temperature=1 + 4*step/iterations)
            else:
                loss = F.softplus(-5*signs*logits).mean()
            # Only the attack input gets gradients; model parameters are untouched.
            candidate.grad, = torch.autograd.grad(loss, candidate)
            optimizer.step()
            with torch.no_grad():
                candidate.copy_(F.normalize(candidate, dim=-1))
    return {"protected_match_success": best_score >= threshold, "score": best_score,
            "original_centroid_cosine": best_cosine, "random_baseline_score": random_score,
            "block_codes_recovered": config.sector_size == 1,
            "sector_codes_recovered": config.sector_size > 1,
            "sector_size": config.sector_size,
            "combinations_per_sector": 2**(config.bits_per_block*(config.sector_size-1)),
            "attack": "sector-parity-gradient" if config.sector_size > 1 else "block-sign-gradient",
            "hmac_enumerations": config.num_tags*2**config.bits_per_block,
            "iterations": iterations, "restarts": restarts, "attack_seed": attack_seed,
            "optimization_steps": iterations*restarts,
            "candidate_evaluations": (iterations+1)*restarts}


def audit_attacks(model, config, embeddings, identities, seed, model_id, threshold, iterations,
                  protection=LOCAL, pepper=None, max_targets=5, restarts=3):
    if iterations < 1 or restarts < 1 or max_targets < 0:
        raise ValueError("Use positive attack iterations/restarts and nonnegative attack targets (zero means all).")
    outcomes, linkage, local_key_enumerations = [], [], []
    protector = TaggedProtector(model, config, protection, pepper)
    subjects = np.unique(identities)
    selected = subjects[:max_targets] if max_targets else subjects
    if not len(selected):
        raise ValueError("Attack audit needs at least one target.")
    for identity in selected:
        rows = np.flatnonzero(identities == identity)[:config.enrollment_impressions]
        key = experiment_key(seed, f"tagged:attack:key:{identity}")
        tag_key = experiment_key(seed, f"tagged:attack:tag-key:{identity}")
        nonce = experiment_key(seed, f"tagged:attack:nonce:{identity}")
        context = {"application": "tagged-attack", "handle": str(int(identity)), "version": 1, "model_sha256": model_id}
        outcomes.append({"finger": int(identity), **attack_both_keys(model, config, embeddings[rows], key, tag_key, nonce, context, threshold, iterations,
                                                                     protection, protector.pepper, restarts,
                                                                     attack_seed=seed+811+int(identity))})
        center = centroid(embeddings[rows])
        original = protector.protect(center, key, tag_key, nonce, context)
        if protection == EXTERNAL:
            try:
                protector.recover_codes_with_tag_key(original, tag_key)
            except ValueError as exc:
                if str(exc) != "Tag key does not decode this protected template.":
                    raise
                decoded = False
            else:
                decoded = True
            local_key_enumerations.append({"finger": int(identity), "block_codes_recovered": decoded,
                                           "hmac_enumerations": config.num_tags*2**config.bits_per_block})
        renewed = protector.protect(center, experiment_key(seed, f"tagged:renew:key:{identity}"),
                                    experiment_key(seed, f"tagged:renew:tag:{identity}"),
                                    experiment_key(seed, f"tagged:renew:nonce:{identity}"), dict(context, version=2))
        linkage.append(len(set(original["tags"]) & set(renewed["tags"])))
    both_keys_warning = "Full-secret compromise permits code enumeration and adaptive pre-image search, including sector parity optimization. Finite failures do not prove irreversibility."
    result = {"database_only": {"result": "No exposed float vector or discrete block values; privacy relies on secret HMAC tag keys.",
                               "success_rate": None, "reason": "Not a measured cryptanalytic success-rate claim."},
            "transform_key_stolen_tag_key_secret": {"result": "Known transformation does not provide the HMAC evaluation key.",
                                                    "success_rate": None, "assumption": "Tagger key and process remain uncompromised."},
            "both_keys_compromised": {"targets": len(outcomes),
                                      "success_rate": float(np.mean([r["protected_match_success"] for r in outcomes])), "outcomes": outcomes,
                                      "warning": both_keys_warning},
            "renewed_records_shared_tag_counts": linkage,
            "irreversible": False,
            "security_assurance": protector.security_assurance,
            "sampling": {"available_identities": len(subjects), "tested_identities": len(selected),
                         "selection": "all" if not max_targets else "first sorted identities",
                         "iterations_per_restart": iterations, "restarts": restarts},
            "unlinkability_scope": "Independent keys, nonces, and application-specific handles; tag-equality test only. Not a general statistical proof."}
    if config.sector_size > 1:
        result["sector_size"] = config.sector_size
        result["all_secrets_compromised"] = result["both_keys_compromised"]
    if protection == EXTERNAL:
        result["all_secrets_compromised"] = result["both_keys_compromised"]
        result["all_secrets_compromised"]["warning"] = "The external pepper is included in this compromise test; template-theft protection does not survive theft of every secret."
        result["both_keys_compromised"] = {
            "targets": len(local_key_enumerations), "success_rate": None,
            "outcomes": local_key_enumerations,
            "result": "Enumeration with the stolen local tag seed was tested; adaptive pre-image success is not measured without decoded blocks.",
            "block_enumeration_recovery_rate": float(np.mean([r["block_codes_recovered"] for r in local_key_enumerations])),
            "assumption": "External template pepper remains secret and no tagger oracle is available."}
        result["database_only"]["result"] = "Exported tags require the external template pepper to evaluate guesses; no pepper is stored in the database or vault."
        result["protection"] = protector.protection_metadata
    return result


def attack_report_text(attacks):
    if not attacks:
        return "Attack audit was not run during this evaluation."
    if "block_enumeration_recovery_rate" in attacks["both_keys_compromised"]:
        local = attacks["both_keys_compromised"]
        complete = attacks["all_secrets_compromised"]
        return (f"Local-key block enumeration recovery: {local['block_enumeration_recovery_rate']:.2%} across {local['targets']} targets with the external pepper withheld. "
                f"Full-secret-compromise adaptive attack success: {complete['success_rate']:.2%}. "
                "Enumeration failure is a test of this attack, not a general irreversibility proof.")
    complete = attacks["both_keys_compromised"]
    return (f"Both-keys-compromised adaptive attack success: {complete['success_rate']:.2%} across {complete['targets']} targets. "
            "Sector parity is attacked directly when folding is enabled; finite attack results are not an irreversibility proof.")


def lifecycle_demo(manifest, model_path, policy_path, output):
    model, metadata = load_model(model_path)
    x, y, _ = load_dataset(manifest, metadata["dataset"])
    test = np.asarray(metadata["splits"]["test"])
    identity = y[test[0]]
    own = test[y[test] == identity]
    other = test[y[test] != identity][0]
    vault = TaggedVault(Path(output)/"vault", model_path, policy_path)
    subject = f"finger-{identity}"
    if vault.active(subject):
        vault.revoke(subject)
    count = vault.config.enrollment_impressions
    enrollment = x[own[:count]]
    original = vault.enroll(subject, enrollment)
    write_json(Path(output)/f"protected_template_v{original['version']}.json", original["protected_template"])
    challenge = vault.issue_challenge(subject)
    response = vault.make_response(subject, x[own[count]], challenge)
    genuine = vault.verify_response(subject, response)
    replay = vault.verify_response(subject, response)
    pending = vault.make_response(subject, x[own[count]], vault.issue_challenge(subject))
    impostor = vault.verify(subject, x[other])
    renewed = vault.rotate(subject, enrollment)
    stale = vault.verify_response(subject, pending)
    raw_replay = vault.verify_protected(subject, original["protected_template"])
    after = vault.verify(subject, x[own[count]])
    write_json(Path(output)/"protected_template.json", renewed["protected_template"])
    # A separate enrollment exercises final revocation; the example subject remains active.
    revocation_subject = subject+"-revocation-check"
    if vault.active(revocation_subject):
        vault.revoke(revocation_subject)
    vault.enroll(revocation_subject, enrollment)
    vault.revoke(revocation_subject)
    report = {"subject": subject, "enrollment_rows": own[:count].tolist(), "query_row": int(own[count]),
              "impostor_row": int(other), "genuine_before_rotation": genuine, "impostor": impostor,
              "query_response_replay": replay, "old_version_query_after_rotation": stale,
              "stolen_template_replay": raw_replay, "genuine_after_rotation": after,
              "after_revocation": vault.verify(revocation_subject, x[own[count]]),
              "active_version": renewed["version"], "vault": str((Path(output)/"vault").resolve())}
    write_json(Path(output)/"lifecycle.json", report)
    return report


def run_tagged(manifest, model_path, output, target_far=None, attack_iterations=150,
               policy_path=None, run_audit=True, create_examples=True, protection=LOCAL,
               sector_size=1, attack_targets=5, attack_restarts=3):
    if attack_iterations < 1:
        raise ValueError("Attack iterations must be positive.")
    output = Path(output)
    if policy_path and not create_examples and output.resolve() == Path(policy_path).resolve().parent:
        raise ValueError("Evaluation output must differ from the active policy directory.")
    existing = json.loads(Path(policy_path).read_text(encoding="utf-8")) if policy_path else None
    if existing:
        protection, pepper = policy_protection(existing)
        # Recover sector_size from existing policy config.
        sector_size = existing.get("config", {}).get("sector_size", 1)
    else:
        pepper = load_template_pepper() if protection == EXTERNAL else None
    # Check output reuse before replacing a policy or changing its example vault.
    saved_policy = output/"policy.json"
    if create_examples and saved_policy.exists():
        saved_mode, saved_pepper = policy_protection(json.loads(saved_policy.read_text(encoding="utf-8")))
        if saved_mode != protection or saved_pepper != pepper:
            raise ValueError("Output protection mode or external pepper differs; use a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    model, metadata = load_model(model_path)
    x, y, entry = load_dataset(manifest, metadata["dataset"])
    check_provenance(metadata, entry)
    val, test = [np.asarray(metadata["splits"][p]) for p in ("validation", "test")]
    model_id, seed = digest_file(model_path), model.config.seed
    started = time.perf_counter()
    candidates = []
    if existing and existing["model_sha256"] != model_id:
        raise ValueError("Policy belongs to a different model.")
    configurations = [TaggedConfig(**existing["config"])] if existing else [
        TaggedConfig(blocks, width, count, source, sector_size) for source in ("diffusion", "projection")
        for count in (1, 3) for width in (4, 8) for blocks in (128, 256)]
    for config in configurations:
        s, t, _, _ = collect_scores(model, config, x[val], y[val], seed, "validation", model_id)
        threshold = existing["threshold"] if existing and target_far is None else calibrate(s, t, target_far)
        candidates.append({"config": asdict(config), "validation": describe(s, t, threshold)})
    if target_far is None:
        selected = min(candidates, key=lambda r: (r["validation"]["eer"], r["config"]["blocks"]))
    else:
        selected = min(candidates, key=lambda r: (r["validation"]["frr"], r["validation"]["far"], r["config"]["blocks"]))
    config = TaggedConfig(**selected["config"])
    protector = TaggedProtector(model, config, protection, pepper)
    val_s, val_t, val_float, val_original = collect_scores(model, config, x[val], y[val], seed, "validation", model_id, trials=3, check_tags=True,
                                                        protection=protection, pepper=pepper)
    theta = existing["threshold"] if existing and target_far is None else calibrate(val_s, val_t, target_far)
    test_s, test_t, test_float, test_original = collect_scores(model, config, x[test], y[test], seed, "test", model_id, trials=3, check_tags=True,
                                                            protection=protection, pepper=pepper)
    policy = {"scheme": protector.scheme, "model_sha256": model_id, "config": asdict(config),
              "threshold": theta, "target_far": target_far, "calibration_source": "validation fingers only",
              "security_model": protector.security_model, "protection": protector.protection_metadata}
    write_json(output/"policy.json", policy)
    strict = []
    for far in (0.001, 0.01, 0.05):
        threshold = calibrate(val_s, val_t, far)
        strict.append({"target_validation_far": far, "test": describe(test_s, test_t, threshold)})
    attacks = audit_attacks(model, config, x[test], y[test], seed, model_id, theta, attack_iterations,
                           protection, pepper, attack_targets, attack_restarts) if run_audit else None
    lifecycle = lifecycle_demo(manifest, model_path, output/"policy.json", output) if create_examples else None
    report = {"dataset": metadata["dataset"], "label_spec": entry["labels"], "model_sha256": model_id,
              "scheme": policy["scheme"], "protection": policy["protection"], "selected": selected, "config": asdict(config), "validation_candidates": candidates,
              "validation": describe(val_s, val_t, theta), "test": describe(test_s, test_t, theta),
              "same_protocol_float_baseline": describe(test_float, test_t, calibrate(val_float, val_t, target_far)),
              "same_protocol_original_baseline": describe(test_original, test_t, calibrate(val_original, val_t, target_far)),
              "strict_operating_points": strict, "attacks": attacks, "lifecycle": lifecycle,
              "stored_payload": "Discrete sketch HMAC tags; no floats, raw block values, or enrollment embeddings.",
              "key_storage": ("Separate encrypted local transformation-key and tag-seed files; external pepper is supplied at runtime and never persisted."
                              if protection == EXTERNAL else "Separate encrypted transformation-key and tag-key files; Windows DPAPI on this machine."),
              "protocol": "Disjoint test fingers; claimed enrollment key for genuine AND impostor queries; separate enrollment/query impressions; three test key trials.",
              "seconds": time.perf_counter()-started, "fully_irreversible": False,
              "security_assurance": protector.security_assurance,
              "limitations": [protector.security_model,
                              "Full-secret-compromise adaptive attack is measured and not hidden.",
                              "Identity labels are inferred; original embedder training provenance is unknown.",
                              "Local single-writer demonstration; no remote service or trusted capture/liveness integration."]}
    write_json(output/"metrics.json", report)
    np.savez_compressed(output/"scores.npz", test_scores=test_s, test_targets=test_t, float_scores=test_float,
                        original_scores=test_original, validation_scores=val_s, validation_targets=val_t)
    plot_tagged(output, test_s, test_t, test_original)
    lines = ["# Tagged cancelable fingerprint templates", "",
             f"Dataset: {report['dataset']}. Selected configuration: `{asdict(config)}`.", "",
             f"Test EER: {report['test']['eer']:.2%}. Test FRR: {report['test']['frr']:.2%}. Test FAR: {report['test']['far']:.2%} at validation threshold {theta:.4f}.",
             f"Same-protocol original-embedding EER: {report['same_protocol_original_baseline']['eer']:.2%}.", "",
             "Protected records contain keyed tags of small binary sketch blocks. Matching uses the fraction of equal tags. Enrollment and query impressions are separate; impostors are transformed with the claimed enrollment key.", "",
             protector.security_model, "",
             attack_report_text(attacks), "",
             report["key_storage"] + " A compromised running tagger can access the effective HMAC keys; this local process is not an HSM or remote service.", "",
             "Queries require an authenticated, single-use challenge response. A stored template is not accepted by itself. Subject revocation, new keys, fresh nonces, and incremented versions are checked by the registry. Operational responses disclose no similarity score.", "",
             ("The active example is protected_template.json; protected_template_v<N>.json files preserve revoked predecessors. Consult lifecycle.json for actual genuine/impostor outcomes and replay checks." if lifecycle else "This evaluation did not issue or rotate any enrollments."),
             "policy.json specifies the number of enrollment impressions and matching threshold.", "",
             "Inferred finger labels and finite experiments prevent certification of all biometric template-protection properties. Cross-record tag equality is measured; general statistical unlinkability is unproven.", ""]
    (output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{metadata['dataset']}: tagged EER={report['test']['eer']:.2%}, FRR={report['test']['frr']:.2%}, FAR={report['test']['far']:.2%}, config={asdict(config)}", flush=True)
    return report


def attack_tagged(manifest, model_path, policy_path, destination, iterations=150, targets=5, restarts=3):
    if iterations < 1 or restarts < 1 or targets < 0:
        raise ValueError("Use positive attack iterations/restarts and nonnegative attack targets (zero means all).")
    model, metadata = load_model(model_path)
    x, y, entry = load_dataset(manifest, metadata["dataset"])
    check_provenance(metadata, entry)
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    model_id = digest_file(model_path)
    if policy["model_sha256"] != model_id:
        raise ValueError("Policy belongs to a different model.")
    config = TaggedConfig(**policy["config"])
    protection, pepper = policy_protection(policy)
    test = np.asarray(metadata["splits"]["test"])
    report = {"dataset": metadata["dataset"], "model_sha256": model_id,
              "dataset_sha256": entry["actual_sha256"], "labels_sha256": entry["labels_sha256"],
              "policy_sha256": digest_file(policy_path), "config": asdict(config),
              "threshold": float(policy["threshold"]), "fully_irreversible": False,
              "implementation_sha256": {name: digest_file(Path(__file__).with_name(name))
                                         for name in ("tagged_pipeline.py", "tagged.py", "model.py")},
              "attacks": audit_attacks(model, config, x[test], y[test], model.config.seed,
                                       model_id, policy["threshold"], iterations, protection, pepper, targets, restarts)}
    write_json(destination, report)
    return report


def plot_tagged(output, scores, targets, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .metrics import roc
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for values, name in ((baseline, "Original, same enrollment protocol"), (scores, "Tagged protected template")):
        _, far, tar = roc(values, targets)
        axes[0].plot(far, tar, label=name)
    axes[0].set(xlabel="False accept rate", ylabel="True accept rate", title="Held-out recognition")
    axes[0].legend(fontsize=8)
    for target, name in ((1, "Genuine"), (0, "Impostor with claimed key")):
        axes[1].hist(scores[targets == target], bins=np.linspace(0, 1, 50), density=True, alpha=0.5, label=name)
    axes[1].set(xlabel="Fraction of matching tags", ylabel="Density", title="Protected matching scores")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output/"evaluation.png", dpi=160)
    plt.close(fig)
