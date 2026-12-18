from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import write_json, load_dataset, split_subjects, digest_file
from .metrics import pair_scores, calibrate, describe, roc, entropy
from .model import Protector, ModelConfig, derive_key, four_losses, load_model
from .sketch_loss import LOSS_MODES, losses_for_mode


def experiment_key(seed, domain):
    return derive_key(str(seed).encode(), "experiment-only:" + domain)


def protect_numpy(model, x, keys, batch_size=128):
    result = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            tensor = torch.as_tensor(x[start:start+batch_size], device=device)
            result.append(model(tensor, keys[start:start+batch_size]).cpu().numpy())
    return np.concatenate(result)


def check_provenance(metadata, entry):
    if metadata["dataset_sha256"] != entry["actual_sha256"] or metadata["labels_sha256"] != entry["labels_sha256"]:
        raise ValueError("Dataset or labels changed since training; retrain before evaluation.")


def collect_scores(model, x, y, seed, domain, trials=3):
    # Same secret for ALL fingers within a trial: recognition cannot benefit from key identity.
    protected, labels = [], []
    for trial in range(trials):
        key = experiment_key(seed, f"{domain}:shared:{trial}")
        z = protect_numpy(model, x, [key]*len(x))
        s, t = pair_scores(z, y)
        protected.append(s)
        labels.append(t)
    return np.concatenate(protected), np.concatenate(labels)


def train(manifest, dataset, output, epochs=30, steps=25, projection_dim=128,
          seed=42, batch_subjects=12, learning_rate=0.001, device="cpu", key_mixing=True,
          loss_mode="cosine", bits_per_block=8):
    """Train the keyed transform.

    ``loss_mode`` selects the training objective. ``cosine`` is the original
    ``four_losses`` behaviour and remains the default, so existing commands are
    unchanged. ``sketch`` and ``combined`` train against the discrete block-match
    metric that the deployed matcher actually reports; see
    ``cancelable/sketch_loss.py`` for why that differs. ``bits_per_block`` must
    match the block width the policy will be issued with, since the objective is
    the block-width power of the bit agreement probability.
    """
    if epochs < 1 or batch_subjects < 2:
        raise ValueError("Use at least one epoch and two subjects per batch.")
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"loss_mode must be one of {LOSS_MODES}; got {loss_mode!r}")
    if not 1 <= bits_per_block <= 8:
        raise ValueError("bits_per_block must be between one and eight.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    x, y, entry = load_dataset(manifest, dataset)
    splits = split_subjects(y, seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = ModelConfig(input_dim=x.shape[1], projection_dim=projection_dim, steps=steps,
                         seed=seed, key_mixing=key_mixing)
    model = Protector(config)
    model.fit_projection(x[splits["train"]])
    model.to(device)
    optimizer = torch.optim.Adam(model.phi.parameters(), lr=learning_rate)
    training_ids = np.unique(y[splits["train"]])
    rows_by_id = {identity: np.flatnonzero(y == identity) for identity in training_ids}
    metadata = {"dataset": dataset, "dataset_sha256": entry["actual_sha256"],
                "training_settings": {"learning_rate": learning_rate, "batch_subjects": batch_subjects},
                "labels_sha256": entry["labels_sha256"], "label_spec": entry["labels"],
                "splits": splits, "epochs_requested": epochs,
                "embedding_training_provenance": "Unknown: supplied frozen embeddings.",
                "key_mixing": key_mixing, "config": asdict(config),
                "loss_mode": loss_mode, "loss_bits_per_block": bits_per_block}
    val_rows = np.asarray(splits["validation"])
    best_eer, history = float("inf"), []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        ids = rng.permutation(training_ids)
        totals, batches = {}, 0
        for start_id in range(0, len(ids), batch_subjects):
            selected = ids[start_id:start_id+batch_subjects]
            if len(selected) < 2:
                continue
            # Two distinct impressions of each identity under each of two shared keys.
            rows = np.concatenate([rng.choice(rows_by_id[i], size=2, replace=False) for i in selected])
            repeated_rows = np.tile(rows, 2)
            n = len(rows)
            key1, key2 = rng.bytes(32), rng.bytes(32)
            keys = [key1]*n + [key2]*n
            embeddings = torch.from_numpy(x[repeated_rows]).to(device)
            identities = torch.from_numpy(y[repeated_rows]).to(device)
            key_ids = torch.cat((torch.zeros(n), torch.ones(n))).to(device)
            optimizer.zero_grad(set_to_none=True)
            z = model(embeddings, keys)
            losses = losses_for_mode(loss_mode, embeddings, z, identities, key_ids, bits_per_block)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError("Training diverged; reduce learning rate or steps.")
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.phi.parameters(), 1.0)
            optimizer.step()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0) + float(value.detach())
            batches += 1
        model.eval()
        s, t = collect_scores(model, x[val_rows], y[val_rows], seed, "validation", trials=1)
        theta = calibrate(s, t)
        val_metrics = describe(s, t, theta)
        record = {"epoch": epoch+1, "losses": {k: v/batches for k, v in totals.items()},
                  "validation_eer": val_metrics["eer"]}
        history.append(record)
        if val_metrics["eer"] < best_eer:
            best_eer = val_metrics["eer"]
            metadata["best_epoch"] = epoch+1
            model.save(output / "model.pt", metadata)
        print(f"{dataset}: epoch {epoch+1}/{epochs}, loss={record['losses']['total']:.4f}, val EER={val_metrics['eer']:.4%}", flush=True)
    write_json(output / "training.json", {"history": history, "seconds": time.perf_counter()-start})
    write_json(output / "splits.json", splits)
    return evaluate(manifest, output / "model.pt", output, device=device)


def evaluate(manifest, model_path, output, device="cpu", target_far=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model, metadata = load_model(model_path, device)
    x, y, entry = load_dataset(manifest, metadata["dataset"])
    check_provenance(metadata, entry)
    seed = model.config.seed
    validation = np.asarray(metadata["splits"]["validation"])
    test = np.asarray(metadata["splits"]["test"])
    vx, vy, tx, ty = x[validation], y[validation], x[test], y[test]
    val_s, val_t = collect_scores(model, vx, vy, seed, "validation")
    theta = calibrate(val_s, val_t, target_far)
    baseline_val_s, baseline_val_t = pair_scores(vx, vy)
    baseline_theta = calibrate(baseline_val_s, baseline_val_t, target_far)
    base_s, base_t = pair_scores(tx, ty)
    with torch.no_grad():
        projected_val = model.project(torch.from_numpy(vx).to(device)).cpu().numpy()
        projected_test = model.project(torch.from_numpy(tx).to(device)).cpu().numpy()
    proj_val_s, proj_val_t = pair_scores(projected_val, vy)
    projection_theta = calibrate(proj_val_s, proj_val_t, target_far)
    projection_s, projection_t = pair_scores(projected_test, ty)
    protected_s, protected_t = collect_scores(model, tx, ty, seed, "test")
    key1 = experiment_key(seed, "test:shared:0")
    key2 = experiment_key(seed, "test:cross-key:0")
    a = protect_numpy(model, tx, [key1]*len(tx))
    b = protect_numpy(model, tx, [key2]*len(tx))
    cross = a @ b.T
    same_id = ty[:, None] == ty[None, :]
    link_metrics = describe(cross.ravel(), same_id.ravel().astype(int), theta)
    known_keys = [experiment_key(seed, f"test:identity-key:{i}") for i in ty]
    owned = protect_numpy(model, tx, known_keys)
    # Different subjects must be transformed with the claimed enrolled key.
    enrollment_rows = np.array([np.flatnonzero(ty == i)[0] for i in np.unique(ty)])
    impostor_scores = []
    for row in enrollment_rows:
        others = np.flatnonzero(ty != ty[row])
        queries = protect_numpy(model, tx[others], [known_keys[row]]*len(others))
        impostor_scores.extend((queries @ owned[row]).tolist())
    genuine_scores = []
    for row in enrollment_rows:
        others = np.flatnonzero((ty == ty[row]) & (np.arange(len(ty)) != row))
        genuine_scores.extend((owned[others] @ owned[row]).tolist())
    claimed_s = np.r_[genuine_scores, impostor_scores]
    claimed_t = np.r_[np.ones(len(genuine_scores), dtype=int), np.zeros(len(impostor_scores), dtype=int)]
    # Single-template latency; warm up before measuring.
    latency = []
    for _ in range(12):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        protect_numpy(model, tx[:1], [key1])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        latency.append((time.perf_counter()-started)*1000)
    report = {"dataset": metadata["dataset"], "config": asdict(model.config),
              "label_spec": entry["labels"], "model_sha256": digest_file(model_path),
              "protocol": "70/15/15 disjoint finger identities; validation-calibrated thresholds; three unseen shared-key test trials",
              "validation": describe(val_s, val_t, theta),
              "baseline_test": describe(base_s, base_t, baseline_theta),
              "projection_only_test": describe(projection_s, projection_t, projection_theta),
              "protected_test": describe(protected_s, protected_t, theta),
              "claimed_identity_test": describe(claimed_s, claimed_t, theta),
              "cross_key": {"same_finger_mean": float(cross[same_id].mean()),
                            "different_finger_mean": float(cross[~same_id].mean()),
                            "same_finger_accept_rate": float(np.mean(cross[same_id] >= theta)),
                            "direction_independent_link_auc": max(link_metrics["roc_auc"], 1-link_metrics["roc_auc"]),
                            "warning": "Cosine linkage diagnostic only; no general unlinkability proof."},
              "entropy_bits_per_dimension": {"original": entropy(tx), "protected": entropy(a),
                                              "warning": "Fixed-bin descriptive statistic, not evidence of irreversibility."},
              "single_template_latency_ms": float(np.median(latency[2:])),
              "limitations": ["Identity labels may be inferred; inspect label_spec.",
                              "Original embedder training identities are unknown.",
                              "Known-key pre-image resistance must be assessed separately."]}
    write_json(output / "metrics.json", report)
    write_json(output / "calibration.json", {"model_sha256": report["model_sha256"],
                                            "threshold": theta, "target_far": target_far,
                                            "source": "validation identities only"})
    np.savez_compressed(output / "scores.npz", baseline_scores=base_s, baseline_targets=base_t,
                        projection_scores=projection_s, projection_targets=projection_t,
                        protected_scores=protected_s, protected_targets=protected_t,
                        cross_key_scores=cross.ravel(), cross_key_targets=same_id.ravel())
    plot_results(output, base_s, base_t, protected_s, protected_t, cross[same_id])
    print(f"{metadata['dataset']}: held-out protected EER={report['protected_test']['eer']:.4%}, threshold={theta:.4f}", flush=True)
    return report


def plot_results(output, base_s, base_t, protected_s, protected_t, cross_genuine):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for scores, labels, name in ((base_s, base_t, "Original"), (protected_s, protected_t, "Protected")):
        _, far, tar = roc(scores, labels)
        axes[0].plot(far, tar, label=name)
    axes[0].set(xlabel="False accept rate", ylabel="True accept rate", title="Held-out ROC", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend()
    for values, label in ((protected_s[protected_t == 1], "Genuine, same key"),
                          (protected_s[protected_t == 0], "Impostor, same key"),
                          (cross_genuine, "Same finger, different key")):
        axes[1].hist(values, bins=np.linspace(-1, 1, 60), density=True, alpha=0.45, label=label)
    axes[1].set(xlabel="Cosine similarity", ylabel="Density", title="Protected score distributions")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "evaluation.png", dpi=160)
    plt.close(figure)


def attack(manifest, model_path, output, iterations=200, samples=8, device="cpu"):
    if iterations < 1 or samples < 1:
        raise ValueError("Attack iterations and samples must be positive.")
    model, metadata = load_model(model_path, device)
    x, y, entry = load_dataset(manifest, metadata["dataset"])
    check_provenance(metadata, entry)
    calibration = json.loads((Path(model_path).parent / "calibration.json").read_text())
    if calibration["model_sha256"] != digest_file(model_path):
        raise ValueError("Calibration belongs to a different model.")
    test_rows = np.asarray(metadata["splits"]["test"])
    rng = np.random.default_rng(model.config.seed+91)
    subjects = rng.choice(np.unique(y[test_rows]), size=min(samples, len(np.unique(y[test_rows]))), replace=False)
    rows = np.array([rng.choice(test_rows[y[test_rows] == identity]) for identity in subjects])
    tx = x[rows]
    key = experiment_key(model.config.seed, "attack:known-key")
    keys = [key]*len(tx)
    target = torch.from_numpy(protect_numpy(model, tx, keys)).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.manual_seed(model.config.seed+91)
    candidate = torch.randn(len(tx), model.config.input_dim, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([candidate], lr=0.03)
    initial = F.cosine_similarity(F.normalize(candidate.detach(), dim=-1), torch.from_numpy(tx).to(device)).cpu().numpy()
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        predicted = model(candidate, keys)
        loss = (1-F.cosine_similarity(predicted, target)).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            candidate.copy_(F.normalize(candidate, dim=-1))
    with torch.no_grad():
        matching = F.cosine_similarity(model(candidate, keys), target).cpu().numpy()
        reconstructed = F.cosine_similarity(candidate, torch.from_numpy(tx).to(device)).cpu().numpy()
    report = {"attack": "Known-key white-box projected-gradient embedding pre-image diagnostic",
              "iterations": iterations, "samples": len(tx), "target_rows": rows.tolist(),
              "protected_match_success_rate": float(np.mean(matching >= calibration["threshold"])),
              "protected_similarity_mean": float(matching.mean()),
              "reconstructed_original_cosine_mean": float(reconstructed.mean()),
              "random_initial_original_cosine_mean": float(initial.mean()),
              "warning": "Embedding-space attack, not fingerprint-image reconstruction or a reproduction of CSA. High match success disproves known-key pre-image resistance in this setting."}
    write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)
    return report


