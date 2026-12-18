"""Coordinate inspection, cached diffusion training, and protected-template runs."""
import json
from pathlib import Path
import re

from .data import make_manifest, load_dataset, write_json
from .model import load_model
from .pipeline import check_provenance, train
from .template_secret import LOCAL, EXTERNAL, load_template_pepper


def dataset_names(manifest, dataset=None, data_dir="data"):
    path = Path(manifest)
    if not path.exists():
        make_manifest(data_dir, path)
    entries = json.loads(path.read_text(encoding="utf-8"))["datasets"]
    names = [entry["name"] for entry in entries]
    if not names or len(names) != len(set(names)):
        raise ValueError("Manifest must contain unique dataset names.")
    for name in names:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError("Dataset names must be safe directory names.")
    if dataset is not None and dataset not in names:
        raise ValueError(f"Unknown dataset: {dataset}")
    return [dataset] if dataset else names


def ensure_model(manifest, dataset, models_root, epochs=30, steps=25, projection_dim=128,
                 seed=42, batch_subjects=12, learning_rate=0.001, device="cpu",
                 key_mixing=True, retrain=False, loss_mode="cosine", bits_per_block=8):
    output = Path(models_root)/dataset/f"T{steps}_D{projection_dim}"
    checkpoint = output/"model.pt"
    if checkpoint.exists() and not retrain:
        model, metadata = load_model(checkpoint)
        _, _, entry = load_dataset(manifest, dataset)
        try:
            check_provenance(metadata, entry)
        except ValueError as exc:
            raise ValueError(f"{exc} Run with --retrain to replace the cached checkpoint.") from exc
        if (metadata["dataset"] != dataset or model.config.seed != seed
                or model.config.steps != steps or model.config.projection_dim != projection_dim
                or model.config.key_mixing != key_mixing or metadata["epochs_requested"] != epochs):
            raise ValueError("Cached training settings differ; use --retrain or another --models-root.")
        settings = metadata.get("training_settings", {"learning_rate": 0.001, "batch_subjects": 12})
        if settings != {"learning_rate": learning_rate, "batch_subjects": batch_subjects}:
            raise ValueError("Cached optimizer settings differ; use --retrain or another --models-root.")
        # Checkpoints trained under a different objective are not interchangeable.
        if metadata.get("loss_mode", "cosine") != loss_mode:
            raise ValueError(f"Cached checkpoint was trained with loss_mode="
                             f"{metadata.get('loss_mode', 'cosine')!r}, not {loss_mode!r}; "
                             f"use another --models-root to keep both.")
        print(f"{dataset}: reusing validated checkpoint {checkpoint}", flush=True)
        return checkpoint
    train(manifest, dataset, output, epochs=epochs, steps=steps, projection_dim=projection_dim,
          seed=seed, batch_subjects=batch_subjects, learning_rate=learning_rate,
          device=device, key_mixing=key_mixing, loss_mode=loss_mode, bits_per_block=bits_per_block)
    return checkpoint


def run_workflow(manifest="datasets.json", dataset=None, output=None, models_root="runs",
                 model_path=None, data_dir="data", epochs=30, steps=25, projection_dim=128,
                 seed=42, batch_subjects=12, learning_rate=0.001, device="cpu",
                 key_mixing=True, retrain=False, target_far=None, attack_iterations=150, grid=False,
                 protection=LOCAL, sector_size=1, attack_targets=5, attack_restarts=3,
                 loss_mode="cosine", bits_per_block=8):
    from .tagged_pipeline import run_tagged, attack_report_text
    if protection not in (LOCAL, EXTERNAL):
        raise ValueError("Unknown template protection mode.")
    if attack_iterations < 1 or attack_restarts < 1 or attack_targets < 0:
        raise ValueError("Use positive attack iterations/restarts and nonnegative attack targets (zero means all).")
    if protection == EXTERNAL:
        load_template_pepper()  # Fail before training or writing any artifacts.
    output = output or ("runs-one-way" if protection == EXTERNAL else "runs-tagged")
    names = dataset_names(manifest, dataset, data_dir)
    reports = []
    if model_path:
        if grid or retrain:
            raise ValueError("--model cannot be combined with --grid or --retrain.")
        _, metadata = load_model(model_path)
        if metadata["dataset"] not in names:
            raise ValueError("Explicit model does not belong to the selected dataset.")
        names = [metadata["dataset"]]
    for name in names:
        dimension = load_dataset(manifest, name)[0].shape[1]
        settings = [(t, d) for t in (25, 50, 75) for d in (64, 128, dimension)] if grid else [(steps, projection_dim)]
        for diffusion_steps, projected_dimension in settings:
            path = Path(model_path) if model_path else ensure_model(
                manifest, name, models_root, epochs, diffusion_steps, projected_dimension,
                seed, batch_subjects, learning_rate, device, key_mixing, retrain,
                loss_mode=loss_mode, bits_per_block=bits_per_block)
            folder = Path(output)/name
            if grid:
                folder /= f"T{diffusion_steps}_D{projected_dimension}"
            reports.append(run_tagged(manifest, path, folder, target_far=target_far, attack_iterations=attack_iterations,
                                      protection=protection, sector_size=sector_size,
                                      attack_targets=attack_targets, attack_restarts=attack_restarts))
    write_json(Path(output)/"summary.json", reports)
    lines = ["# Protected-template workflow results", "",
             "The default method uses key-conditioned diffusion, discrete sketch blocks, and independent HMAC tag keys.", "",
             "| Dataset | EER | Genuine rejection | False acceptance | Attack audit |",
             "|---|---:|---:|---:|---|"]
    for report in reports:
        lines.append(f"| {report['dataset']} | {report['test']['eer']:.2%} | {report['test']['frr']:.2%} | {report['test']['far']:.2%} | {attack_report_text(report['attacks'])} |")
    lines.extend(["", "Thresholds are calibrated on validation fingers; all listed recognition measurements use separate test fingers.", "",
                  reports[0]["limitations"][0] + " Finger labels may be inferred. These are research results, not a certification of irreversibility or unlinkability.", "",
                  "Each dataset directory contains protected_template.json, policy.json, metrics.json, evaluation.png, and lifecycle.json. Its vault contains the active example and separately encrypted key stores.", ""])
    (Path(output)/"report.md").write_text("\n".join(lines), encoding="utf-8")
    return [{"dataset": r["dataset"], "eer": r["test"]["eer"], "frr": r["test"]["frr"], "far": r["test"]["far"],
             "enrollment_impressions": r["config"]["enrollment_impressions"],
             "protection": r["protection"],
             "both_keys_compromised_attack_success": r["attacks"]["both_keys_compromised"]["success_rate"],
             **({"all_secrets_compromised_attack_success": r["attacks"]["all_secrets_compromised"]["success_rate"]}
                if "all_secrets_compromised" in r["attacks"] else {})} for r in reports]
