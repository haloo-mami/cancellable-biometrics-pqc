"""Train, issue, verify, renew, and audit protected fingerprint templates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .data import inspect_file, make_manifest, write_json
from .workflow import run_workflow, dataset_names
from .template_secret import LOCAL, EXTERNAL


ALIASES = {"tagged-run": "run", **{f"tagged-{name}": name for name in ("enroll", "verify", "rotate", "revoke", "export")}}


def embedding_row(path, row):
    x = np.load(path, allow_pickle=False)
    if x.ndim == 1:
        if row != 0:
            raise ValueError("A single embedding has only row zero.")
        return x
    if x.ndim != 2 or not 0 <= row < len(x):
        raise ValueError("Invalid embedding file or row index.")
    return x[row]


def _training_arguments(p):
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-subjects", type=int, default=12)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--device", default="cpu", help="Training device; tagged evaluation runs on CPU")
    p.add_argument("--no-key-mixing", action="store_true")
    p.add_argument("--loss-mode", default="cosine", choices=("cosine", "sketch", "combined"),
                   help="Training objective: cosine (original four_losses), sketch (discrete "
                        "block-match metric), or combined. Default keeps existing behaviour.")
    p.add_argument("--loss-bits-per-block", type=int, default=8,
                   help="Block width the sketch objective optimizes; match the policy block width")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--threads", type=int, default=2)
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run", aliases=["tagged-run", "secure-run"], help="Complete protected-template workflow; train missing checkpoints")
    p.add_argument("--manifest", default="datasets.json")
    p.add_argument("--data", default="data")
    p.add_argument("--dataset", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--models-root", default="runs")
    p.add_argument("--output", default=None, help="Defaults to runs-tagged, or runs-one-way with --one-way")
    p.add_argument("--one-way", action="store_true", help="Database-theft protection using external CANCELABLE_TEMPLATE_PEPPER (64 hex characters)")
    p.add_argument("--irreversible", action="store_true", help="Legacy name for lossy sector XOR folding; no full-compromise irreversibility guarantee")
    p.add_argument("--sector-size", type=int, default=2, help="Sector fold factor for --irreversible mode (default 2)")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--target-far", type=float, default=None)
    p.add_argument("--attack-iterations", type=int, default=150)
    p.add_argument("--attack-targets", type=int, default=5, help="Number of test identities to audit; 0 means all")
    p.add_argument("--attack-restarts", type=int, default=3)
    _training_arguments(p)
    p = commands.add_parser("research-run", help="Evaluate all four template-protection properties with external-secret protection")
    p.add_argument("--manifest", default="datasets.json")
    p.add_argument("--data", default="data")
    p.add_argument("--dataset", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--models-root", default="runs")
    p.add_argument("--output", default="runs-research", help="New or empty experiment directory")
    p.add_argument("--ephemeral-secret", action="store_true", help="Disposable in-memory secret for experiments; all example enrollments are revoked")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--target-far", type=float, default=0.01)
    p.add_argument("--enrollment-impressions", type=int, default=3)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--unlink-trials", type=int, default=3)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--attack-iterations", type=int, default=150)
    p.add_argument("--attack-targets", type=int, default=0, help="Number of held-out fingers; 0 audits all (default)")
    p.add_argument("--attack-restarts", type=int, default=3)
    p.add_argument("--max-eer-increase", type=float, default=0.01, help="Absolute EER tolerance, default one percentage point")
    p.add_argument("--max-tar-drop", type=float, default=0.05, help="Absolute TAR tolerance at validation-calibrated FAR")
    p.add_argument("--max-linkage-auc", type=float, default=0.6, help="Diagnostic cutoff for the validation-selected linkage attacker; not a proof")
    _training_arguments(p)
    p = commands.add_parser("train", help="Train the diffusion feature-transform stage")
    p.add_argument("--manifest", default="datasets.json")
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", default="runs")
    _training_arguments(p)
    p = commands.add_parser("inspect")
    p.add_argument("--data", default="data")
    p.add_argument("--write-manifest", default=None)
    for name in ("enroll", "verify", "rotate", "revoke", "export"):
        p = commands.add_parser(name, aliases=[f"tagged-{name}"], help=f"{name.capitalize()} a tagged protected-template enrollment")
        p.add_argument("--model", required=True)
        p.add_argument("--policy", required=True)
        p.add_argument("--vault", default="vault-tagged")
        p.add_argument("--application", default="fingerprint-demo")
        p.add_argument("--subject", required=True)
        if name in ("enroll", "rotate", "verify"):
            p.add_argument("--embeddings", required=True)
        if name in ("enroll", "rotate"):
            p.add_argument("--rows", required=True, help="Comma-separated distinct impressions; count comes from policy.json")
        if name == "verify":
            p.add_argument("--row", type=int, default=0)
            p.add_argument("--version", type=int, default=None)
        if name in ("enroll", "rotate", "export"):
            p.add_argument("--export", default=None, required=(name == "export"))
    for name in ("evaluate", "attack", "demo"):
        p = commands.add_parser(name, help=f"{name.capitalize()} the tagged protected-template method")
        p.add_argument("--manifest", default="datasets.json")
        p.add_argument("--model", required=True)
        p.add_argument("--policy", required=True)
        p.add_argument("--output", default=None)
        if name == "evaluate":
            p.add_argument("--target-far", type=float, default=None)
        if name == "attack":
            p.add_argument("--iterations", type=int, default=150)
            p.add_argument("--targets", type=int, default=5, help="Number of test identities; 0 means all")
            p.add_argument("--restarts", type=int, default=3)
    return root


def _lifecycle(args):
    from .tagged_vault import TaggedVault
    vault = TaggedVault(args.vault, args.model, args.policy, args.application)
    if args.command == "verify":
        return vault.verify(args.subject, embedding_row(args.embeddings, args.row), args.version)
    if args.command == "revoke":
        return vault.revoke(args.subject)
    if args.command == "export":
        record = vault.export(args.subject)
        write_json(args.export, record["protected_template"])
        return {"subject": args.subject, "version": record["version"], "protected_template": str(Path(args.export).resolve())}
    rows = [int(value.strip()) for value in args.rows.split(",")]
    if len(set(rows)) != len(rows):
        raise ValueError("Enrollment row numbers must be distinct.")
    embeddings = np.stack([embedding_row(args.embeddings, row) for row in rows])
    record = vault.enroll(args.subject, embeddings) if args.command == "enroll" else vault.rotate(args.subject, embeddings)
    export = args.export or str(Path(args.vault)/f"{args.subject}-v{record['version']}.json")
    write_json(export, record.pop("protected_template"))
    record["protected_template"] = str(Path(export).resolve())
    return record


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "secure-run":
        args.command = "run"
        args.one_way = True
    args.command = ALIASES.get(args.command, args.command)
    if args.threads < 1:
        raise ValueError("Threads must be positive.")
    torch.set_num_threads(args.threads)
    if args.command == "run":
        result = run_workflow(args.manifest, args.dataset, args.output, args.models_root, args.model, args.data,
                              args.epochs, args.steps, args.projection_dim, args.seed, args.batch_subjects,
                              args.learning_rate, args.device, not args.no_key_mixing, args.retrain,
                              args.target_far, args.attack_iterations, args.grid,
                              protection=EXTERNAL if args.one_way else LOCAL,
                              sector_size=args.sector_size if args.irreversible else 1,
                              attack_targets=args.attack_targets, attack_restarts=args.attack_restarts,
                              loss_mode=args.loss_mode, bits_per_block=args.loss_bits_per_block)
    elif args.command == "research-run":
        from .research import run_research
        result = run_research(manifest=args.manifest, dataset=args.dataset, output=args.output,
                              models_root=args.models_root, model_path=args.model, data_dir=args.data,
                              ephemeral_secret=args.ephemeral_secret, epochs=args.epochs, steps=args.steps,
                              projection_dim=args.projection_dim, seed=args.seed, batch_subjects=args.batch_subjects,
                              learning_rate=args.learning_rate, device=args.device, key_mixing=not args.no_key_mixing,
                              retrain=args.retrain, target_far=args.target_far,
                              enrollment_impressions=args.enrollment_impressions, trials=args.trials,
                              unlink_trials=args.unlink_trials, bootstrap=args.bootstrap,
                              attack_iterations=args.attack_iterations, attack_targets=args.attack_targets,
                              attack_restarts=args.attack_restarts, max_eer_increase=args.max_eer_increase,
                              max_tar_drop=args.max_tar_drop, max_linkage_auc=args.max_linkage_auc)
    elif args.command == "train":
        from .pipeline import train
        dataset_names(args.manifest, args.dataset)
        folder = Path(args.output)/args.dataset/f"T{args.steps}_D{args.projection_dim}"
        report = train(args.manifest, args.dataset, folder, args.epochs, args.steps, args.projection_dim,
                       args.seed, args.batch_subjects, args.learning_rate, args.device, not args.no_key_mixing,
                       loss_mode=args.loss_mode, bits_per_block=args.loss_bits_per_block)
        result = {"dataset": report["dataset"], "model": str((folder/"model.pt").resolve()), "stage": "diffusion feature transform"}
    elif args.command == "inspect":
        result = make_manifest(args.data, args.write_manifest) if args.write_manifest else [
            inspect_file(path) for path in sorted(Path(args.data).glob("*.npy")) if not path.stem.endswith("_labels")]
    elif args.command in ("enroll", "verify", "rotate", "revoke", "export"):
        result = _lifecycle(args)
    elif args.command == "evaluate":
        from .tagged_pipeline import run_tagged
        folder = Path(args.output) if args.output else Path(args.policy).parent/"evaluation-only"
        result = run_tagged(args.manifest, args.model, folder, target_far=args.target_far,
                            policy_path=args.policy, run_audit=False, create_examples=False)
    elif args.command == "attack":
        from .tagged_pipeline import attack_tagged
        result = attack_tagged(args.manifest, args.model, args.policy,
                               args.output or Path(args.policy).parent/"attack.json", args.iterations,
                               args.targets, args.restarts)
    elif args.command == "demo":
        from .tagged_pipeline import lifecycle_demo
        result = lifecycle_demo(args.manifest, args.model, args.policy, args.output or Path(args.policy).parent)
    else:
        raise ValueError("Unknown command.")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 2 if isinstance(result, dict) and result.get("accepted") is False else 0


def entrypoint():
    try:
        code = main()
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)
