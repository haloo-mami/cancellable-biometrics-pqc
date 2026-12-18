"""Research protocol, leakage controls and honest property-report regressions."""
import json
import os

import numpy as np
import pytest
import torch

from cancelable.cli import main
from cancelable.data import normalize, write_json
from cancelable.model import ModelConfig, Protector
from cancelable.research import validate_splits, pair_features, _signature, _requirements
from cancelable.research_metrics import (linkability, paired_bootstrap, fit_linkage_attacker,
                                        linkage_predictions, rate_interval)
from cancelable.secret_store import SecretStore
from cancelable.tagged import TaggedConfig, TaggedProtector
from cancelable.tagged_pipeline import attack_both_keys
from cancelable.tagged_vault import TaggedVault
from cancelable.template_secret import PEPPER_ENV, EXTERNAL


def test_linkability_identical_and_separated_distributions():
    identical = linkability(np.full(20, 0.5), np.full(100, 0.5))
    assert identical["d_sys"] == 0 and identical["roc_auc"] == 0.5 and identical["eer"] == 0.5
    separated = linkability(np.ones(20), np.zeros(100))
    assert separated["d_sys"] == 1 and separated["roc_auc"] == 1 and separated["eer"] == 0
    assert rate_interval(0, 5)[1] > 0.4  # A tiny zero-success experiment is not a security guarantee.
    with pytest.raises(ValueError):
        linkability([1.01], [0])


def test_paired_identity_bootstrap_preserves_zero_difference():
    claims, probes = np.repeat(np.arange(5), 5), np.tile(np.arange(5), 5)
    targets = (claims == probes).astype(int)
    scores = np.where(targets, 0.9, 0.1)
    result = paired_bootstrap(scores, scores, targets, claims, probes, 0.5, 0.5, repetitions=40)
    assert result["intervals"]["eer_increase"] == [0, 0]
    assert result["intervals"]["tar_drop"] == [0, 0]
    assert result["test_identities"] == 5


def test_trained_linkage_attacker_detects_shared_identifier_positive_control():
    rng = np.random.default_rng(80)
    train_y = np.tile([0, 1], 100)
    train_x = np.column_stack((rng.normal(size=200), train_y))
    attacker = fit_linkage_attacker(train_x, train_y)
    test_y = np.tile([0, 1], 25)
    test_x = np.column_stack((rng.normal(size=50), test_y))
    prediction = linkage_predictions(attacker, test_x)
    assert (prediction[test_y == 1] > 0.9).all()
    assert (prediction[test_y == 0] < 0.1).all()


def test_split_validation_rejects_identity_leakage():
    identities = np.repeat(np.arange(12), 8)
    metadata = {"splits": {"train": list(range(48)), "validation": list(range(48, 72)), "test": list(range(72, 96))}}
    assert len(validate_splits(metadata, identities, 96, 3)["test"]) == 24
    identities[72:80] = 0
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(metadata, identities, 96, 3)


def test_embedding_sketches_and_full_compromise_attack_have_correct_dimension():
    torch.set_num_threads(2)
    model = Protector(ModelConfig(input_dim=12, projection_dim=5, hidden=8, steps=2))
    config = TaggedConfig(blocks=64, bits_per_block=1, enrollment_impressions=1, feature_source="embedding")
    protector = TaggedProtector(model, config, EXTERNAL, b"p"*32)
    enrollment = normalize(np.random.default_rng(3).normal(size=(1, 12)))
    context = {"application": "app", "handle": "random", "version": 1, "model_sha256": "model"}
    record = protector.protect(enrollment[0], b"t"*32, b"s"*32, b"n"*32, context)
    assert protector.planes(b"t"*32, b"n"*32, context).shape == (12, 64)
    np.testing.assert_allclose(protector.features(enrollment, b"t"*32), enrollment, atol=1e-6)
    assert protector.score(record, record) == 1
    signature = _signature(record)
    features = pair_features(signature, signature)
    assert features[0] == features[1] == features[2] == features[5] == features[6] == 1
    attack = attack_both_keys(model, config, enrollment, b"t"*32, b"s"*32, b"n"*32, context,
                             threshold=0.85, iterations=80, restarts=2, protection=EXTERNAL, pepper=b"p"*32)
    assert attack["protected_match_success"]


def test_requirement_report_does_not_promote_conditional_or_failing_results():
    performance = {"eer_increase": 0.03, "tar_drop": 0.1,
                   "uncertainty": {"intervals": {"eer_increase": [-0.01, 0.05], "tar_drop": [0, 0.15]}}}
    linkage = {relation: {"selected_test": {"roc_auc": 0.8}} for relation in ("cross_application", "cross_renewal")}
    attacks = {"both_keys_compromised": {"block_enumeration_recovery_rate": 0}, "all_secrets_compromised": {"success_rate": 1}}
    report = _requirements(performance, linkage, {"all_operational_checks_passed": True}, attacks, 0.01, 0.05, 0.6)
    assert report["performance"]["status"] == "outside_tolerance"
    assert report["unlinkability"]["status"] == "linkage_detected"
    assert report["non_invertibility"]["status"] == "conditional"
    assert report["all_four_unconditionally_established"] is False


@pytest.mark.parametrize("ephemeral", [True, False])
def test_complete_four_property_pipeline(tmp_path, monkeypatch, capsys, ephemeral):
    torch.set_num_threads(2)
    monkeypatch.delenv(PEPPER_ENV, raising=False)
    if not ephemeral:
        monkeypatch.setenv(PEPPER_ENV, (b"p"*32).hex())
    if os.name != "nt":
        from cryptography.fernet import Fernet
        monkeypatch.setenv("CANCELABLE_SECRET_STORE_KEY", Fernet.generate_key().decode())
    rng = np.random.default_rng(91)
    labels = np.repeat(np.arange(30), 8)
    centers = rng.normal(size=(30, 24))
    x = normalize(centers[labels]+0.02*rng.normal(size=(240, 24)))
    # Observe actual vault inputs: a status field alone cannot establish that
    # renewal uses disjoint captures and that its probe was never enrolled.
    captures = {}
    original_enroll, original_verify = TaggedVault.enroll, TaggedVault.verify

    def observed_enroll(vault, subject, embeddings):
        previous = captures.get((id(vault), subject))
        current = np.asarray(embeddings)
        if previous is not None:
            assert not np.any(np.all(previous[:, None, :] == current[None, :, :], axis=2))
        captures[id(vault), subject] = current.copy()
        return original_enroll(vault, subject, embeddings)

    def observed_verify(vault, subject, embedding, version=None):
        assert not np.any(np.all(captures[id(vault), subject] == embedding, axis=1))
        return original_verify(vault, subject, embedding, version)

    monkeypatch.setattr(TaggedVault, "enroll", observed_enroll)
    monkeypatch.setattr(TaggedVault, "verify", observed_verify)
    np.save(tmp_path/"embeddings.npy", x)
    np.save(tmp_path/"labels.npy", labels)
    manifest = tmp_path/"datasets.json"
    write_json(manifest, {"datasets": [{"name": "synthetic", "embeddings": "embeddings.npy",
                                       "labels": {"mode": "file", "path": "labels.npy"}}]})
    output = tmp_path/"research"
    arguments = ["research-run", "--manifest", str(manifest), "--models-root", str(tmp_path/"models"),
                 "--output", str(output), "--epochs", "1", "--steps", "2", "--projection-dim", "12",
                 "--trials", "1", "--unlink-trials", "1", "--bootstrap", "20",
                 "--attack-iterations", "3", "--attack-restarts", "1"]
    if ephemeral:
        arguments.append("--ephemeral-secret")
    assert main(arguments) == 0
    folder = output/"synthetic"
    report = json.loads((folder/"research.json").read_text())
    assert report["requirements"]["all_four_unconditionally_established"] is False
    assert report["requirements"]["revocability"]["status"] == "demonstrated"
    assert len(report["validation_candidates"]) == 12
    assert report["secret_lifecycle"]["ephemeral"] is ephemeral
    assert report["secret_lifecycle"]["policy_reusable_for_new_enrollment"] is not ephemeral
    assert report["non_invertibility"]["sampling"]["tested_identities"] == 5
    assert report["performance"]["tag_checks"]["genuine"] == 25
    assert report["revocability"]["renewal_probe_overlap"] is False
    assert report["unlinkability"]["cross_application"]["unprotected_positive_control"]["roc_auc"] > 0.95
    assert report["publication_ready"] is False
    for filename in ("policy.json", "performance.json", "unlinkability.json", "revocability.json", "non-invertibility.json",
                     "recognition-scores.npz", "linkage-scores.npz", "report.md", "research.png"):
        assert (folder/filename).is_file()
    exported = list((folder/"public-templates").rglob("*.json"))
    assert len(exported) == 15
    for path in exported:
        record = json.loads(path.read_text())
        assert {"subject", "finger", "identity", "embedding", "codes", "transform_key", "tag_key"}.isdisjoint(record)
        assert record["context"]["handle"] == path.stem
        assert record["protection"]["mode"] == EXTERNAL
    for registry in (folder/"private-lifecycle").glob("*/templates.json"):
        stored = json.loads(registry.read_text())
        assert all(row["status"] == "revoked" for rows in stored["subjects"].values() for row in rows)
        assert SecretStore(registry.parent/"client-secrets"/"transform-keys.bin").load() == {}
        assert SecretStore(registry.parent/"tagger-secrets"/"tag-keys.bin").load() == {}
    if ephemeral:
        assert PEPPER_ENV not in os.environ
    else:
        assert os.environ[PEPPER_ENV] == (b"p"*32).hex()
        assert all((b"p"*32).hex() not in path.read_text() for path in folder.rglob("*.json"))
    before = (folder/"research.json").read_bytes()
    with pytest.raises(ValueError, match="new or empty"):
        main(arguments)
    assert (folder/"research.json").read_bytes() == before
    capsys.readouterr()


def test_research_missing_secret_fails_before_training_or_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv(PEPPER_ENV, raising=False)
    with pytest.raises(ValueError, match=PEPPER_ENV):
        main(["research-run", "--manifest", str(tmp_path/"missing.json"), "--output", str(tmp_path/"output")])
    assert not (tmp_path/"output").exists() and not (tmp_path/"missing.json").exists()
