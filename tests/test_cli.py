import json
import os

import numpy as np
import pytest

from cancelable.cli import main, parser
from cancelable.data import normalize, write_json
from cancelable.tagged import centroid
from cancelable.workflow import ensure_model
from cancelable.template_secret import PEPPER_ENV, EXTERNAL


@pytest.mark.parametrize("name", ["enroll", "verify", "rotate", "revoke", "export"])
def test_default_lifecycle_requires_protected_template_policy(name):
    with pytest.raises(SystemExit):
        parser().parse_args([name, "--model", "model.pt", "--subject", "alice"])





@pytest.mark.parametrize("one_way", [False, True])
def test_complete_cli_from_fresh_embeddings_and_read_only_evaluation(tmp_path, monkeypatch, one_way):
    if one_way:
        monkeypatch.setenv(PEPPER_ENV, (b"p"*32).hex())
    if os.name != "nt":
        from cryptography.fernet import Fernet
        monkeypatch.setenv("CANCELABLE_SECRET_STORE_KEY", Fernet.generate_key().decode())
    rng = np.random.default_rng(70)
    labels = np.repeat(np.arange(20), 4)
    centers = rng.normal(size=(20, 32))
    embeddings = normalize(centers[labels]+0.01*rng.normal(size=(80, 32)))
    np.save(tmp_path/"embeddings.npy", embeddings)
    np.save(tmp_path/"labels.npy", labels)
    manifest = tmp_path/"datasets.json"
    write_json(manifest, {"datasets": [{"name": "synthetic", "embeddings": "embeddings.npy",
                                       "labels": {"mode": "file", "path": "labels.npy"}}]})
    output, models = tmp_path/"results", tmp_path/"models"
    assert main(["secure-run" if one_way else "run", "--manifest", str(manifest), "--models-root", str(models), "--output", str(output),
                 "--epochs", "2", "--steps", "3", "--projection-dim", "16", "--attack-iterations", "2"]) == 0
    folder = output/"synthetic"
    model = models/"synthetic"/"T3_D16"/"model.pt"
    policy = folder/"policy.json"
    lifecycle = json.loads((folder/"lifecycle.json").read_text())
    assert (folder/"protected_template.json").is_file() and (output/"report.md").is_file()
    metrics = json.loads((folder/"metrics.json").read_text())
    assert metrics["fully_irreversible"] is False
    assert metrics["security_assurance"]["claim"] == "conditional-template-privacy"
    assert not lifecycle["query_response_replay"]["accepted"]
    assert not lifecycle["old_version_query_after_rotation"]["accepted"]
    assert ensure_model(manifest, "synthetic", models, epochs=2, steps=3, projection_dim=16) == model
    probe = tmp_path/"probe.npy"
    np.save(probe, centroid(embeddings[lifecycle["enrollment_rows"]]))
    arguments = ["--model", str(model), "--policy", str(policy), "--vault", str(folder/"vault"), "--subject", lifecycle["subject"]]
    assert main(["verify", *arguments, "--embeddings", str(probe)]) == 0
    assert main(["verify", *arguments, "--embeddings", str(probe), "--version", "0"]) == 2
    assert main(["tagged-verify", *arguments, "--embeddings", str(probe)]) == 0
    export = tmp_path/"export.json"
    assert main(["export", *arguments, "--export", str(export)]) == 0
    assert json.loads(export.read_text())["tags"]
    if one_way:
        exported = json.loads(export.read_text())
        assert exported["protection"]["mode"] == EXTERNAL
        assert (b"p"*32).hex() not in export.read_text()
        metrics = json.loads((folder/"metrics.json").read_text())
        assert metrics["attacks"]["both_keys_compromised"]["success_rate"] is None
        assert metrics["attacks"]["both_keys_compromised"]["block_enumeration_recovery_rate"] == 0
        assert all(r["block_codes_recovered"] for r in metrics["attacks"]["all_secrets_compromised"]["outcomes"])
    before = (folder/"vault"/"templates.json").read_bytes()
    policy_before = policy.read_bytes()
    assert main(["evaluate", "--manifest", str(manifest), "--model", str(model), "--policy", str(policy)]) == 0
    assert (folder/"evaluation-only"/"metrics.json").is_file()
    assert before == (folder/"vault"/"templates.json").read_bytes()
    assert policy_before == policy.read_bytes()
    if one_way:
        with pytest.raises(ValueError, match="new --output"):
            main(["run", "--manifest", str(manifest), "--model", str(model), "--output", str(output), "--attack-iterations", "2"])
        assert before == (folder/"vault"/"templates.json").read_bytes() and policy_before == policy.read_bytes()
        monkeypatch.delenv(PEPPER_ENV)
        with pytest.raises(ValueError, match=PEPPER_ENV):
            main(["verify", *arguments, "--embeddings", str(probe)])
        with pytest.raises(ValueError, match=PEPPER_ENV):
            main(["evaluate", "--manifest", str(manifest), "--model", str(model), "--policy", str(policy), "--output", str(tmp_path/"missing-secret")])
        assert not (tmp_path/"missing-secret").exists()
        monkeypatch.setenv(PEPPER_ENV, (b"p"*32).hex())
    assert main(["attack", "--manifest", str(manifest), "--model", str(model), "--policy", str(policy), "--iterations", "2"]) == 0
    modified = embeddings.copy()
    modified[0, 0] += 0.1
    np.save(tmp_path/"embeddings.npy", modified)
    with pytest.raises(ValueError, match="--retrain"):
        ensure_model(manifest, "synthetic", models, epochs=2, steps=3, projection_dim=16)


def test_one_way_run_requires_secret_before_creating_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv(PEPPER_ENV, raising=False)
    with pytest.raises(ValueError, match=PEPPER_ENV):
        main(["run", "--one-way", "--manifest", str(tmp_path/"missing.json"), "--output", str(tmp_path/"output")])
    assert not (tmp_path/"output").exists() and not (tmp_path/"missing.json").exists()
