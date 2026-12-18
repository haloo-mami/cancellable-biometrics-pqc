import numpy as np
import pytest
import torch

from cancelable.data import split_subjects, normalize, write_json
from cancelable.metrics import calibrate, describe
from cancelable.model import Protector, ModelConfig, four_losses


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    instance = Protector(ModelConfig(input_dim=32, projection_dim=16, hidden=32, steps=5))
    x = normalize(np.random.default_rng(7).normal(size=(64, 32)))
    instance.fit_projection(x)
    return instance.eval(), x


def test_deterministic_noise_is_batch_order_independent(model):
    instance, x = model
    keys = [bytes([i+1])*32 for i in range(3)]
    batch = instance(torch.from_numpy(x[:3]), keys)
    for i in range(3):
        single = instance(torch.from_numpy(x[i:i+1]), keys[i:i+1])
        torch.testing.assert_close(single[0], batch[i], atol=1e-6, rtol=1e-5)
    reverse = instance(torch.from_numpy(x[:3][::-1].copy()), keys[::-1])
    torch.testing.assert_close(reverse.flip(0), batch)
    assert not torch.allclose(batch[0], instance(torch.from_numpy(x[:1]), [keys[1]])[0])


def test_four_pair_types_backpropagate_and_ignore_self_pairs():
    x = torch.eye(8)
    z = torch.randn(8, 16, requires_grad=True)
    identities = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    key_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    losses = four_losses(x, z, identities, key_ids)
    losses["total"].backward()
    assert torch.isfinite(z.grad).all()
    # Same subject, different key is wired to different vectors, not self-cosine = 1.
    assert losses["unlinkability"].item() < 0.999
    torch.testing.assert_close(losses["diversity"], losses["unlinkability"])


def test_splits_have_no_identity_overlap():
    y = np.repeat(np.arange(100), 8)
    splits = split_subjects(y, 42)
    groups = [set(y[rows]) for rows in splits.values()]
    assert [len(g) for g in groups] == [70, 15, 15]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    assert sorted(sum(splits.values(), [])) == list(range(800))


def test_threshold_ties_and_far_constraint():
    scores = np.array([0.9, 0.8, 0.4, 0.3])
    targets = np.array([1, 1, 0, 0])
    theta = calibrate(scores, targets)
    assert describe(scores, targets, theta)["eer"] == 0
    assert describe(scores, targets, theta)["f1"] == 1
    assert describe(scores, targets, calibrate(scores, targets, 0))["far"] == 0
    tied = np.ones(4)
    assert describe(tied, targets, calibrate(tied, targets, 0))["far"] == 0
    assert describe(tied, targets, 1)["eer"] == 0.5



def test_small_end_to_end_training_evaluation_and_provenance(tmp_path):
    from cancelable.pipeline import train, attack, evaluate
    rng = np.random.default_rng(19)
    identities = np.repeat(np.arange(20), 3)
    centers = rng.normal(size=(20, 32))
    embeddings = normalize(centers[identities] + 0.15*rng.normal(size=(60, 32)))
    np.save(tmp_path / "embeddings.npy", embeddings)
    np.save(tmp_path / "labels.npy", identities)
    manifest = tmp_path / "datasets.json"
    write_json(manifest, {"datasets": [{"name": "synthetic", "embeddings": "embeddings.npy",
                                       "labels": {"mode": "file", "path": "labels.npy"}}]})
    output = tmp_path / "run"
    report = train(manifest, "synthetic", output, epochs=2, steps=3, projection_dim=16)
    assert report["protected_test"]["genuine_pairs"] > 0
    assert report["projection_only_test"]["eer"] >= 0
    assert (output / "evaluation.png").is_file()
    attack_report = attack(manifest, output / "model.pt", output / "attack.json", iterations=2, samples=2)
    assert len(set(identities[attack_report["target_rows"]])) == 2
    changed = embeddings.copy()
    changed[0, 0] += 0.1
    np.save(tmp_path / "embeddings.npy", changed)
    with pytest.raises(ValueError, match="changed since training"):
        evaluate(manifest, output / "model.pt", output)


