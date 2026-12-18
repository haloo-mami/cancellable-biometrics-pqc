"""Security regressions are implementation evidence, not cryptographic proofs."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from cancelable.cli import main
from cancelable.data import normalize
from cancelable.model import ModelConfig, Protector
from cancelable.tagged import TaggedConfig, TaggedProtector, centroid
from cancelable.tagged_pipeline import sector_parity_loss, attack_both_keys, audit_attacks, attack_report_text
from cancelable.template_secret import EXTERNAL, LOCAL, PEPPER_ENV


@pytest.mark.parametrize("sector_size", [2, 3, 4])
def test_parity_objective_matches_exact_xor(sector_size):
    config = TaggedConfig(blocks=96, bits_per_block=3, sector_size=sector_size)
    rng = np.random.default_rng(21)
    blocks = rng.integers(0, 8, size=(1, config.blocks), dtype=np.uint8)
    sectors = np.bitwise_xor.reduce(blocks.reshape(1, config.num_tags, sector_size), axis=2)[0]
    bits = ((blocks[..., None] >> np.arange(3)) & 1).astype(np.float32)
    logits = torch.from_numpy((2*bits-1).reshape(1, -1)*10).requires_grad_()
    assert sector_parity_loss(logits, sectors, config).item() < 1e-6
    wrong = sectors ^ np.uint8(7)
    assert sector_parity_loss(logits, wrong, config).item() > 10
    soft = (logits.detach()/20).requires_grad_()
    sector_parity_loss(soft, sectors, config).backward()
    assert torch.isfinite(soft.grad).all() and soft.grad.abs().sum() > 0


@pytest.fixture
def attack_case():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    model = Protector(ModelConfig(input_dim=8, projection_dim=8, hidden=16, steps=2))
    model.eval()
    config = TaggedConfig(blocks=32, bits_per_block=1, enrollment_impressions=3,
                          feature_source="projection", sector_size=2)
    rng = np.random.default_rng(19)
    enrollment = normalize(rng.normal(size=(3, 8)))
    context = {"application": "test", "handle": "target", "version": 1, "model_sha256": "model"}
    return model, config, enrollment, context


def test_full_compromise_sector_attack_finds_accepted_substitute(attack_case):
    model, config, enrollment, context = attack_case
    parameters_before = {k: v.clone() for k, v in model.state_dict().items()}
    result = attack_both_keys(model, config, enrollment, b"t"*32, b"k"*32, b"n"*32,
                             context, threshold=0.75, iterations=120, restarts=4)
    assert result["protected_match_success"] and result["score"] >= 0.75
    assert result["score"] > result["random_baseline_score"]
    assert result["sector_codes_recovered"] and not result["block_codes_recovered"]
    assert result["optimization_steps"] == 480
    assert result["combinations_per_sector"] == 2
    assert result["attack"] == "sector-parity-gradient"
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, parameters_before[name], rtol=0, atol=0)
    assert all(p.requires_grad and p.grad is None for p in model.parameters())


@pytest.mark.parametrize("protection", [LOCAL, EXTERNAL])
def test_folded_audit_never_claims_irreversibility(attack_case, protection):
    model, config, enrollment, _ = attack_case
    config = replace(config, enrollment_impressions=1)
    report = audit_attacks(model, config, enrollment, np.arange(3), 19, "model", 0.75,
                          iterations=2, protection=protection,
                          pepper=b"p"*32 if protection == EXTERNAL else None)
    assert report["irreversible"] is False
    assert report["security_assurance"]["fully_irreversible"] is False
    outcomes = report["all_secrets_compromised"]["outcomes"]
    assert all(r["iterations"] == 2 and r["optimization_steps"] == 6 for r in outcomes)
    assert "blocked" not in attack_report_text(report).lower()
    assert "proof" in attack_report_text(report).lower()
    if protection == EXTERNAL:
        assert report["both_keys_compromised"]["success_rate"] is None
        assert report["both_keys_compromised"]["block_enumeration_recovery_rate"] == 0


@pytest.mark.parametrize("sector_size", [1, 2])
def test_external_secret_boundary_applies_with_and_without_folding(attack_case, sector_size):
    model, config, enrollment, context = attack_case
    config = replace(config, sector_size=sector_size)
    protector = TaggedProtector(model, config, EXTERNAL, b"p"*32)
    record = protector.protect(centroid(enrollment), b"t"*32, b"s"*32, b"n"*32, context)
    with pytest.raises(ValueError, match="does not decode"):
        protector.recover_codes_with_tag_key(record, b"s"*32)
    effective = protector.effective_tag_key(b"s"*32, b"n"*32, context)
    blocks = protector.codes(centroid(enrollment)[None], b"t"*32, b"n"*32, context)
    expected = protector.sector_fold(blocks)[0] if sector_size > 1 else blocks[0]
    np.testing.assert_array_equal(protector.recover_codes_with_tag_key(record, effective), expected)
    assert protector.security_assurance["fully_irreversible"] is False


def test_secure_run_cannot_fall_back_to_local_mode(tmp_path, monkeypatch):
    monkeypatch.delenv(PEPPER_ENV, raising=False)
    with pytest.raises(ValueError, match=PEPPER_ENV):
        main(["secure-run", "--manifest", str(tmp_path/"absent.json"),
              "--output", str(tmp_path/"results")])
    assert not (tmp_path/"results").exists()
    assert not (tmp_path/"absent.json").exists()
