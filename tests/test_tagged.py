import copy
import json
import os

import numpy as np
import pytest
import torch

from cancelable.data import normalize, digest_file, write_json
from cancelable.model import Protector, ModelConfig
from cancelable.secret_store import SecretStore
from cancelable.tagged import TaggedProtector, TaggedConfig, centroid
from cancelable.tagged_vault import TaggedVault
from cancelable.template_secret import EXTERNAL, PEPPER_ENV, pepper_id, policy_protection


@pytest.fixture
def setup(tmp_path, monkeypatch):
    if os.name != "nt":
        from cryptography.fernet import Fernet
        monkeypatch.setenv("CANCELABLE_SECRET_STORE_KEY", Fernet.generate_key().decode())
    torch.set_num_threads(2)
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    model = Protector(ModelConfig(input_dim=32, projection_dim=16, hidden=32, steps=5))
    model.fit_projection(normalize(rng.normal(size=(80, 32))))
    model.eval()
    checkpoint = tmp_path/"model.pt"
    model.save(checkpoint, {})
    config = TaggedConfig(blocks=64, bits_per_block=4, enrollment_impressions=3)
    policy = tmp_path/"policy.json"
    write_json(policy, {"model_sha256": digest_file(checkpoint), "config": config.__dict__, "threshold": 0.5})
    center = rng.normal(size=32)
    enrollment = normalize(center + 0.005*rng.normal(size=(3, 32)))
    return model, config, enrollment, checkpoint, policy, tmp_path


def test_tags_reproduce_and_store_no_float_or_binary_sketch(setup):
    model, config, enrollment, *_ = setup
    protector = TaggedProtector(model, config)
    key, tag_key, nonce = b"a"*32, b"b"*32, b"c"*32
    context = {"application": "app", "handle": "pseudonym", "version": 1, "model_sha256": "model"}
    center = centroid(enrollment)
    first = protector.protect(center, key, tag_key, nonce, context)
    second = protector.protect(center, key, tag_key, nonce, context)
    assert first == second and protector.score(first, second) == 1
    assert {"embedding", "template", "codes", "transform_key", "tag_key"}.isdisjoint(first)
    different = protector.protect(center, key, b"z"*32, nonce, context)
    assert protector.score(first, different) == 0


def test_adaptive_attack_can_enumerate_blocks_if_tag_key_leaks(setup):
    model, config, enrollment, *_ = setup
    protector = TaggedProtector(model, config)
    key, tag_key, nonce = b"a"*32, b"b"*32, b"c"*32
    context = {"application": "app", "handle": "pseudonym", "version": 1, "model_sha256": "model"}
    center = centroid(enrollment)
    record = protector.protect(center, key, tag_key, nonce, context)
    codes = protector.codes(center[None, :], key, nonce, context)[0]
    np.testing.assert_array_equal(codes, protector.recover_codes_with_tag_key(record, tag_key))
    with pytest.raises(ValueError, match="does not decode"):
        protector.recover_codes_with_tag_key(record, b"z"*32)


def test_encrypted_secret_store_and_persistence(setup):
    _, _, _, _, _, tmp_path = setup
    store = SecretStore(tmp_path/"keys.bin")
    value = {"credential": "actual-secret-value"}
    store.save(value)
    assert SecretStore(store.path).load() == value
    assert b"actual-secret-value" not in store.path.read_bytes()


def test_authenticated_challenges_are_single_use_and_bound_to_payload(setup):
    _, _, enrollment, model, policy, tmp_path = setup
    vault = TaggedVault(tmp_path/"vault", model, policy)
    exported = vault.enroll("alice", enrollment)
    probe = centroid(enrollment)
    assert vault.verify("alice", probe)["accepted"]
    assert not vault.verify_protected("alice", exported["protected_template"])["accepted"]
    response = vault.make_response("alice", probe, vault.issue_challenge("alice"))
    assert vault.verify_response("alice", response)["accepted"]
    assert not vault.verify_response("alice", response)["accepted"]
    response = vault.make_response("alice", probe, vault.issue_challenge("alice"))
    changed = copy.deepcopy(response)
    changed["query"]["tags"][0] = "00"*32
    assert vault.verify_response("alice", changed)["reason"] == "unauthenticated_query"
    assert not vault.verify_response("alice", response)["accepted"]
    expired = vault.make_response("alice", probe, vault.issue_challenge("alice", lifetime_seconds=-1))
    assert not vault.verify_response("alice", expired)["accepted"]


def test_revocation_rotation_and_registry_integrity(setup):
    _, _, enrollment, model, policy, tmp_path = setup
    vault = TaggedVault(tmp_path/"vault", model, policy)
    old = vault.enroll("alice", enrollment)
    pending = vault.make_response("alice", centroid(enrollment), vault.issue_challenge("alice"))
    new = vault.rotate("alice", enrollment)
    assert new["version"] == old["version"]+1
    assert old["protected_template"]["tags"] != new["protected_template"]["tags"]
    assert not vault.verify_response("alice", pending)["accepted"]
    assert not vault.verify("alice", centroid(enrollment), version=old["version"])["accepted"]
    restarted = TaggedVault(tmp_path/"vault", model, policy)
    assert restarted.verify("alice", centroid(enrollment))["accepted"]
    active = restarted.active("alice")
    active["threshold"] = 0
    assert restarted.verify("alice", centroid(enrollment))["reason"] == "invalid_enrollment_record"
    restarted = TaggedVault(tmp_path/"vault", model, policy)
    restarted.revoke("alice")
    assert not restarted.verify("alice", centroid(enrollment))["accepted"]
    assert restarted.transform_store.load() == {} and restarted.tag_store.load() == {}


def test_invalid_reenrollment_preserves_active_enrollment(setup):
    _, _, enrollment, model, policy, tmp_path = setup
    vault = TaggedVault(tmp_path/"vault", model, policy)
    vault.enroll("alice", enrollment)
    with pytest.raises(ValueError):
        vault.rotate("alice", np.zeros((3, 32)))
    with pytest.raises(ValueError):
        vault.rotate("alice", np.repeat(enrollment[:1], 3, axis=0))
    assert vault.verify("alice", centroid(enrollment))["accepted"]


def test_policy_and_application_mismatch_are_rejected(setup):
    _, _, enrollment, model, policy, tmp_path = setup
    vault = TaggedVault(tmp_path/"vault", model, policy)
    vault.enroll("alice", enrollment)
    with pytest.raises(ValueError, match="another application"):
        TaggedVault(tmp_path/"vault", model, policy, application="other-app")
    changed = json.loads(policy.read_text())
    changed["model_sha256"] = "different"
    write_json(tmp_path/"wrong-policy.json", changed)
    with pytest.raises(ValueError, match="different model"):
        TaggedVault(tmp_path/"vault", model, tmp_path/"wrong-policy.json")


def test_external_pepper_preserves_matching_and_blocks_local_seed_enumeration(setup):
    model, config, enrollment, *_ = setup
    pepper, seed, transform_key, nonce = b"p"*32, b"s"*32, b"t"*32, b"n"*32
    context = {"application": "app", "handle": "alice", "version": 1, "model_sha256": "model"}
    original = TaggedProtector(model, config)
    protected = TaggedProtector(model, config, EXTERNAL, pepper)
    center = centroid(enrollment)
    query = enrollment[0]
    old_records = [original.protect(x, transform_key, seed, nonce, context) for x in (center, query)]
    new_records = [protected.protect(x, transform_key, seed, nonce, context) for x in (center, query)]
    assert original.score(*old_records) == protected.score(*new_records)
    assert old_records[0]["tags"] != new_records[0]["tags"]
    with pytest.raises(ValueError, match="does not decode"):
        protected.recover_codes_with_tag_key(new_records[0], seed)
    effective_key = protected.effective_tag_key(seed, nonce, context)
    np.testing.assert_array_equal(protected.codes(center[None], transform_key, nonce, context)[0],
                                  protected.recover_codes_with_tag_key(new_records[0], effective_key))
    assert protected.effective_tag_key(seed, nonce, dict(context, version=2)) != effective_key
    assert protected.effective_tag_key(seed, nonce, dict(context, application="other")) != effective_key
    with pytest.raises(ValueError, match="scheme"):
        original.validate_record(new_records[0])
    wrong = TaggedProtector(model, config, EXTERNAL, b"q"*32)
    assert protected.tags_for_codes(np.zeros(config.blocks), seed, nonce, context) != wrong.tags_for_codes(np.zeros(config.blocks), seed, nonce, context)
    with pytest.raises(ValueError, match="matching external pepper"):
        wrong.validate_record(new_records[0])


def external_policy(policy_path, monkeypatch):
    pepper = b"p"*32
    monkeypatch.setenv(PEPPER_ENV, pepper.hex())
    policy = json.loads(policy_path.read_text())
    policy.update(scheme="key-conditioned-tagged-lsh-peppered-v2",
                  protection={"mode": EXTERNAL, "pepper_id": pepper_id(pepper)})
    write_json(policy_path, policy)
    return pepper


def test_external_vault_persistence_authentication_and_revocation(setup, monkeypatch):
    _, _, enrollment, model, policy, tmp_path = setup
    pepper = external_policy(policy, monkeypatch)
    vault = TaggedVault(tmp_path/"vault", model, policy)
    first = vault.enroll("alice", enrollment)
    probe = centroid(enrollment)
    assert vault.verify("alice", probe)["accepted"]
    record = vault.active("alice")
    local_seed = bytes.fromhex(vault.tag_keys[record["key_id"]])
    effective_key = vault._authentication_key(record)
    serialized = vault.registry_path.read_text()
    assert pepper.hex() not in serialized and effective_key.hex() not in serialized
    for store in (vault.transform_store, vault.tag_store):
        values = json.dumps(store.load())
        assert pepper.hex() not in values and effective_key.hex() not in values
    response = vault.make_response("alice", probe, vault.issue_challenge("alice"))
    response["proof"] = vault._proof(local_seed, response["challenge"], response["query"])
    assert vault.verify_response("alice", response)["reason"] == "unauthenticated_query"
    response = vault.make_response("alice", probe, vault.issue_challenge("alice"))
    assert vault.verify_response("alice", response)["accepted"]
    assert not vault.verify_response("alice", response)["accepted"]
    restarted = TaggedVault(tmp_path/"vault", model, policy)
    active = restarted.active("alice")
    active["threshold"] = 0
    active["record_auth"] = restarted._record_auth("alice", active, local_seed)
    assert restarted.verify("alice", probe)["reason"] == "invalid_enrollment_record"
    restarted = TaggedVault(tmp_path/"vault", model, policy)
    old_key_id = restarted.active("alice")["key_id"]
    renewed = restarted.rotate("alice", enrollment)
    assert renewed["version"] == 2 and first["protected_template"]["tags"] != renewed["protected_template"]["tags"]
    assert old_key_id not in restarted.tag_store.load() and old_key_id not in restarted.transform_store.load()
    assert not restarted.verify("alice", probe, version=1)["accepted"]
    assert TaggedVault(tmp_path/"vault", model, policy).verify("alice", probe)["accepted"]
    restarted.revoke("alice")
    assert not restarted.verify("alice", probe)["accepted"]


def test_external_policy_fails_closed_without_changing_vault(setup, monkeypatch):
    _, _, enrollment, model, policy, tmp_path = setup
    external_policy(policy, monkeypatch)
    vault = TaggedVault(tmp_path/"vault", model, policy)
    vault.enroll("alice", enrollment)
    before = {str(path): path.read_bytes() for path in vault.directory.rglob("*") if path.is_file()}
    monkeypatch.delenv(PEPPER_ENV)
    with pytest.raises(ValueError, match=PEPPER_ENV):
        TaggedVault(vault.directory, model, policy)
    monkeypatch.setenv(PEPPER_ENV, "ab"*32)
    with pytest.raises(ValueError, match="does not match"):
        TaggedVault(vault.directory, model, policy)
    downgraded = json.loads(policy.read_text())
    downgraded.pop("protection")
    with pytest.raises(ValueError, match="requires protection"):
        policy_protection(downgraded)
    downgraded["scheme"] = "key-conditioned-tagged-lsh-v1"
    write_json(tmp_path/"downgraded.json", downgraded)
    with pytest.raises(ValueError, match="protection mode"):
        TaggedVault(vault.directory, model, tmp_path/"downgraded.json")
    assert before == {str(path): path.read_bytes() for path in vault.directory.rglob("*") if path.is_file()}


@pytest.mark.parametrize("value", ["", "ab"*31, "g"*64, "aa "*21+"a"])
def test_invalid_external_secret_is_rejected_without_persisting_it(setup, monkeypatch, value):
    model, config, *_ = setup
    monkeypatch.setenv(PEPPER_ENV, value)
    with pytest.raises(ValueError, match=PEPPER_ENV):
        TaggedProtector(model, config, EXTERNAL)


# ---- Sector XOR-fold behavior tests (not an irreversibility proof) ----

@pytest.fixture
def irreversible_setup(tmp_path, monkeypatch):
    """Setup with sector_size=4 for irreversible mode testing."""
    if os.name != "nt":
        from cryptography.fernet import Fernet
        monkeypatch.setenv("CANCELABLE_SECRET_STORE_KEY", Fernet.generate_key().decode())
    torch.set_num_threads(2)
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    model = Protector(ModelConfig(input_dim=32, projection_dim=16, hidden=32, steps=5))
    model.fit_projection(normalize(rng.normal(size=(80, 32))))
    model.eval()
    checkpoint = tmp_path/"model.pt"
    model.save(checkpoint, {})
    config = TaggedConfig(blocks=64, bits_per_block=4, enrollment_impressions=3, sector_size=4)
    policy = tmp_path/"policy.json"
    from dataclasses import asdict
    write_json(policy, {"scheme": "key-conditioned-tagged-lsh-irreversible-v3",
                        "model_sha256": digest_file(checkpoint),
                        "config": asdict(config), "threshold": 0.4})
    center = rng.normal(size=32)
    enrollment = normalize(center + 0.005*rng.normal(size=(3, 32)))
    return model, config, enrollment, checkpoint, policy, tmp_path


def test_sector_fold_is_many_to_one(irreversible_setup):
    """The XOR fold maps many distinct block-code arrays to the same sector code."""
    model, config, enrollment, *_ = irreversible_setup
    protector = TaggedProtector(model, config)
    # Two different block-code arrays that XOR-fold to the same result.
    codes_a = np.array([1, 2, 3, 0] * 16, dtype=np.uint8)  # XOR = 1^2^3^0 = 0
    codes_b = np.array([0, 0, 0, 0] * 16, dtype=np.uint8)  # XOR = 0^0^0^0 = 0
    sector_a = protector.sector_fold(codes_a.reshape(1, -1))[0]
    sector_b = protector.sector_fold(codes_b.reshape(1, -1))[0]
    np.testing.assert_array_equal(sector_a, sector_b)
    # But the original block codes differ.
    assert not np.array_equal(codes_a, codes_b)


def test_irreversible_matching_produces_consistent_scores(irreversible_setup):
    """Enrollment and same-centroid query produce a perfect score in irreversible mode."""
    model, config, enrollment, *_ = irreversible_setup
    protector = TaggedProtector(model, config)
    key, tag_key, nonce = b"a"*32, b"b"*32, b"c"*32
    context = {"application": "app", "handle": "h", "version": 1, "model_sha256": "m"}
    center = centroid(enrollment)
    first = protector.protect(center, key, tag_key, nonce, context)
    second = protector.protect(center, key, tag_key, nonce, context)
    assert first == second
    assert protector.score(first, second) == 1.0


def test_irreversible_scheme_identifier(irreversible_setup):
    """Irreversible mode uses the v3 scheme identifier."""
    model, config, enrollment, *_ = irreversible_setup
    protector = TaggedProtector(model, config)
    assert protector.scheme == "key-conditioned-tagged-lsh-irreversible-v3"
    key, tag_key, nonce = b"a"*32, b"b"*32, b"c"*32
    context = {"application": "app", "handle": "h", "version": 1, "model_sha256": "m"}
    record = protector.protect(centroid(enrollment), key, tag_key, nonce, context)
    assert record["scheme"] == "key-conditioned-tagged-lsh-irreversible-v3"
    # Template should have num_tags = blocks // sector_size = 64 // 4 = 16 tags
    assert len(record["tags"]) == 16


def test_irreversible_tag_enumeration_recovers_only_sector_codes(irreversible_setup):
    """With stolen key, only XOR-folded sector codes can be recovered, not individual blocks."""
    model, config, enrollment, *_ = irreversible_setup
    protector = TaggedProtector(model, config)
    key, tag_key, nonce = b"a"*32, b"b"*32, b"c"*32
    context = {"application": "app", "handle": "h", "version": 1, "model_sha256": "m"}
    center = centroid(enrollment)
    record = protector.protect(center, key, tag_key, nonce, context)
    # Get the true block codes and true sector codes.
    true_block_codes = protector.codes(center[None, :], key, nonce, context)[0]
    true_sector_codes = protector.sector_fold(true_block_codes.reshape(1, -1))[0]
    # The attacker recovers sector codes via tag enumeration.
    recovered = protector.recover_codes_with_tag_key(record, tag_key)
    # Recovered values are sector codes, matching the XOR-folded truth.
    np.testing.assert_array_equal(recovered, true_sector_codes)
    # But recovered has only 16 entries (sectors), not 64 (blocks).
    assert len(recovered) == 16
    assert len(true_block_codes) == 64
    # Exhibit a different unconstrained tuple with the same sector output.
    # Changing two blocks by the same XOR mask preserves the folded sector.
    alternative = true_block_codes.copy().reshape(-1, config.sector_size)
    alternative[:, 0] ^= np.uint8(1)
    alternative[:, 1] ^= np.uint8(1)
    np.testing.assert_array_equal(protector.sector_fold(alternative.reshape(1, -1))[0], recovered)
    assert not np.array_equal(alternative.reshape(-1), true_block_codes)
    # This says nothing about whether an attacker can find a matching embedding.
    assert len(recovered) < len(true_block_codes)


def test_wrong_tag_key_still_fails_in_irreversible_mode(irreversible_setup):
    """A wrong key cannot enumerate sector codes."""
    model, config, enrollment, *_ = irreversible_setup
    protector = TaggedProtector(model, config)
    key, tag_key, nonce = b"a"*32, b"b"*32, b"c"*32
    context = {"application": "app", "handle": "h", "version": 1, "model_sha256": "m"}
    record = protector.protect(centroid(enrollment), key, tag_key, nonce, context)
    with pytest.raises(ValueError, match="does not decode"):
        protector.recover_codes_with_tag_key(record, b"z"*32)


def test_irreversible_vault_lifecycle(irreversible_setup):
    """Full vault enrollment, verification, rotation, and revocation in irreversible mode."""
    _, _, enrollment, model_path, policy, tmp_path = irreversible_setup
    vault = TaggedVault(tmp_path/"vault", model_path, policy)
    exported = vault.enroll("alice", enrollment)
    assert exported["version"] == 1
    probe = centroid(enrollment)
    assert vault.verify("alice", probe)["accepted"]
    # Exported templates are not credentials.
    assert not vault.verify_protected("alice", exported["protected_template"])["accepted"]
    # Rotation works.
    renewed = vault.rotate("alice", enrollment)
    assert renewed["version"] == 2
    assert exported["protected_template"]["tags"] != renewed["protected_template"]["tags"]
    assert vault.verify("alice", probe)["accepted"]
    # Revocation works.
    vault.revoke("alice")
    assert not vault.verify("alice", probe)["accepted"]


def test_sector_size_must_divide_blocks():
    """Invalid sector sizes are rejected during config validation."""
    with pytest.raises(ValueError, match="Sector size must"):
        TaggedConfig(blocks=64, bits_per_block=4, sector_size=5).validate()
    with pytest.raises(ValueError, match="Sector size must"):
        TaggedConfig(blocks=64, bits_per_block=4, sector_size=0).validate()
    # Valid sector sizes should pass.
    TaggedConfig(blocks=64, bits_per_block=4, sector_size=1).validate()
    TaggedConfig(blocks=64, bits_per_block=4, sector_size=4).validate()
    TaggedConfig(blocks=64, bits_per_block=4, sector_size=16).validate()


def test_num_tags_property():
    """The num_tags property returns correct values."""
    assert TaggedConfig(blocks=256, bits_per_block=4, sector_size=1).num_tags == 256
    assert TaggedConfig(blocks=256, bits_per_block=4, sector_size=4).num_tags == 64
    assert TaggedConfig(blocks=128, bits_per_block=4, sector_size=8).num_tags == 16
