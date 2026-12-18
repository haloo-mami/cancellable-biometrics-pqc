"""Guard rails for the torch-free sketch mirror and the sketch-aware objective.

``cancelable/sketch.py`` re-implements sketch mathematics that already exists in
``cancelable/tagged.py``, so that evaluation harnesses can run without torch.
Duplicated maths silently drifts apart, so these tests assert the two agree
byte-for-byte on hyperplanes, context bytes, block packing and sector folding.

The second group checks the sketch-aware loss: that it reduces to the documented
``(1 - theta/pi)**w`` identity, that gradients flow, and that selecting
``loss_mode="cosine"`` reproduces the original objective exactly so the default
training path is unchanged.
"""
import hashlib

import numpy as np
import pytest

from cancelable.sketch import (bit_error_stats, canonical, centroid, context_bytes,
                               experiment_key, hyperplanes, pack_blocks, sector_fold,
                               sign_bits)

CONTEXT = {"application": "mirror-test", "handle": "a" * 32, "version": 1,
           "model_sha256": hashlib.sha256(b"model").hexdigest()}


def _keys():
    return experiment_key(7, "mirror:transform"), experiment_key(7, "mirror:nonce")


def test_context_bytes_match_tagged():
    tagged = pytest.importorskip("cancelable.tagged")
    assert context_bytes(CONTEXT) == tagged.TaggedProtector.context_bytes(CONTEXT)


def test_canonical_matches_tagged():
    tagged = pytest.importorskip("cancelable.tagged")
    value = {"b": 1, "a": [2, 3], "c": "x"}
    assert canonical(value) == tagged.canonical(value)


def test_hyperplanes_match_tagged_bytewise():
    tagged = pytest.importorskip("cancelable.tagged")
    key, nonce = _keys()
    mine = hyperplanes(key, nonce, context_bytes(CONTEXT), 64, 128)
    theirs = tagged.hyperplanes(key, nonce, context_bytes(CONTEXT), 64, 128)
    assert mine.dtype == theirs.dtype
    assert mine.shape == theirs.shape
    assert mine.tobytes() == theirs.tobytes()


def test_hyperplane_columns_are_unit_norm():
    key, nonce = _keys()
    matrix = hyperplanes(key, nonce, context_bytes(CONTEXT), 32, 64)
    assert np.allclose(np.linalg.norm(matrix, axis=0), 1.0, atol=1e-5)


def test_hyperplanes_depend_on_key_nonce_and_context():
    key, nonce = _keys()
    base = hyperplanes(key, nonce, context_bytes(CONTEXT), 32, 64).tobytes()
    other_key = experiment_key(8, "mirror:transform")
    other_nonce = experiment_key(8, "mirror:nonce")
    other_context = dict(CONTEXT, application="different")
    assert hyperplanes(other_key, nonce, context_bytes(CONTEXT), 32, 64).tobytes() != base
    assert hyperplanes(key, other_nonce, context_bytes(CONTEXT), 32, 64).tobytes() != base
    assert hyperplanes(key, nonce, context_bytes(other_context), 32, 64).tobytes() != base


def test_hyperplanes_reject_wrong_sized_material():
    with pytest.raises(ValueError):
        hyperplanes(b"short", experiment_key(1, "n"), context_bytes(CONTEXT), 8, 8)
    with pytest.raises(ValueError):
        hyperplanes(experiment_key(1, "k"), b"short", context_bytes(CONTEXT), 8, 8)


def test_experiment_key_matches_pipeline():
    pipeline = pytest.importorskip("cancelable.pipeline")
    assert experiment_key(42, "demo") == pipeline.experiment_key(42, "demo")


def test_pack_blocks_matches_codes_from_features():
    tagged = pytest.importorskip("cancelable.tagged")
    model_module = pytest.importorskip("cancelable.model")
    # TaggedConfig.validate requires at least 32 blocks.
    blocks, bits_per_block, dimension = 32, 8, 32
    config = tagged.TaggedConfig(blocks=blocks, bits_per_block=bits_per_block,
                                 feature_source="embedding")
    model = model_module.Protector(model_module.ModelConfig(input_dim=dimension,
                                                            projection_dim=dimension))
    protector = tagged.TaggedProtector(model, config)
    key, nonce = _keys()
    rng = np.random.default_rng(3)
    features = rng.standard_normal((5, dimension)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    theirs = protector.codes_from_features(features, key, nonce, CONTEXT)
    matrix = hyperplanes(key, nonce, context_bytes(CONTEXT), dimension, blocks * bits_per_block)
    mine = pack_blocks(sign_bits(features, matrix), blocks, bits_per_block)
    assert np.array_equal(mine, theirs)


def test_sector_fold_matches_tagged():
    tagged = pytest.importorskip("cancelable.tagged")
    model_module = pytest.importorskip("cancelable.model")
    config = tagged.TaggedConfig(blocks=32, bits_per_block=8, sector_size=2,
                                 feature_source="embedding")
    model = model_module.Protector(model_module.ModelConfig(input_dim=16, projection_dim=16))
    protector = tagged.TaggedProtector(model, config)
    codes = np.random.default_rng(5).integers(0, 256, size=(4, 32), dtype=np.uint8)
    assert np.array_equal(sector_fold(codes, 2), protector.sector_fold(codes))


def test_sector_fold_identity_and_validation():
    codes = np.arange(8, dtype=np.uint8).reshape(1, 8)
    assert np.array_equal(sector_fold(codes, 1), codes)
    with pytest.raises(ValueError):
        sector_fold(codes, 3)
    with pytest.raises(ValueError):
        sector_fold(codes, 0)


def test_centroid_is_unit_norm_and_order_independent():
    rng = np.random.default_rng(11)
    rows = rng.standard_normal((4, 12)).astype(np.float32)
    first = centroid(rows)
    assert np.isclose(np.linalg.norm(first), 1.0, atol=1e-5)
    assert np.allclose(first, centroid(rows[::-1]), atol=1e-6)


def test_bit_error_stats_on_identical_bits():
    bits = np.array([[True, False, True, True, False, True, False, False]])
    stats = bit_error_stats(bits[0], bits, blocks=1, bits_per_block=8)
    assert stats["bit_error_rate"] == 0.0
    assert stats["block_match_observed"] == 1.0
    assert stats["block_match_iid_prediction"] == 1.0
    assert stats["genuine_probes"] == 1


def test_bit_error_stats_counts_disagreements():
    reference = np.zeros(8, dtype=bool)
    probe = np.zeros((1, 8), dtype=bool)
    probe[0, :2] = True
    stats = bit_error_stats(reference, probe, blocks=2, bits_per_block=4)
    assert stats["bit_error_rate"] == pytest.approx(0.25)
    # First block of four bits carries both flips, second block is untouched.
    assert stats["block_match_observed"] == pytest.approx(0.5)
    assert stats["block_match_iid_prediction"] == pytest.approx(0.75 ** 4)
    assert stats["bits_compared"] == 8


def test_bit_error_stats_rejects_bad_shapes():
    with pytest.raises(ValueError):
        bit_error_stats(np.zeros(8, dtype=bool), np.zeros((1, 7), dtype=bool), 2, 4)
    with pytest.raises(ValueError):
        bit_error_stats(np.zeros(8, dtype=bool), np.zeros((0, 8), dtype=bool), 2, 4)


# --- sketch-aware objective ------------------------------------------------

def test_block_match_probability_matches_closed_form():
    """Exact on the interior; the endpoints are governed by the gradient clamp."""
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import block_match_probability
    angles = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float64) * np.pi
    cosines = torch.tensor(np.cos(angles), dtype=torch.float64)
    for width in (1, 4, 8):
        got = block_match_probability(cosines, width).numpy()
        expected = (1 - angles / np.pi) ** width
        assert np.allclose(got, expected, atol=1e-6)


def test_block_match_probability_clamp_effect_at_identity_is_small():
    """arccos has infinite slope at +/-1, so cosines are clamped by _COS_EPS.

    The clamp caps the objective slightly below 1 for a perfectly aligned pair.
    That is deliberate: it keeps float32 gradients finite. The cap must stay
    small enough not to distort training, and real genuine cosines (~0.9) sit
    far away from it.
    """
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import _COS_EPS, block_match_probability
    identical = block_match_probability(torch.ones(1, dtype=torch.float64), 8).item()
    bound = (1 - np.arccos(1 - _COS_EPS) / np.pi) ** 8
    assert identical == pytest.approx(bound, rel=1e-9)
    assert 0.95 < identical <= 1.0
    opposite = block_match_probability(-torch.ones(1, dtype=torch.float64), 8).item()
    assert opposite < 1e-6


def test_block_match_probability_is_monotone_and_bounded():
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import block_match_probability
    cosines = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64)
    values = block_match_probability(cosines, 8).numpy()
    assert np.all(np.diff(values) >= -1e-9)
    assert values.min() >= 0.0 and values.max() <= 1.0


def test_block_match_probability_gradient_is_finite_at_endpoints():
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import block_match_probability
    cosines = torch.tensor([-1.0, 1.0], dtype=torch.float64, requires_grad=True)
    block_match_probability(cosines, 8).sum().backward()
    assert torch.isfinite(cosines.grad).all()


def test_block_match_probability_rejects_bad_width():
    pytest.importorskip("torch")
    import torch
    from cancelable.sketch_loss import block_match_probability
    with pytest.raises(ValueError):
        block_match_probability(torch.zeros(2), 0)


def _pair_batch(torch, identities=(0, 0, 1, 1)):
    rng = np.random.default_rng(17)
    n = len(identities)
    original = torch.tensor(rng.standard_normal((2 * n, 6)), dtype=torch.float32)
    protected = torch.tensor(rng.standard_normal((2 * n, 6)), dtype=torch.float32,
                             requires_grad=True)
    ids = torch.tensor(list(identities) * 2)
    keys = torch.cat((torch.zeros(n), torch.ones(n)))
    return original, protected, ids, keys


def test_sketch_losses_are_finite_and_differentiable():
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import sketch_losses
    original, protected, ids, keys = _pair_batch(torch)
    losses = sketch_losses(original, protected, ids, keys, bits_per_block=8)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert protected.grad is not None and torch.isfinite(protected.grad).all()
    assert protected.grad.abs().sum() > 0


def test_sketch_loss_genuine_term_prefers_aligned_pairs():
    """The genuine term must fall as same-identity, same-key pairs align.

    Asserted on ``genuine_block_shortfall`` rather than ``total``: the total also
    carries the cross-key term, and a synthetic batch that reuses one vector
    under both keys makes that term maximal, which would mask the effect under
    test. Real training sees different vectors per key.
    """
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import sketch_losses
    ids = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    keys = torch.cat((torch.zeros(4), torch.ones(4)))
    base = torch.tensor(np.eye(4, 6)[[0, 0, 1, 1, 0, 0, 1, 1]], dtype=torch.float32)
    aligned = sketch_losses(base, base, ids, keys, bits_per_block=8)
    noisy = base + torch.tensor(np.random.default_rng(2).standard_normal(base.shape) * 0.6,
                                dtype=torch.float32)
    perturbed = sketch_losses(base, noisy, ids, keys, bits_per_block=8)
    assert float(aligned["genuine_block_shortfall"]) < float(perturbed["genuine_block_shortfall"])
    assert float(aligned["mean_genuine_block_match"]) > float(perturbed["mean_genuine_block_match"])


def test_losses_for_mode_cosine_reproduces_four_losses():
    torch = pytest.importorskip("torch")
    from cancelable.model import four_losses
    from cancelable.sketch_loss import losses_for_mode
    original, protected, ids, keys = _pair_batch(torch)
    expected = four_losses(original, protected, ids, keys)
    got = losses_for_mode("cosine", original, protected, ids, keys)
    assert set(got) == set(expected)
    for name, value in expected.items():
        assert float(got[name].detach()) == pytest.approx(float(value.detach()))


def test_losses_for_mode_combined_has_both_components():
    torch = pytest.importorskip("torch")
    from cancelable.sketch_loss import losses_for_mode
    original, protected, ids, keys = _pair_batch(torch)
    got = losses_for_mode("combined", original, protected, ids, keys)
    assert "cosine_total" in got and "sketch_total" in got
    assert torch.isfinite(got["total"])


def test_losses_for_mode_rejects_unknown_mode():
    pytest.importorskip("torch")
    from cancelable.sketch_loss import losses_for_mode
    original, protected, ids, keys = _pair_batch(pytest.importorskip("torch"))
    with pytest.raises(ValueError):
        losses_for_mode("nonsense", original, protected, ids, keys)


def test_train_rejects_bad_loss_mode():
    pytest.importorskip("torch")
    from cancelable.pipeline import train
    with pytest.raises(ValueError):
        train("datasets.json", "whatever", "unused-output", loss_mode="nope")
