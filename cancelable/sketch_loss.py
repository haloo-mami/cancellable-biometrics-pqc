"""Sketch-aware training objective for the keyed transform.

The problem this fixes
----------------------
``model.four_losses`` trains the transform on *cosine similarity*: genuine pairs
are pulled together and impostor pairs pushed apart in continuous space. But the
deployed template is a discrete LSH sketch, and the matcher scores the fraction
of whole blocks that agree. A block of ``w`` bits contributes only when all
``w`` sign bits agree, so the quantity that is actually reported is

    S(theta) = (1 - theta / pi) ** w

where ``theta`` is the angle between the two transformed vectors. This is the
Goemans-Williamson / sim-hash collision probability raised to the block width,
and it is already stated as the "accuracy geometry" result in
``paper/README.md`` -- it was simply never used as a training signal.

Training on cosine while reporting ``S(theta)`` is a train/test mismatch, and it
matters because ``S`` is strongly non-linear in ``theta``. With ``w = 8`` a pair
at ``theta = 0.1*pi`` scores 0.43 while a pair at ``theta = 0.3*pi`` scores
0.058. Operating-point FRR is therefore dominated by the worst genuine pairs,
whereas a mean-cosine objective spreads its gradient evenly over all pairs. The
``w``-th power in the objective below reweights the gradient toward exactly the
genuine pairs that are about to fail, which is what the reported metric cares
about.

What this is not
----------------
This is an *accuracy* objective. It makes no contribution to inversion
resistance: a differentiable transform remains differentiable for an attacker
who holds the keys, which is precisely how the saved full-secret audit reaches
cosine 0.98 against the enrolled centroid. Nothing here changes that, and it
must not be described as a security improvement.

Cancelability is unaffected: it comes from the key-derived hyperplanes, nonce
and context, none of which this objective touches. The standing invariants in
the plan (cross-application and cross-renewal linkage AUC, lifecycle checks)
must still be re-measured after any retraining, because the transform changed.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

# arccos has unbounded derivative at +/-1, so cosines are clamped inside this
# margin before the angle is taken. 1e-4 keeps float32 gradients finite without
# materially moving the angle (arccos(1-1e-4) ~= 0.014 rad).
_COS_EPS = 1e-4


def block_match_probability(cosine, bits_per_block):
    """Expected fraction of agreeing blocks for an ideal independent-bit sketch.

    ``(1 - theta/pi) ** w`` with ``theta = arccos(cosine)``. Differentiable in
    ``cosine``. The independent-bit idealisation is an approximation; the gap
    against reality is measured by ``cancelable.sketch.bit_error_stats``.
    """
    if bits_per_block < 1:
        raise ValueError("bits_per_block must be positive.")
    safe = cosine.clamp(-1.0 + _COS_EPS, 1.0 - _COS_EPS)
    agreement = 1.0 - torch.arccos(safe) / math.pi
    return agreement.clamp_min(0.0) ** bits_per_block


def sketch_losses(original, protected, identities, key_ids, bits_per_block=8,
                  impostor_weight=1.0, cross_key_weight=1.0, margin=0.3):
    """Block-match objective over the pair structure used by ``four_losses``.

    Terms, all computed on the protected (transformed) vectors:

    ``genuine``      1 - E[S(theta)] over same-identity, same-key pairs. Drives
                     the expected match fraction of real probes upward.
    ``impostor``     E[S(theta)] over different-identity, same-key pairs. Drives
                     false-accept block agreement downward.
    ``cross_key``    E[S(theta)] over same-identity, different-key pairs. Keeps
                     renewals from agreeing at block level; this is the sketch
                     analogue of the cosine unlinkability term.
    ``anchor``       A small cosine hinge retained from the original objective so
                     that impostor geometry cannot collapse while block scores
                     happen to look acceptable. Without it the arccos gradient
                     near-orthogonal pairs is very flat and training can drift.

    Returns a dict with the same ``total`` key as ``four_losses`` so training
    code can swap objectives without other changes.
    """
    original = F.normalize(original, dim=-1)
    protected = F.normalize(protected, dim=-1)
    s_prot = protected @ protected.T
    same_id = identities[:, None] == identities[None, :]
    same_key = key_ids[:, None] == key_ids[None, :]
    off_diag = ~torch.eye(len(protected), dtype=torch.bool, device=protected.device)
    genuine = same_id & same_key & off_diag
    impostor = ~same_id & same_key & off_diag
    different_key = same_id & ~same_key & off_diag
    mismatch = ~same_id & ~same_key & off_diag

    def mean_mask(values, mask):
        return values[mask].mean() if mask.any() else values.sum() * 0

    block = block_match_probability(s_prot, bits_per_block)
    genuine_term = 1.0 - mean_mask(block, genuine) if genuine.any() else s_prot.sum() * 0
    impostor_term = mean_mask(block, impostor)
    cross_key_term = mean_mask(block, different_key)
    anchor = (mean_mask(F.relu(s_prot - margin), impostor)
              + mean_mask(F.relu(s_prot - margin), different_key | mismatch))
    total = (genuine_term + impostor_weight * impostor_term
             + cross_key_weight * cross_key_term + anchor)
    return {"genuine_block_shortfall": genuine_term,
            "impostor_block_match": impostor_term,
            "cross_key_block_match": cross_key_term,
            "cosine_anchor": anchor,
            "mean_genuine_block_match": mean_mask(block, genuine).detach() if genuine.any() else total * 0,
            "total": total}


def combined_losses(original, protected, identities, key_ids, bits_per_block=8,
                    sketch_weight=1.0, cosine_weight=1.0, margin=0.3):
    """Original cosine objective plus the sketch objective.

    Useful as the middle rung of an ablation: cosine only (the existing
    ``four_losses``), sketch only (:func:`sketch_losses`), and both. The sketch
    term supplies the operating-point-relevant gradient while the cosine term
    keeps the broad geometry that the existing checkpoints were selected under.
    """
    from .model import four_losses

    cosine = four_losses(original, protected, identities, key_ids, margin=margin)
    sketch = sketch_losses(original, protected, identities, key_ids, bits_per_block,
                           margin=margin)
    merged = {f"cosine_{k}": v for k, v in cosine.items() if k != "total"}
    merged.update({f"sketch_{k}": v for k, v in sketch.items() if k != "total"})
    merged["cosine_total"] = cosine["total"]
    merged["sketch_total"] = sketch["total"]
    merged["total"] = cosine_weight * cosine["total"] + sketch_weight * sketch["total"]
    return merged


LOSS_MODES = ("cosine", "sketch", "combined")


def losses_for_mode(mode, original, protected, identities, key_ids, bits_per_block=8, margin=0.3):
    """Dispatch to the requested objective. ``cosine`` reproduces existing behaviour."""
    if mode == "cosine":
        from .model import four_losses
        return four_losses(original, protected, identities, key_ids, margin=margin)
    if mode == "sketch":
        return sketch_losses(original, protected, identities, key_ids, bits_per_block, margin=margin)
    if mode == "combined":
        return combined_losses(original, protected, identities, key_ids, bits_per_block,
                               margin=margin)
    raise ValueError(f"loss mode must be one of {LOSS_MODES}; got {mode!r}")
