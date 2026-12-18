"""Torch-free sketch primitives and per-bit error diagnostics.

This module mirrors the sketch mathematics already implemented in
``tagged.py`` *without* importing torch, so that evaluation harnesses can run
on machines that have no deep-learning stack installed. It introduces no new
cryptography: the hyperplane stream, block packing and sector folding are the
same constructions, re-exposed at bit granularity so that intra-class bit error
rates can be measured directly.

``tests/test_sketch_mirror.py`` asserts that :func:`hyperplanes` here produces
byte-identical output to the implementation used by ``TaggedProtector``, so the
two cannot silently drift apart.

Why bit-level access matters
----------------------------
The deployed matcher compares whole blocks: a block of ``w`` bits contributes to
the score only when all ``w`` sign bits agree. For random hyperplanes the
agreement probability of a single bit is ``1 - theta/pi`` (Goemans-Williamson /
sim-hash), so under a bit-independence idealisation the expected block match
fraction is ``(1 - theta/pi)**w``. That identity is already stated as the
"accuracy geometry" result in ``paper/README.md`` but was never measured.
:func:`bit_error_stats` measures both sides so the idealisation can be checked
rather than assumed.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import hmac
import json

import numpy as np

from .data import normalize

# Keep this string identical to tagged.SCHEME so context bytes agree.
SCHEME = "key-conditioned-tagged-lsh-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def context_bytes(context):
    """Mirror of ``TaggedProtector.context_bytes``."""
    required = {"application", "handle", "version", "model_sha256"}
    if set(context) != required or not isinstance(context["version"], int) or context["version"] < 1:
        raise ValueError("Invalid application, handle, version, or model context.")
    for name in required - {"version"}:
        if not isinstance(context[name], str) or not context[name]:
            raise ValueError("Context strings must be nonempty.")
    return canonical({"scheme": SCHEME, "context": context})


@lru_cache(maxsize=32)
def hyperplanes(key, salt, context, dimension, bits):
    """Key-derived Gaussian hyperplanes; byte-identical to ``tagged.hyperplanes``."""
    if len(key) != 32 or len(salt) != 32:
        raise ValueError("Commitments require a 256-bit key and 256-bit nonce.")
    stream_key = hmac.digest(key, b"commitment-hyperplanes-v1\0" + salt + context, "sha256")
    count = dimension * bits
    raw = hashlib.shake_256(stream_key).digest(((count + 1) // 2) * 16)
    uniform = (np.frombuffer(raw, dtype="<u8").astype(np.float64) + 0.5) / 18446744073709551616.0
    uniform = np.clip(uniform, np.finfo(float).tiny, 1 - np.finfo(float).eps)
    radius = np.sqrt(-2 * np.log(uniform[0::2]))
    angle = 2 * np.pi * uniform[1::2]
    gaussian = np.empty(len(uniform), dtype=np.float64)
    gaussian[0::2], gaussian[1::2] = radius * np.cos(angle), radius * np.sin(angle)
    matrix = gaussian[:count].reshape(dimension, bits).astype(np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)
    return matrix


def derive_key(master, context):
    return hmac.new(master, context.encode("utf-8"), hashlib.sha256).digest()


def experiment_key(seed, domain):
    """Mirror of ``pipeline.experiment_key``: reproducible, experiment-only material."""
    return derive_key(str(seed).encode(), "experiment-only:" + domain)


def centroid(embeddings):
    x = normalize(np.atleast_2d(np.asarray(embeddings, dtype=np.float32)))
    return normalize(x.mean(axis=0, keepdims=True))[0]


def sign_bits(features, matrix):
    """Raw sign bits, shape [samples, blocks*bits_per_block]."""
    products = np.asarray(features, dtype=np.float32) @ matrix
    return products >= 0


def pack_blocks(bits, blocks, bits_per_block):
    """Pack sign bits into little-endian integer blocks, as ``codes_from_features`` does."""
    if bits.shape[1] != blocks * bits_per_block:
        raise ValueError("Bit count does not match the requested block geometry.")
    grouped = bits.reshape(len(bits), blocks, bits_per_block)
    return (grouped * (1 << np.arange(bits_per_block))).sum(axis=2).astype(np.uint8)


def sector_fold(codes, sector_size):
    """XOR-fold consecutive blocks into sectors. Many-to-one when sector_size > 1."""
    if sector_size < 1:
        raise ValueError("Sector size must be positive.")
    if sector_size == 1:
        return codes
    if codes.shape[-1] % sector_size:
        raise ValueError("Sector size must divide the number of blocks evenly.")
    grouped = codes.reshape(*codes.shape[:-1], codes.shape[-1] // sector_size, sector_size)
    return np.bitwise_xor.reduce(grouped, axis=-1).astype(np.uint8)


def bit_error_stats(reference_bits, probe_bits, blocks, bits_per_block):
    """Intra-class bit and block error rates, plus the independence check.

    ``reference_bits`` is the enrolled centroid's sign vector (1-D) and
    ``probe_bits`` holds one row per genuine probe. Returns the measured per-bit
    error rate, the measured block match fraction, and the block match fraction
    the bit-independence idealisation predicts from that bit error rate. A large
    gap between the last two means the sign bits are correlated, which is
    exactly the assumption ``paper/README.md`` flags as unproved.
    """
    reference_bits = np.asarray(reference_bits, dtype=bool).reshape(-1)
    probe_bits = np.atleast_2d(np.asarray(probe_bits, dtype=bool))
    if probe_bits.shape[1] != reference_bits.size:
        raise ValueError("Probe and reference bit vectors must have equal length.")
    if probe_bits.size == 0:
        raise ValueError("Need at least one genuine probe to measure bit errors.")
    disagreements = probe_bits != reference_bits[None, :]
    bit_error_rate = float(disagreements.mean())
    reference_codes = pack_blocks(reference_bits[None, :], blocks, bits_per_block)[0]
    probe_codes = pack_blocks(probe_bits, blocks, bits_per_block)
    observed = float(np.mean(probe_codes == reference_codes[None, :]))
    predicted = float((1.0 - bit_error_rate) ** bits_per_block)
    return {
        "bit_error_rate": bit_error_rate,
        "block_match_observed": observed,
        "block_match_iid_prediction": predicted,
        "iid_gap": observed - predicted,
        "bits_compared": int(disagreements.size),
        "genuine_probes": int(probe_bits.shape[0]),
        "note": ("block_match_iid_prediction assumes independent sign bits; a positive iid_gap "
                 "means bits are correlated and the idealisation understates real matching."),
    }
