"""Discrete cancelable sketches wrapped in independent keyed authentication tags.

Privacy requires a secret HMAC key. V2 derives it using an external pepper.
V3 adds lossy sector XOR-folding; this does not establish pre-image resistance
after full-secret compromise. See docs/SECURITY_ARGUMENT.md.
"""
from dataclasses import dataclass, asdict
import hmac
import struct

import numpy as np
import torch

import hashlib
import json
from functools import lru_cache

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

@lru_cache(maxsize=32)
def hyperplanes(key, salt, context, dimension, bits):
    if len(key) != 32 or len(salt) != 32:
        raise ValueError("Commitments require a 256-bit key and 256-bit nonce.")
    stream_key = hmac.digest(key, b"commitment-hyperplanes-v1\0" + salt + context, "sha256")
    count = dimension * bits
    raw = hashlib.shake_256(stream_key).digest(((count+1)//2)*16)
    uniform = (np.frombuffer(raw, dtype="<u8").astype(np.float64) + 0.5) / 18446744073709551616.0
    uniform = np.clip(uniform, np.finfo(float).tiny, 1-np.finfo(float).eps)
    radius = np.sqrt(-2*np.log(uniform[0::2]))
    angle = 2*np.pi*uniform[1::2]
    gaussian = np.empty(len(uniform), dtype=np.float64)
    gaussian[0::2], gaussian[1::2] = radius*np.cos(angle), radius*np.sin(angle)
    matrix = gaussian[:count].reshape(dimension, bits).astype(np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)
    return matrix
from .data import normalize
from .model import load_model
from .pipeline import protect_numpy
from .template_secret import LOCAL, EXTERNAL, load_template_pepper, pepper_id


SCHEME = "key-conditioned-tagged-lsh-v1"
PEPPERED_SCHEME = "key-conditioned-tagged-lsh-peppered-v2"
IRREVERSIBLE_SCHEME = "key-conditioned-tagged-lsh-irreversible-v3"
PEPPERED_IRREVERSIBLE_SCHEME = "key-conditioned-tagged-lsh-peppered-irreversible-v3"


@dataclass(frozen=True)
class TaggedConfig:
    blocks: int = 256
    bits_per_block: int = 4
    enrollment_impressions: int = 3
    feature_source: str = "diffusion"
    sector_size: int = 1

    def validate(self):
        if not 32 <= self.blocks <= 1024 or not 1 <= self.bits_per_block <= 8:
            raise ValueError("Use 32-1024 blocks and 1-8 bits per block.")
        if self.enrollment_impressions < 1 or self.feature_source not in ("diffusion", "projection", "embedding"):
            raise ValueError("Invalid enrollment impressions or feature source.")
        if self.sector_size < 1 or (self.sector_size > 1 and self.blocks % self.sector_size != 0):
            raise ValueError("Sector size must be positive and divide the number of blocks evenly.")

    @property
    def num_tags(self):
        """Number of tags stored: one per block (original) or one per sector (irreversible)."""
        if self.sector_size > 1:
            return self.blocks // self.sector_size
        return self.blocks


def centroid(embeddings):
    x = normalize(np.atleast_2d(np.asarray(embeddings, dtype=np.float32)))
    return normalize(x.mean(axis=0, keepdims=True))[0]


class TaggedProtector:
    def __init__(self, model, config, protection=LOCAL, pepper=None):
        config.validate()
        self.model, self.config = model, config
        if protection not in (LOCAL, EXTERNAL):
            raise ValueError("Unknown template protection mode.")
        if protection == LOCAL and pepper is not None:
            raise ValueError("A template pepper requires external-pepper mode.")
        self.protection = protection
        self.pepper = (load_template_pepper() if pepper is None else pepper) if protection == EXTERNAL else None
        self.pepper_id = pepper_id(self.pepper) if protection == EXTERNAL else None
        if config.sector_size > 1:
            self.scheme = PEPPERED_IRREVERSIBLE_SCHEME if protection == EXTERNAL else IRREVERSIBLE_SCHEME
        else:
            self.scheme = PEPPERED_SCHEME if protection == EXTERNAL else SCHEME

    @staticmethod
    def context_bytes(context):
        required = {"application", "handle", "version", "model_sha256"}
        if set(context) != required or not isinstance(context["version"], int) or context["version"] < 1:
            raise ValueError("Invalid application, handle, version, or model context.")
        for name in required-{"version"}:
            if not isinstance(context[name], str) or not context[name]:
                raise ValueError("Context strings must be nonempty.")
        # Keep the v1 sketch unchanged so existing matching calibration remains useful.
        return canonical({"scheme": SCHEME, "context": context})

    @property
    def protection_metadata(self):
        result = {"mode": self.protection}
        if self.pepper_id is not None:
            result["pepper_id"] = self.pepper_id
        return result

    @property
    def security_model(self):
        if self.protection == EXTERNAL:
            base = "Template-theft privacy is conditional on a random external pepper remaining secret and no tagging oracle being available."
        else:
            base = "Template-theft privacy is conditional on the independent HMAC tag key remaining secret."
        if self.config.sector_size > 1:
            base += " XOR folding is lossy, but is not a cryptographic irreversibility proof."
        return base + " Full-secret-compromise pre-image resistance is unproven."

    @property
    def security_assurance(self):
        return {"fully_irreversible": False,
                "claim": "conditional-template-privacy",
                "required_secret": "external-pepper" if self.protection == EXTERNAL else "tag-key",
                "assumptions": ["Uniform random 256-bit secret",
                                "HMAC-SHA256 pseudorandomness under the stated key-derivation assumptions",
                                "No tagging or verification oracle, process compromise, or side-channel access"],
                "leakage": "Public metadata and equality patterns within the same enrollment context",
                "full_secret_compromise": "No guarantee",
                "argument": "docs/SECURITY_ARGUMENT.md"}

    def effective_tag_key(self, tag_key, nonce, context):
        if not isinstance(tag_key, bytes) or len(tag_key) != 32 or len(nonce) != 32:
            raise ValueError("Use an independent 256-bit tag key and nonce.")
        if self.protection == LOCAL:
            return tag_key
        payload = (b"tagged-lsh-external-tag-key-v2\0" + self.context_bytes(context)
                   + canonical(asdict(self.config)) + nonce + tag_key)
        return hmac.digest(self.pepper, payload, "sha256")

    def _tag_prefix(self, nonce, context):
        if self.config.sector_size > 1:
            domain = b"tagged-lsh-sector-peppered-v3\0" if self.protection == EXTERNAL else b"tagged-lsh-sector-v3\0"
        elif self.protection == EXTERNAL:
            domain = b"tagged-lsh-block-v2\0"
        else:
            domain = b"tagged-lsh-block-v1\0"
        return domain + self.context_bytes(context) + canonical(asdict(self.config)) + nonce

    def features(self, embeddings, transform_key):
        x = normalize(embeddings)
        if self.config.feature_source == "embedding":
            return x
        if self.config.feature_source == "diffusion":
            return protect_numpy(self.model, x, [transform_key]*len(x))
        with torch.no_grad():
            return self.model.project(torch.from_numpy(x)).cpu().numpy()

    def planes(self, transform_key, nonce, context):
        if len(transform_key) != 32 or len(nonce) != 32:
            raise ValueError("Use independent 256-bit transformation keys and nonces.")
        dimension = (self.model.config.input_dim if self.config.feature_source == "embedding"
                     else self.model.config.projection_dim)
        return hyperplanes(transform_key, nonce, self.context_bytes(context),
                           dimension, self.config.blocks*self.config.bits_per_block)

    def codes_from_features(self, features, transform_key, nonce, context):
        matrix = self.planes(transform_key, nonce, context)
        # Torch uses the CLI's bounded thread count for these matrix products.
        products = torch.from_numpy(np.asarray(features, dtype=np.float32)) @ torch.from_numpy(matrix)
        bits = (products.numpy() >= 0).reshape(len(features), self.config.blocks, self.config.bits_per_block)
        return (bits * (1 << np.arange(self.config.bits_per_block))).sum(axis=2).astype(np.uint8)

    def codes(self, embeddings, transform_key, nonce, context):
        return self.codes_from_features(self.features(embeddings, transform_key), transform_key, nonce, context)

    def sector_fold(self, codes):
        """XOR-fold consecutive blocks into sectors. Many-to-one when sector_size > 1."""
        codes = np.atleast_2d(np.asarray(codes, dtype=np.uint8))
        reshaped = codes.reshape(len(codes), -1, self.config.sector_size)
        result = reshaped[:, :, 0].copy()
        for i in range(1, self.config.sector_size):
            result ^= reshaped[:, :, i]
        return result

    def tags_for_codes(self, codes, tag_key, nonce, context):
        if not isinstance(tag_key, bytes) or len(tag_key) != 32 or len(nonce) != 32:
            raise ValueError("Use an independent 256-bit tag key and nonce.")
        values = np.asarray(codes)
        if values.shape != (self.config.blocks,) or (values < 0).any() or (values >= 2**self.config.bits_per_block).any():
            raise ValueError("Invalid discrete sketch.")
        prefix = self._tag_prefix(nonce, context)
        effective_key = self.effective_tag_key(tag_key, nonce, context)
        return [hmac.digest(effective_key, prefix + struct.pack("<HB", index, int(code)), "sha256").hex()
                for index, code in enumerate(values)]

    def tags_for_sector_codes(self, sector_codes, tag_key, nonce, context):
        """HMAC-tag sector-level XOR-folded codes."""
        if not isinstance(tag_key, bytes) or len(tag_key) != 32 or len(nonce) != 32:
            raise ValueError("Use an independent 256-bit tag key and nonce.")
        values = np.asarray(sector_codes)
        num_sectors = self.config.blocks // self.config.sector_size
        if values.shape != (num_sectors,) or (values < 0).any() or (values >= 2**self.config.bits_per_block).any():
            raise ValueError("Invalid sector codes.")
        prefix = self._tag_prefix(nonce, context)
        effective_key = self.effective_tag_key(tag_key, nonce, context)
        return [hmac.digest(effective_key, prefix + struct.pack("<HB", index, int(code)), "sha256").hex()
                for index, code in enumerate(values)]

    def protect(self, embedding, transform_key, tag_key, nonce, context):
        codes = self.codes(np.asarray(embedding).reshape(1, -1), transform_key, nonce, context)[0]
        if self.config.sector_size > 1:
            sector_codes = self.sector_fold(codes.reshape(1, -1))[0]
            tags = self.tags_for_sector_codes(sector_codes, tag_key, nonce, context)
        else:
            tags = self.tags_for_codes(codes, tag_key, nonce, context)
        record = {"scheme": self.scheme, "config": asdict(self.config), "context": dict(context),
                "nonce": nonce.hex(), "tags": tags,
                "security_model": self.security_model}
        if self.protection == EXTERNAL:
            record["protection"] = self.protection_metadata
        return record

    def validate_record(self, record):
        if record.get("scheme") != self.scheme or record.get("config") != asdict(self.config):
            raise ValueError("Protected-template scheme or configuration mismatch.")
        if self.protection == EXTERNAL and record.get("protection") != self.protection_metadata:
            raise ValueError("Protected template requires the matching external pepper.")
        self.context_bytes(record["context"])
        nonce = bytes.fromhex(record["nonce"])
        if len(nonce) != 32 or len(record["tags"]) != self.config.num_tags:
            raise ValueError("Malformed protected template.")
        if not all(isinstance(tag, str) and len(bytes.fromhex(tag)) == 32 for tag in record["tags"]):
            raise ValueError("Invalid authentication tags.")

    def score(self, query, enrolled):
        self.validate_record(query)
        self.validate_record(enrolled)
        if query["context"] != enrolled["context"] or query["nonce"] != enrolled["nonce"]:
            raise ValueError("Query must use the active enrollment context and nonce.")
        return sum(hmac.compare_digest(a, b) for a, b in zip(query["tags"], enrolled["tags"])) / self.config.num_tags

    def recover_codes_with_tag_key(self, record, tag_key):
        """Enumerate with a stolen effective HMAC key; a v2 local seed is insufficient.

        This attack deliberately uses the supplied key directly and never consults
        the external pepper to turn a stolen local seed into an effective key.

        In irreversible sector mode (sector_size > 1), this recovers only the
        XOR-folded sector codes, not the original per-block codes. The many-to-one
        fold does not uniquely determine its inputs: each sector code has
        2**(bits_per_block*(sector_size-1)) unconstrained block combinations.
        Embedding and hyperplane constraints can reduce that ambiguity.
        """
        self.validate_record(record)
        nonce, context = bytes.fromhex(record["nonce"]), record["context"]
        if not isinstance(tag_key, bytes) or len(tag_key) != 32:
            raise ValueError("Use a 256-bit effective tag key.")
        prefix = self._tag_prefix(nonce, context)
        num_tags = self.config.num_tags
        recovered = np.full(num_tags, -1, dtype=np.int16)
        for value in range(2**self.config.bits_per_block):
            for index in range(num_tags):
                tag = hmac.digest(tag_key, prefix + struct.pack("<HB", index, value), "sha256").hex()
                if hmac.compare_digest(tag, record["tags"][index]):
                    recovered[index] = value
        if (recovered < 0).any():
            raise ValueError("Tag key does not decode this protected template.")
        return recovered.astype(np.uint8)
