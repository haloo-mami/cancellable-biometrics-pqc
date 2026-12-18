from dataclasses import dataclass, asdict
from functools import lru_cache
import hashlib
import hmac
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    input_dim: int = 512
    projection_dim: int = 128
    key_dim: int = 32
    hidden: int = 128
    steps: int = 25
    beta_start: float = 0.0001
    beta_end: float = 0.02
    key_mixing: bool = True
    seed: int = 42


def derive_key(master, context):
    return hmac.new(master, context.encode("utf-8"), hashlib.sha256).digest()


@lru_cache(maxsize=128)
def key_material(key, dimension, key_dim, steps):
    if not isinstance(key, bytes) or len(key) < 16:
        raise ValueError("Use a random secret key of at least 16 bytes.")
    def rng(domain):
        seed = int.from_bytes(derive_key(key, domain)[:8], "little")
        return np.random.Generator(np.random.PCG64(seed))
    key_vector = rng("conditioning-v1").standard_normal(key_dim).astype(np.float32)
    key_vector /= np.linalg.norm(key_vector)
    permutation = rng("permutation-v1").permutation(dimension)
    signs = rng("signs-v1").choice([-1.0, 1.0], dimension).astype(np.float32)
    noise = rng("noise-v1").standard_normal((steps, dimension)).astype(np.float32)
    return key_vector, permutation, signs, noise


class KeyConditionedPhi(nn.Module):
    def __init__(self, dimension, key_dim, hidden):
        super().__init__()
        self.key_proj = nn.Sequential(nn.Linear(key_dim, hidden), nn.SiLU())
        self.net = nn.Sequential(nn.Linear(dimension + hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dimension))
        # A small residual at initialization prevents T repeated updates exploding.
        nn.init.normal_(self.net[-1].weight, std=0.001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, key_vector):
        return self.net(torch.cat((z, self.key_proj(key_vector)), dim=-1)) * 0.1


class Protector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.projection_dim
        if not 1 <= d <= config.input_dim or config.steps < 1:
            raise ValueError("Invalid projection dimension or diffusion steps.")
        if not 0 < config.beta_start <= config.beta_end < 1:
            raise ValueError("Require 0 < beta_start <= beta_end < 1.")
        self.register_buffer("center", torch.zeros(config.input_dim))
        self.register_buffer("projection", torch.eye(config.input_dim)[:, :d])
        self.register_buffer("betas", torch.linspace(config.beta_start, config.beta_end, config.steps))
        self.phi = KeyConditionedPhi(d, config.key_dim, config.hidden)

    def fit_projection(self, training_embeddings):
        x = np.asarray(training_embeddings, dtype=np.float32)
        center = x.mean(axis=0)
        if self.config.projection_dim == self.config.input_dim:
            projection = np.eye(self.config.input_dim, dtype=np.float32)
        else:
            _, _, vt = np.linalg.svd(x - center, full_matrices=False)
            if self.config.projection_dim > len(vt):
                raise ValueError("PCA dimension exceeds training sample count.")
            projection = vt[:self.config.projection_dim].T.copy()
        self.center.copy_(torch.from_numpy(center))
        self.projection.copy_(torch.from_numpy(projection))

    def forward(self, embeddings, keys):
        if embeddings.ndim != 2 or embeddings.shape[1] != self.config.input_dim:
            raise ValueError("Embedding dimension does not match model.")
        if len(keys) != len(embeddings):
            raise ValueError("One key is required per embedding.")
        if not torch.isfinite(embeddings).all() or (embeddings.norm(dim=1) < 1e-8).any():
            raise ValueError("Embeddings must be finite and nonzero.")
        z = self.project(embeddings) * math.sqrt(self.config.projection_dim)
        materials = [key_material(k, self.config.projection_dim, self.config.key_dim, self.config.steps) for k in keys]
        device = embeddings.device
        key_vector = torch.from_numpy(np.stack([m[0] for m in materials])).to(device)
        noise = torch.from_numpy(np.stack([m[3] for m in materials])).to(device)
        if self.config.key_mixing:
            perm = torch.from_numpy(np.stack([m[1] for m in materials])).to(device)
            signs = torch.from_numpy(np.stack([m[2] for m in materials])).to(device)
            z = torch.gather(z, 1, perm) * signs
        # Algorithm 1 recurrence, with reproducible key-derived Gaussian noise.
        for t, beta in enumerate(self.betas):
            z = torch.sqrt(1 - beta) * z + torch.sqrt(beta) * noise[:, t] + (1 - beta) * self.phi(z, key_vector)
        return F.normalize(z, dim=-1)

    def project(self, embeddings):
        z = F.normalize(embeddings, dim=-1)
        return F.normalize((z - self.center) @ self.projection, dim=-1)

    def save(self, path, metadata):
        torch.save({"schema_version": 1, "config": asdict(self.config),
                    "state_dict": self.state_dict(), "metadata": metadata}, path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported model format.")
    model = Protector(ModelConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["metadata"]


def four_losses(original, protected, identities, key_ids, margin=0.3):
    original = F.normalize(original, dim=-1)
    protected = F.normalize(protected, dim=-1)
    s_orig, s_prot = original @ original.T, protected @ protected.T
    same_id = identities[:, None] == identities[None, :]
    same_key = key_ids[:, None] == key_ids[None, :]
    off_diag = ~torch.eye(len(original), dtype=torch.bool, device=original.device)
    genuine = same_id & same_key & off_diag
    impostor = ~same_id & same_key & off_diag
    different_key = same_id & ~same_key & off_diag
    mismatch = ~same_id & ~same_key & off_diag
    def mean_mask(values, mask):
        return values[mask].mean() if mask.any() else values.sum() * 0
    disc = (mean_mask((s_orig-s_prot).square(), genuine)
            + mean_mask(s_prot.square(), impostor) + mean_mask(s_prot.square(), different_key))
    contrast = (mean_mask(1-s_prot, genuine) + mean_mask(F.relu(s_prot-margin), impostor)
                + mean_mask(F.relu(s_prot-margin), different_key | mismatch))
    unlink = mean_mask(s_prot.abs(), different_key)
    # With two distinct keys, Eq. 7 equals Eq. 6; keep both reported explicitly.
    diversity = unlink
    return {"discriminability": disc, "contrastive": contrast, "unlinkability": unlink,
            "diversity": diversity, "total": disc + contrast + 0.5*unlink + 0.5*diversity}
