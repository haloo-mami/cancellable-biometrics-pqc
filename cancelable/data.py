import hashlib
import json
from pathlib import Path

import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Embeddings must be a finite numeric matrix [samples, features].")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise ValueError("Zero embeddings cannot be matched.")
    return x / norms


def inspect_file(path, group_size=8):
    x = normalize(np.load(path, allow_pickle=False))
    sim = x @ x.T
    np.fill_diagonal(sim, -2)
    nearest = sim.argmax(axis=1)
    rows = np.arange(len(x))
    mask = rows[:, None] // group_size == rows[None, :] // group_size
    genuine = sim[mask & (sim > -2)]
    return {
        "path": str(Path(path).resolve()), "shape": list(x.shape),
        "sha256": digest_file(path), "candidate_group_size": group_size,
        "nearest_neighbor_group_agreement": float(np.mean(nearest // group_size == rows // group_size)),
        "candidate_genuine_mean": float(genuine.mean()) if len(genuine) else None,
        "candidate_impostor_mean": float(sim[~mask].mean()) if (~mask).any() else None,
        "labels_verified": False,
    }


def make_manifest(data_dir, output):
    files = sorted(Path(data_dir).glob("*.npy"))
    files = [p for p in files if not p.stem.endswith("_labels")]
    if not files:
        raise ValueError("No embedding .npy files found.")
    entries = []
    for path in files:
        evidence = inspect_file(path)
        sidecar = path.with_name(path.stem + "_labels.npy")
        if sidecar.exists():
            labels = {"mode": "file", "path": str(sidecar.resolve())}
        else:
            if evidence["shape"][0] % 8 or evidence["nearest_neighbor_group_agreement"] < 0.8:
                raise ValueError(f"Cannot infer groups for {path.name}; supply {sidecar.name}.")
            labels = {"mode": "inferred_consecutive", "impressions_per_finger": 8,
                      "verified": False, "warning": "Statistical inference; confirm against extraction filenames before publication."}
        manifest_root = Path(output).resolve().parent
        try:
            embedding_path = str(path.resolve().relative_to(manifest_root)).replace("\\", "/")
        except ValueError:
            embedding_path = str(path.resolve())
        entries.append({"name": path.stem, "embeddings": embedding_path,
                        "labels": labels, "inspection": evidence})
    manifest = {"schema_version": 1, "datasets": entries}
    write_json(output, manifest)
    return manifest


def load_dataset(manifest_path, name):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((d for d in manifest["datasets"] if d["name"] == name), None)
    if entry is None:
        raise ValueError(f"Unknown dataset: {name}")
    path = Path(entry["embeddings"])
    if not path.is_absolute():
        path = manifest_path.parent / path
    x = normalize(np.load(path, allow_pickle=False))
    spec = entry["labels"]
    if spec["mode"] == "file":
        label_path = Path(spec["path"])
        if not label_path.is_absolute():
            label_path = manifest_path.parent / label_path
        y = np.load(label_path, allow_pickle=False)
        if y.shape != (len(x),):
            raise ValueError("Labels must contain exactly one finger identity per embedding row.")
        if y.dtype.kind in "fc" and not np.isfinite(y).all():
            raise ValueError("Labels must be finite.")
        _, y = np.unique(y, return_inverse=True)
    elif spec["mode"] in ("inferred_consecutive", "consecutive"):
        group = int(spec["impressions_per_finger"])
        if group < 2 or len(x) % group:
            raise ValueError("Invalid consecutive impression grouping.")
        y = np.arange(len(x)) // group
    else:
        raise ValueError("Labels mode must be file, consecutive, or inferred_consecutive.")
    _, counts = np.unique(y, return_counts=True)
    if len(counts) < 10 or counts.min() < 2:
        raise ValueError("Need at least ten fingers and two impressions per finger for disjoint splits.")
    entry = dict(entry)
    entry["actual_sha256"] = digest_file(path)
    entry["labels_sha256"] = hashlib.sha256(y.astype("<i8").tobytes()).hexdigest()
    return x, y.astype(np.int64), entry


def split_subjects(y, seed):
    subjects = np.unique(y)
    np.random.default_rng(seed).shuffle(subjects)
    n_val = max(2, int(len(subjects) * 0.15))
    n_train = min(int(len(subjects) * 0.7), len(subjects)-n_val-2)
    sets = {"train": subjects[:n_train], "validation": subjects[n_train:n_train+n_val],
            "test": subjects[n_train+n_val:]}
    return {name: np.flatnonzero(np.isin(y, ids)).tolist() for name, ids in sets.items()}
