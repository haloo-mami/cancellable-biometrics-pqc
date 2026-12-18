"""Controlled KDF-level experiment for the hybrid key combiner.

This experiment uses the exact _derive_key function used by crypto_protection.py.
It models an attacker who knows one component secret and substitutes an
independent guess for the missing secret. It is a reproducible sanity check,
not a cryptanalytic attack or a formal proof of hybrid security.

Run from the project root:
    python tools/hybrid_compromise_experiment.py
    python tools/hybrid_compromise_experiment.py --output runs-one-way/hybrid_compromise_results.json
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

# Allow direct execution as `python tools/hybrid_compromise_experiment.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cancelable.crypto_protection import _derive_key


def run_experiment() -> dict:
    # Fresh independent 32-byte test secrets; these are not production keys.
    p256_secret = secrets.token_bytes(32)
    mlkem_secret = secrets.token_bytes(32)
    salt = secrets.token_bytes(32)

    legitimate_key = _derive_key([p256_secret, mlkem_secret], salt, "hybrid")

    # Scenario A: attacker knows P-256 but not ML-KEM. The missing secret is
    # replaced with an independent random guess of the correct length.
    guessed_mlkem = secrets.token_bytes(len(mlkem_secret))
    p256_only_candidate = _derive_key([p256_secret, guessed_mlkem], salt, "hybrid")

    # Scenario B: attacker knows ML-KEM but not P-256.
    guessed_p256 = secrets.token_bytes(len(p256_secret))
    mlkem_only_candidate = _derive_key([guessed_p256, mlkem_secret], salt, "hybrid")

    # Scenario C: attacker knows both component secrets and can reproduce the key.
    both_known_candidate = _derive_key([p256_secret, mlkem_secret], salt, "hybrid")

    return {
        "experiment": "hybrid_component_compromise_kdf_sanity_check",
        "kdf": "HKDF-SHA256",
        "mode": "hybrid",
        "secret_lengths_bytes": {
            "p256_shared_secret": len(p256_secret),
            "mlkem_shared_secret": len(mlkem_secret),
            "salt": len(salt),
            "derived_aes_key": len(legitimate_key),
        },
        "scenarios": [
            {
                "id": "A",
                "attacker_knowledge": "P-256 shared secret only",
                "method": "independent random guess substituted for unknown ML-KEM secret",
                "candidate_matches_real_aes_key": p256_only_candidate == legitimate_key,
                "expected": "false",
                "result": "PASS" if p256_only_candidate != legitimate_key else "FAIL",
            },
            {
                "id": "B",
                "attacker_knowledge": "ML-KEM shared secret only",
                "method": "independent random guess substituted for unknown P-256 secret",
                "candidate_matches_real_aes_key": mlkem_only_candidate == legitimate_key,
                "expected": "false",
                "result": "PASS" if mlkem_only_candidate != legitimate_key else "FAIL",
            },
            {
                "id": "C",
                "attacker_knowledge": "Both component shared secrets",
                "method": "derive using both actual component secrets",
                "candidate_matches_real_aes_key": both_known_candidate == legitimate_key,
                "expected": "true",
                "result": "PASS" if both_known_candidate == legitimate_key else "FAIL",
            },
        ],
        "interpretation": (
            "This confirms that the implemented HKDF derivation reproduces the "
            "same AES key when both component secrets are available, while the "
            "tested single-secret guesses do not. It is a KDF-level sanity check; "
            "it does not prove robust-combiner security or resistance to all attacks."
        ),
        "limitations": [
            "Uses fresh synthetic shared secrets, not secrets extracted from a live P-256/ML-KEM exchange.",
            "Does not perform cryptanalysis or prove the security of HKDF or either component algorithm.",
            "Assumes the attacker knows the public salt, KDF, mode and encoding, as in the package format.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()
    result = run_experiment()
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nSaved results to: {args.output}")
    return 0 if all(item["result"] == "PASS" for item in result["scenarios"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
