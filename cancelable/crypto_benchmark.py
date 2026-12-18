"""Repeatable microbenchmark for the experimental template crypto wrapper.

Measures wall-clock encrypt/decrypt calls on in-memory bytes. It reports median
and min/max; it does not include reading/writing the template/package files in
the timed sections. Key-bundle generation is measured separately and generates
both P-256 and ML-KEM key material when pqcrypto is available.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path

from .crypto_protection import MODES, decrypt_bytes, encrypt_bytes, generate_keypair_bundle


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": round(statistics.median(values) * 1000, 4),
        "min_ms": round(min(values) * 1000, 4),
        "max_ms": round(max(values) * 1000, 4),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the experimental template encryption modes.")
    parser.add_argument("--input", required=True, help="Existing protected-template JSON file")
    parser.add_argument("--trials", type=int, default=30, help="Timed repetitions per mode (default: 30)")
    parser.add_argument("--warmup", type=int, default=3, help="Untimed warm-up repetitions (default: 3)")
    parser.add_argument("--output", default="benchmark_results/crypto_benchmark.json")
    parser.add_argument("--keys-dir", default="crypto-benchmark-keys")
    args = parser.parse_args(argv)
    if args.trials < 1 or args.warmup < 0:
        parser.error("--trials must be >= 1 and --warmup must be >= 0")

    source_path = Path(args.input)
    source = source_path.read_bytes()
    password = getpass.getpass("Set a passphrase for the benchmark key bundle: ")
    if not password:
        parser.error("Passphrase cannot be empty")

    key_dir = Path(args.keys_dir)
    start = time.perf_counter()
    paths = generate_keypair_bundle(key_dir, password)
    keygen_seconds = time.perf_counter() - start
    public_path = key_dir / "public_keys.json"
    private_path = key_dir / "private_keys.encrypted.json"
    public = json.loads(public_path.read_text(encoding="utf-8"))
    modes = ["classical"]
    if public.get("ml_kem_768_available"):
        modes = list(MODES)

    results = []
    for mode in modes:
        # Warm up code paths separately from timed measurements.
        package = b""
        for _ in range(args.warmup):
            package = encrypt_bytes(source, mode, public_path)
            recovered = decrypt_bytes(package, mode, private_path, password)
            if recovered != source:
                raise RuntimeError(f"{mode}: warm-up round trip mismatch")

        enc_times: list[float] = []
        dec_times: list[float] = []
        package_sizes: list[int] = []
        for _ in range(args.trials):
            start = time.perf_counter()
            package = encrypt_bytes(source, mode, public_path)
            enc_times.append(time.perf_counter() - start)
            package_sizes.append(len(package))

            start = time.perf_counter()
            recovered = decrypt_bytes(package, mode, private_path, password)
            dec_times.append(time.perf_counter() - start)
            if recovered != source:
                raise RuntimeError(f"{mode}: trial round trip mismatch")

        # Test authentication failure outside the timed measurements.
        parsed = json.loads(package.decode("utf-8"))
        import base64
        ciphertext = bytearray(base64.b64decode(parsed["ciphertext"], validate=True))
        ciphertext[0] ^= 1
        parsed["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")
        try:
            decrypt_bytes(json.dumps(parsed).encode("utf-8"), mode, private_path, password)
        except ValueError:
            tamper_rejection = True
        else:
            tamper_rejection = False
        if not tamper_rejection:
            raise RuntimeError(f"{mode}: tampered ciphertext was accepted")

        results.append({
            "mode": mode,
            "round_trip": "PASS",
            "tamper_rejection": "PASS",
            "encrypt": summarize(enc_times),
            "decrypt_including_private_bundle_unlock": summarize(dec_times),
            "package_bytes_median": int(statistics.median(package_sizes)),
            "input_bytes": len(source),
            "package_overhead_percent_median": round((statistics.median(package_sizes) / len(source) - 1) * 100, 2),
            "recovered_sha256": hashlib.sha256(source).hexdigest(),
        })

    report = {
        "input": str(source_path),
        "input_bytes": len(source),
        "trials_per_mode": args.trials,
        "warmup_trials_per_mode": args.warmup,
        "key_bundle_generation_seconds": round(keygen_seconds, 6),
        "key_bundle_generation_note": "One bundle containing P-256 and, when available, ML-KEM-768 keys; not a per-mode keygen comparison.",
        "timing_note": "Encrypt/decrypt wall-clock calls on in-memory bytes; decrypt includes private-key bundle Scrypt unlock. File I/O is excluded from timed sections.",
        "available_modes": modes,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved report: {output}")
    if len(modes) != 3:
        print("WARNING: PQC/hybrid were not benchmarked because ML-KEM-768 is unavailable in the generated key bundle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
