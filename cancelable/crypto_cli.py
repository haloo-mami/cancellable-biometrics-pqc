"""CLI for testing classical, post-quantum, and hybrid template encryption."""
import argparse
import getpass
import hashlib
import json
from pathlib import Path

from .crypto_protection import MODES, decrypt_bytes, encrypt_bytes, generate_keypair_bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description="Encrypt/decrypt an existing cancellable-template JSON without changing its format in the biometric pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)
    keygen = sub.add_parser("keygen", help="Generate public keys and passphrase-protected private keys")
    keygen.add_argument("--keys-dir", default="crypto-keys")
    enc = sub.add_parser("encrypt", help="Encrypt a template file into a separate package")
    enc.add_argument("--input", required=True)
    enc.add_argument("--output", required=True)
    enc.add_argument("--public-keys", default="crypto-keys/public_keys.json")
    enc.add_argument("--mode", required=True, choices=MODES)
    dec = sub.add_parser("decrypt", help="Decrypt a package and recover the original file bytes")
    dec.add_argument("--input", required=True)
    dec.add_argument("--output", required=True)
    dec.add_argument("--private-keys", default="crypto-keys/private_keys.encrypted.json")
    dec.add_argument("--mode", required=True, choices=MODES)
    test = sub.add_parser("self-test", help="Run round-trip and tamper checks for available modes")
    test.add_argument("--input", required=True, help="Existing JSON template file to test")
    test.add_argument("--keys-dir", default="crypto-keys-selftest")
    args = parser.parse_args(argv)

    if args.command == "keygen":
        password = getpass.getpass("Set a passphrase for the private-key bundle: ")
        confirm = getpass.getpass("Confirm passphrase: ")
        if password != confirm:
            parser.error("Passphrases do not match.")
        result = generate_keypair_bundle(args.keys_dir, password)
        print(json.dumps(result, indent=2))
        print("Keep private_keys.encrypted.json and its passphrase protected; never commit private keys to Git.")
        return 0

    if args.command == "encrypt":
        source = Path(args.input).read_bytes()
        package = encrypt_bytes(source, args.mode, args.public_keys)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_bytes(package)
        print(json.dumps({"mode": args.mode, "input_bytes": len(source), "package_bytes": len(package), "output": args.output}, indent=2))
        return 0

    if args.command == "decrypt":
        password = getpass.getpass("Private-key bundle passphrase: ")
        package = Path(args.input).read_bytes()
        recovered = decrypt_bytes(package, args.mode, args.private_keys, password)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_bytes(recovered)
        print(json.dumps({"mode": args.mode, "recovered_bytes": len(recovered), "sha256": hashlib.sha256(recovered).hexdigest(), "output": args.output}, indent=2))
        return 0

    if args.command == "self-test":
        source_path = Path(args.input)
        source = source_path.read_bytes()
        key_dir = Path(args.keys_dir)
        password = "temporary-self-test-passphrase-not-for-production"
        generate_keypair_bundle(key_dir, password)
        public_path = key_dir / "public_keys.json"
        private_path = key_dir / "private_keys.encrypted.json"
        public = json.loads(public_path.read_text(encoding="utf-8"))
        modes = ["classical"]
        if public.get("ml_kem_768_available"):
            modes += ["pqc", "hybrid"]
        results = []
        for mode in modes:
            package = encrypt_bytes(source, mode, public_path)
            recovered = decrypt_bytes(package, mode, private_path, password)
            assert recovered == source, f"{mode}: round-trip mismatch"
            parsed = json.loads(package)
            ciphertext = bytearray(__import__("base64").b64decode(parsed["ciphertext"]))
            ciphertext[0] ^= 1
            parsed["ciphertext"] = __import__("base64").b64encode(ciphertext).decode("ascii")
            try:
                decrypt_bytes(json.dumps(parsed).encode(), mode, private_path, password)
            except ValueError:
                tamper_rejected = True
            else:
                tamper_rejected = False
            assert tamper_rejected, f"{mode}: tampering was not rejected"
            results.append({"mode": mode, "round_trip": "PASS", "tamper_rejection": "PASS", "input_bytes": len(source), "package_bytes": len(package), "sha256": hashlib.sha256(recovered).hexdigest()})
        print(json.dumps({"input": str(source_path), "available_modes": modes, "results": results,
                          "note": "PQC/hybrid were included only if pqcrypto ML-KEM-768 was installed."}, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
