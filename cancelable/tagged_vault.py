import json
import hmac
from pathlib import Path
import re
import secrets
import time

import numpy as np

from .tagged import hyperplanes, canonical
from .data import digest_file, write_json
from .model import load_model, key_material
from .secret_store import SecretStore
from .tagged import TaggedProtector, TaggedConfig, centroid
from .template_secret import LOCAL, policy_protection


class TaggedVault:
    """Local single-writer research vault; keys and templates have separate storage."""
    def __init__(self, directory, model_path, policy_path, application="fingerprint-demo"):
        if not application:
            raise ValueError("Application must be nonempty.")
        self.directory = Path(directory)
        self.model_id = digest_file(model_path)
        self.model, _ = load_model(model_path)
        self.policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        if self.policy["model_sha256"] != self.model_id:
            raise ValueError("Tagged policy belongs to a different model.")
        self.config = TaggedConfig(**self.policy["config"])
        protection, pepper = policy_protection(self.policy)
        self.protector = TaggedProtector(self.model, self.config, protection, pepper)
        self.application = application
        self.challenges = {}
        self.registry_path = self.directory / "templates.json"
        self.transform_store = SecretStore(self.directory / "client-secrets" / "transform-keys.bin")
        self.tag_store = SecretStore(self.directory / "tagger-secrets" / "tag-keys.bin")
        self.transform_keys, self.tag_keys = self.transform_store.load(), self.tag_store.load()
        self.registry = json.loads(self.registry_path.read_text(encoding="utf-8")) if self.registry_path.exists() else {"schema_version": 1, "application": application, "subjects": {}}
        if self.registry["application"] != application:
            raise ValueError("This vault belongs to another application.")
        binding = self.registry.get("protection", {"mode": LOCAL})
        if self.registry_path.exists() and binding != self.protector.protection_metadata:
            raise ValueError("Vault protection mode or external pepper differs; use a new vault and re-enroll.")
        if protection != LOCAL:
            self.registry["protection"] = self.protector.protection_metadata

    def _authentication_key(self, record):
        template = record["template"]
        self.protector.validate_record(template)
        return self.protector.effective_tag_key(bytes.fromhex(self.tag_keys[record["key_id"]]),
                                                bytes.fromhex(template["nonce"]), template["context"])

    @staticmethod
    def validate_subject(subject):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", subject):
            raise ValueError("Subject ID must contain 1-80 letters, digits, dots, underscores, or hyphens.")

    def active(self, subject):
        self.validate_subject(subject)
        return next((r for r in reversed(self.registry["subjects"].get(subject, [])) if r["status"] == "active"), None)

    @staticmethod
    def _record_auth(subject, record, tag_key):
        payload = {k: record[k] for k in ("version", "threshold", "key_id", "template")}
        return hmac.digest(tag_key, b"tagged-lsh-registry-v1\0"+canonical({"subject": subject, "record": payload}), "sha256").hex()

    def _record_is_authentic(self, subject, record):
        try:
            return hmac.compare_digest(self._record_auth(subject, record, self._authentication_key(record)), record["record_auth"])
        except (ValueError, KeyError, TypeError):
            return False

    def enrollment_centroid(self, embeddings):
        x = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        if x.ndim != 2 or x.shape[1] != self.model.config.input_dim:
            raise ValueError("Enrollment embedding dimension does not match the model.")
        if len(x) != self.config.enrollment_impressions:
            raise ValueError(f"Policy requires exactly {self.config.enrollment_impressions} distinct enrollment impressions.")
        if len(np.unique(x, axis=0)) != len(x):
            raise ValueError("Enrollment rows must be distinct impressions, not repeated copies.")
        return centroid(x)

    def enroll(self, subject, embeddings):
        self.validate_subject(subject)
        if self.active(subject):
            raise ValueError("Already enrolled; use rotate to revoke and reissue.")
        center = self.enrollment_centroid(embeddings)
        records = self.registry["subjects"].get(subject, [])
        version = max((r["version"] for r in records), default=0)+1
        context = {"application": self.application, "handle": secrets.token_hex(16),
                   "version": version, "model_sha256": self.model_id}
        transform_key, tag_key, nonce = secrets.token_bytes(32), secrets.token_bytes(32), secrets.token_bytes(32)
        template = self.protector.protect(center, transform_key, tag_key, nonce, context)
        key_id = secrets.token_hex(16)
        record = {"version": version, "status": "active", "threshold": float(self.policy["threshold"]),
                  "key_id": key_id, "template": template}
        auth_key = self.protector.effective_tag_key(tag_key, nonce, context)
        record["record_auth"] = self._record_auth(subject, record, auth_key)
        # Commit both encrypted secrets before activating the enrollment.
        self.transform_keys[key_id], self.tag_keys[key_id] = transform_key.hex(), tag_key.hex()
        self.transform_store.save(self.transform_keys)
        self.tag_store.save(self.tag_keys)
        self.registry["subjects"].setdefault(subject, []).append(record)
        write_json(self.registry_path, self.registry)
        return {"subject": subject, "version": version, "status": "active", "protected_template": template}

    def verify(self, subject, embedding, version=None):
        record = self.active(subject)
        if record is None:
            return {"accepted": False, "reason": "no_active_enrollment"}
        if version is not None and version != record["version"]:
            return {"accepted": False, "reason": "revoked_or_stale_version"}
        if not self._record_is_authentic(subject, record):
            return {"accepted": False, "reason": "invalid_enrollment_record"}
        challenge = self.issue_challenge(subject)
        response = self.make_response(subject, embedding, challenge)
        return self.verify_response(subject, response)

    def issue_challenge(self, subject, lifetime_seconds=60):
        record = self.active(subject)
        if record is None:
            raise ValueError("No active enrollment.")
        if not self._record_is_authentic(subject, record):
            raise ValueError("Enrollment record failed authentication.")
        challenge = secrets.token_hex(32)
        now = time.monotonic()
        self.challenges = {k: v for k, v in self.challenges.items() if v["expires"] > now}
        self.challenges[challenge] = {"subject": subject, "version": record["version"], "expires": now+lifetime_seconds}
        return challenge

    @staticmethod
    def _proof(tag_key, challenge, query):
        key = hmac.digest(tag_key, b"tagged-lsh-request-proof-key-v1", "sha256")
        return hmac.digest(key, b"tagged-lsh-request-v1\0"+challenge.encode("ascii")+canonical(query), "sha256").hex()

    def make_response(self, subject, embedding, challenge):
        record = self.active(subject)
        if record is None:
            raise ValueError("No active enrollment.")
        if not self._record_is_authentic(subject, record):
            raise ValueError("Enrollment record failed authentication.")
        template = record["template"]
        if template["context"]["model_sha256"] != self.model_id or template["config"] != self.policy["config"]:
            raise ValueError("Model or configuration mismatch.")
        key_id = record["key_id"]
        if key_id not in self.transform_keys or key_id not in self.tag_keys:
            raise ValueError("Missing secret key.")
        tag_key = bytes.fromhex(self.tag_keys[key_id])
        query = self.protector.protect(embedding, bytes.fromhex(self.transform_keys[key_id]), tag_key,
                                       bytes.fromhex(template["nonce"]), template["context"])
        return {"challenge": challenge, "query": query, "proof": self._proof(self._authentication_key(record), challenge, query)}

    def verify_response(self, subject, response):
        if not isinstance(response, dict):
            return {"accepted": False, "reason": "invalid_query_response"}
        try:
            challenge = response.get("challenge")
            if not isinstance(challenge, str):
                return {"accepted": False, "reason": "invalid_challenge"}
            session = self.challenges.pop(challenge, None)
            if session is None or session["subject"] != subject or session["expires"] <= time.monotonic():
                return {"accepted": False, "reason": "expired_or_used_challenge"}
            record = self.active(subject)
            if record is None or session["version"] != record["version"]:
                return {"accepted": False, "reason": "revoked_or_stale_version"}
            key_hex = self.tag_keys.get(record["key_id"])
            if key_hex is None:
                return {"accepted": False, "reason": "missing_secret_key"}
            expected = self._proof(self._authentication_key(record), challenge, response["query"])
            if not isinstance(response.get("proof"), str) or not hmac.compare_digest(expected, response["proof"]):
                return {"accepted": False, "reason": "unauthenticated_query"}
            return self._compare(subject, response["query"])
        except (ValueError, KeyError, TypeError):
            return {"accepted": False, "reason": "invalid_query_response"}

    def verify_protected(self, subject, query):
        # Exposed templates are not credentials: require a fresh authenticated response.
        return {"accepted": False, "reason": "authenticated_fresh_query_required"}

    def _compare(self, subject, query):
        if not isinstance(query, dict):
            return {"accepted": False, "reason": "invalid_protected_template"}
        record = self.active(subject)
        if record is None:
            return {"accepted": False, "reason": "no_active_enrollment"}
        enrolled = record["template"]
        if not self._record_is_authentic(subject, record):
            return {"accepted": False, "reason": "invalid_enrollment_record"}
        if query.get("context", {}).get("version") != record["version"]:
            return {"accepted": False, "reason": "revoked_or_stale_version"}
        if query.get("context") != enrolled["context"] or query.get("nonce") != enrolled["nonce"]:
            return {"accepted": False, "reason": "enrollment_context_mismatch"}
        if enrolled["context"]["model_sha256"] != self.model_id or enrolled["config"] != self.policy["config"]:
            return {"accepted": False, "reason": "model_or_configuration_mismatch"}
        try:
            score = self.protector.score(query, enrolled)
        except (ValueError, KeyError, TypeError):
            return {"accepted": False, "reason": "invalid_protected_template"}
        accepted = score >= record["threshold"]
        # Operational responses expose no similarity score or per-block matches.
        return {"accepted": accepted, "reason": "matched" if accepted else "below_threshold", "version": record["version"]}

    def revoke(self, subject):
        record = self.active(subject)
        if record is None:
            raise ValueError("No active enrollment to revoke.")
        record["status"] = "revoked"
        write_json(self.registry_path, self.registry)
        self.transform_keys.pop(record["key_id"], None)
        self.tag_keys.pop(record["key_id"], None)
        self.transform_store.save(self.transform_keys)
        self.tag_store.save(self.tag_keys)
        hyperplanes.cache_clear()
        key_material.cache_clear()
        return {"subject": subject, "version": record["version"], "status": "revoked"}

    def rotate(self, subject, embeddings):
        self.enrollment_centroid(embeddings)
        self.revoke(subject)
        return self.enroll(subject, embeddings)

    def export(self, subject):
        record = self.active(subject)
        if record is None:
            raise ValueError("No active enrollment to export.")
        if not self._record_is_authentic(subject, record):
            raise ValueError("Enrollment record failed authentication.")
        self.protector.validate_record(record["template"])
        return {"subject": subject, "version": record["version"],
                "protected_template": json.loads(canonical(record["template"]))}
