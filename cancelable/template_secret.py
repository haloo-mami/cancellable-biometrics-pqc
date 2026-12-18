"""Externally supplied secret for database-theft protection; never written to a vault."""
import hashlib
import os


LOCAL = "local-tag-key"
EXTERNAL = "external-pepper"
PEPPER_ENV = "CANCELABLE_TEMPLATE_PEPPER"


def load_template_pepper():
    value = os.environ.get(PEPPER_ENV, "")
    if len(value) != 64:
        raise ValueError(f"Set {PEPPER_ENV} to an externally managed random 256-bit secret (64 hex characters).")
    try:
        pepper = bytes.fromhex(value)
    except ValueError:
        raise ValueError(f"{PEPPER_ENV} must contain exactly 64 hex characters.") from None
    if len(pepper) != 32:
        raise ValueError(f"{PEPPER_ENV} must contain exactly 64 hex characters.")
    return pepper


def pepper_id(pepper):
    if not isinstance(pepper, bytes) or len(pepper) != 32:
        raise ValueError("Template pepper must be a 256-bit byte string.")
    return hashlib.sha256(b"cancelable-template-pepper-id-v1\0" + pepper).hexdigest()


def policy_protection(policy):
    """Missing metadata is accepted only for local-mode schemes."""
    protection = policy.get("protection")
    scheme = policy.get("scheme", "key-conditioned-tagged-lsh-v1")
    local_schemes = ("key-conditioned-tagged-lsh-v1", "key-conditioned-tagged-lsh-irreversible-v3")
    external_schemes = ("key-conditioned-tagged-lsh-peppered-v2", "key-conditioned-tagged-lsh-peppered-irreversible-v3")
    if protection is None:
        if scheme not in local_schemes:
            raise ValueError("External-pepper policy requires protection metadata.")
        return LOCAL, None
    if not isinstance(protection, dict):
        raise ValueError("Invalid template protection metadata.")
    mode = protection.get("mode")
    if mode == LOCAL:
        if scheme not in local_schemes:
            raise ValueError("Policy scheme and protection mode disagree.")
        return mode, None
    if mode != EXTERNAL or scheme not in external_schemes:
        raise ValueError("Unknown template protection mode or policy scheme.")
    pepper = load_template_pepper()
    if protection.get("pepper_id") != pepper_id(pepper):
        raise ValueError("Template pepper does not match the policy; restore its secret or re-enroll with a new policy.")
    return mode, pepper
