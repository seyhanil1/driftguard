import hashlib
import secrets

API_KEY_PREFIX = "dg_"


def generate_api_key() -> str:
    """256 bits of entropy, shown to the caller exactly once."""
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(raw_key: str) -> str:
    """SHA-256 hex digest. Unsalted on purpose: keys are high-entropy random tokens (not
    human passwords), and a deterministic digest allows an indexed lookup."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
