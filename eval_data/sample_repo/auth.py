"""Authentication utilities for RepoViva evaluation sample repo."""

import hashlib
import hmac
import time


class AuthError(ValueError):
    """Raised when credentials or session tokens are invalid."""


def hash_password(raw_password: str, salt: str) -> str:
    """Derive a salted SHA-256 password digest."""
    if not raw_password:
        raise AuthError("Password cannot be empty.")
    payload = f"{salt}:{raw_password}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_password(raw_password: str, salt: str, expected_digest: str) -> bool:
    """Verify a password in constant time using hmac.compare_digest."""
    actual = hash_password(raw_password, salt)
    return hmac.compare_digest(actual, expected_digest)


def create_session_token(user_id: str, ttl_seconds: int = 3600) -> dict[str, object]:
    """Build an expiring session record for a user."""
    if ttl_seconds <= 0:
        raise AuthError("ttl_seconds must be positive.")
    expires_at = int(time.time()) + ttl_seconds
    return {"user_id": user_id, "expires_at": expires_at}


def is_session_expired(session: dict[str, object], now_ts: int | None = None) -> bool:
    """Return True if the session expiration timestamp has passed."""
    current = now_ts if now_ts is not None else int(time.time())
    expires_at = int(session.get("expires_at", 0))
    return current >= expires_at
