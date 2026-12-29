"""Unit tests for Phase 7 sliding-window per-IP rate limiter middleware."""

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.rate_limit import SlidingWindowRateLimiter
from app.config import Settings


def test_sliding_window_rate_limiter_blocks_and_resets():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)

    assert limiter.check("1.2.3.4", now_ts=0.0) == (True, 0)
    assert limiter.check("1.2.3.4", now_ts=1.0) == (True, 0)
    allowed, retry_after = limiter.check("1.2.3.4", now_ts=2.0)
    assert allowed is False
    assert retry_after == 8  # oldest hit at 0.0 expires at 10.0

    # Separate client IP has its own bucket.
    assert limiter.check("5.6.7.8", now_ts=2.0) == (True, 0)

    # After window slides past 0.0, 1.2.3.4 is allowed again.
    assert limiter.check("1.2.3.4", now_ts=10.1) == (True, 0)


def test_api_rate_limit_middleware_returns_429_and_skips_health():
    from contextlib import contextmanager

    class _DummyCursor:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def execute(self, *_a):
            pass

        def fetchone(self):
            return (1,)

        def fetchall(self):
            return []

    class _DummyConn:
        def cursor(self):
            return _DummyCursor()

    class _DummyPool:
        @contextmanager
        def connection(self):
            yield _DummyConn()

        def close(self):
            pass

    settings = Settings(RATE_LIMIT_ENABLED=True, RATE_LIMIT_REQUESTS=2, RATE_LIMIT_WINDOW_SECONDS=60)
    app = create_app(settings=settings, pool=_DummyPool(), run_db_migrations=False)
    with TestClient(app) as client:
        # /health must never be blocked.
        for _ in range(5):
            assert client.get("/health").status_code == 200

        # Non-health endpoints allow 2 then return 429 + Retry-After.
        assert client.get("/repos").status_code == 200
        assert client.get("/repos").status_code == 200
        blocked = client.get("/repos")
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


def test_rate_limit_key_scopes_loopback_by_session_id_and_ignores_externally():
    from starlette.requests import Request
    from app.api.rate_limit import rate_limit_key_from_request

    def _req(host: str, session_id: str | None = None) -> Request:
        headers = [(b"x-session-id", session_id.encode())] if session_id is not None else []
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/repos",
            "headers": headers,
            "client": (host, 12345),
        }
        return Request(scope)

    # Loopback requests with different valid session IDs get separate buckets.
    assert rate_limit_key_from_request(_req("127.0.0.1", "session-aaaa-1111")) == "127.0.0.1:session-aaaa-1111"
    assert rate_limit_key_from_request(_req("127.0.0.1", "session-bbbb-2222")) == "127.0.0.1:session-bbbb-2222"
    # Invalid session ID falls back to IP.
    assert rate_limit_key_from_request(_req("127.0.0.1", "bad!id")) == "127.0.0.1"
    # Non-loopback external requests MUST ignore X-Session-ID.
    assert rate_limit_key_from_request(_req("203.0.113.5", "session-aaaa-1111")) == "203.0.113.5"
