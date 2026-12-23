"""Fixed-window in-memory rate limiter."""

from collections import defaultdict
import time


class RateLimiter:
    """Tracks per-client request timestamps inside a sliding window."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, list[float]] = defaultdict(list)

    def allow(self, client_id: str, now_ts: float | None = None) -> bool:
        """Return True if client_id is within quota, recording the request."""
        now = now_ts if now_ts is not None else time.monotonic()
        cutoff = now - self.window_seconds
        kept = [ts for ts in self._buckets[client_id] if ts > cutoff]
        if len(kept) >= self.max_requests:
            self._buckets[client_id] = kept
            return False
        kept.append(now)
        self._buckets[client_id] = kept
        return True

    def remaining(self, client_id: str, now_ts: float | None = None) -> int:
        """Return how many requests client_id can still send in the current window."""
        now = now_ts if now_ts is not None else time.monotonic()
        cutoff = now - self.window_seconds
        active = sum(1 for ts in self._buckets[client_id] if ts > cutoff)
        return max(0, self.max_requests - active)
