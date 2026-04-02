"""utils/rate_limiter.py — Thread-safe sliding-window rate limiter.

All LLM model_node calls import and call rate_limiter.throttle() before
invoking the LLM. If the per-minute call budget is exhausted the call blocks
until a slot opens, then proceeds automatically — no errors, no retries needed.
"""

import threading
import time
from collections import deque


class RateLimiter:
    """Sliding-window rate limiter.

    Tracks the timestamps of recent calls within a rolling window. When the
    budget is full, throttle() sleeps in small increments until a slot frees up.
    """

    def __init__(self, max_calls: int, period_seconds: float = 60.0) -> None:
        self._max_calls = max_calls
        self._period = period_seconds
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    @property
    def calls_this_window(self) -> int:
        """Current number of calls recorded in the active window (for logging)."""
        now = time.monotonic()
        with self._lock:
            self._evict(now)
            return len(self._timestamps)

    def _evict(self, now: float) -> None:
        """Remove timestamps that have fallen outside the window. Must hold lock."""
        cutoff = now - self._period
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def throttle(self) -> None:
        """Block until a call slot is available, then claim it."""
        while True:
            with self._lock:
                now = time.monotonic()
                self._evict(now)
                if len(self._timestamps) < self._max_calls:
                    self._timestamps.append(now)
                    return
                # Oldest timestamp tells us when the next slot opens
                sleep_for = (self._timestamps[0] + self._period) - now

            # Sleep outside the lock so other threads can check simultaneously
            time.sleep(min(sleep_for + 0.05, 1.0))


# Module-level singleton — imported by every model_node
rate_limiter = RateLimiter(max_calls=5, period_seconds=60.0)
