"""When each kind of model was last used, for `GET /v1/activity`."""
from __future__ import annotations

import threading
import time
from collections.abc import Collection


class Tracker:
    """Requests in flight and time of last use, per modality.

    Idle time counts from the creation of the tracker, i.e. from router start.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._created = time.monotonic()
        self._in_flight: dict[str, int] = {}
        self._last: dict[str, float] = {}

    def begin(self, modality: str) -> None:
        """A request started. Every call needs exactly one `end()`."""
        with self._lock:
            self._in_flight[modality] = self._in_flight.get(modality, 0) + 1
            self._last[modality] = time.monotonic()

    def end(self, modality: str) -> None:
        with self._lock:
            self._in_flight[modality] -= 1
            self._last[modality] = time.monotonic()

    def snapshot(self, modalities: Collection[str]) -> tuple[int, float]:
        """Requests in flight for these modalities, and seconds since the last one."""
        with self._lock:
            in_flight = sum(self._in_flight.get(m, 0) for m in modalities)
            last = max((self._last[m] for m in modalities if m in self._last), default=self._created)
            return in_flight, time.monotonic() - last
