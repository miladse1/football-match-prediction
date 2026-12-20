"""SigV4-signed HTTP API client with keep-alive connections.

Each thread owns one persistent HTTPS connection. The connection is opened before the
clock starts, so the measured latency of a request is the request/response exchange
over an established TLS connection (DNS, TCP and TLS set-up are timed separately as
``connect_ms``). That keeps the measurement about the service, not the handshake.

If a reused connection turns out to have been closed by the server, the request is
retried once on a fresh connection and flagged ``retried``. Nothing else is retried:
a 429 or 5xx is recorded as it came.
"""

from __future__ import annotations

import datetime as dt
import http.client
import threading
import time
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

from cloud import sigv4

STALE_CONNECTION_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.CannotSendRequest,
    http.client.BadStatusLine,
    ConnectionResetError,
    BrokenPipeError,
)


def expiration_epoch(value: str | None) -> float | None:
    if not value:
        return None
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


class CredentialSource:
    """Temporary credentials, re-fetched from the CLI shortly before they expire.

    ``aws login`` hands out short-lived credentials and a benchmark run outlives several
    of them. The CLI may keep returning the same credentials until they are nearly
    expired, so refresh attempts are rate-limited, and while one thread refreshes the
    others keep signing with the current, still valid, credentials instead of waiting.
    """

    def __init__(
        self,
        profile: str,
        *,
        margin_s: float = 120,
        min_interval_s: float = 20,
        fetch: Callable[[str], sigv4.Credentials] = sigv4.credentials_from_cli,
        clock: Callable[[], float] = time.time,
    ):
        self.profile, self.margin_s, self.min_interval_s, self._fetch, self._clock = profile, margin_s, min_interval_s, fetch, clock
        self._credentials: sigv4.Credentials | None = None
        self._last_attempt = float("-inf")
        self._lock = threading.Lock()
        self.fetches = 0

    def _remaining(self, credentials: sigv4.Credentials, now: float) -> float:
        expires = expiration_epoch(credentials.expiration)
        return float("inf") if expires is None else expires - now

    def get(self) -> sigv4.Credentials:
        current, now = self._credentials, self._clock()
        if current is not None:
            remaining = self._remaining(current, now)
            if remaining >= self.margin_s or (now - self._last_attempt < self.min_interval_s and remaining > 5):
                return current
        # A refresh is due. Only one thread fetches; the others keep using valid credentials.
        if not self._lock.acquire(blocking=current is None or self._remaining(current, now) <= 5):
            return current
        try:
            current, now = self._credentials, self._clock()
            if current is None or (self._remaining(current, now) < self.margin_s and now - self._last_attempt >= self.min_interval_s) or self._remaining(current, now) <= 5:
                self._last_attempt = now
                self._credentials = self._fetch(self.profile)
                self.fetches += 1
            return self._credentials
        finally:
            self._lock.release()


@dataclass
class Response:
    status: int | None
    body: bytes
    e2e_ms: float | None  # request written -> full response read, over an open connection
    connect_ms: float | None  # set when this request had to open a connection first
    new_connection: bool
    retried: bool
    error: str | None
    t_start: float  # time.perf_counter() when the request was written
    t_end: float


class SignedClient:
    def __init__(self, endpoint: str, region: str, credentials: CredentialSource, *, timeout_s: float = 15.0):
        parts = urlsplit(endpoint)
        if parts.scheme != "https":
            raise ValueError("endpoint must be https")
        self.base = endpoint.rstrip("/")
        self.host = parts.netloc
        self.region, self.credentials, self.timeout_s = region, credentials, timeout_s
        self._local = threading.local()

    def _connection(self) -> http.client.HTTPSConnection | None:
        return getattr(self._local, "conn", None)

    def close(self) -> None:
        conn = self._connection()
        if conn is not None:
            conn.close()
        self._local.conn = None

    def connect(self) -> float | None:
        """Open this thread's connection if needed; return the set-up time in ms if it was opened."""
        if self._connection() is not None:
            return None
        conn = http.client.HTTPSConnection(self.host, timeout=self.timeout_s)
        started = time.perf_counter()
        conn.connect()
        self._local.conn = conn
        return (time.perf_counter() - started) * 1000

    def post(self, path: str, body: bytes) -> Response:
        new = self._connection() is None
        try:
            connect_ms = self.connect()
        except OSError as exc:
            now = time.perf_counter()
            return Response(None, b"", None, None, True, False, f"connect: {type(exc).__name__}", now, now)
        headers = sigv4.sign("POST", self.base + path, region=self.region, credentials=self.credentials.get(), body=body, headers={"content-type": "application/json"})
        retried = False
        while True:
            conn = self._connection()
            started = time.perf_counter()
            try:
                conn.request("POST", path, body=body, headers=headers)
                response = conn.getresponse()
                data = response.read()
                ended = time.perf_counter()
            except STALE_CONNECTION_ERRORS as exc:
                self.close()
                if new or retried:
                    now = time.perf_counter()
                    return Response(None, b"", None, connect_ms, new, retried, type(exc).__name__, started, now)
                retried, new = True, True
                try:
                    connect_ms = self.connect()
                except OSError as exc2:
                    now = time.perf_counter()
                    return Response(None, b"", None, None, True, True, f"connect: {type(exc2).__name__}", now, now)
                continue
            except (TimeoutError, OSError, http.client.HTTPException) as exc:
                self.close()
                now = time.perf_counter()
                return Response(None, b"", None, connect_ms, new, retried, type(exc).__name__, started, now)
            if response.will_close:
                self.close()
            return Response(response.status, data, (ended - started) * 1000, connect_ms, new, retried, None, started, ended)
