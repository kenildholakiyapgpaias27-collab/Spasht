"""Web-facing protections for the Spasht server.

Gradio alone trusts any `Host` header, which lets a malicious website reach a local app through DNS rebinding.
Everything here is plain ASGI, so streamed responses (Gradio's progress events) pass through unbuffered.

- only known host names are answered, and other websites cannot send requests that change anything
- request size and request rate are limited
- browser security headers are added to every response
- `check_exposure` refuses to open the app to a network without a password and HTTPS
"""
import hmac
import ipaddress
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from urllib.parse import urlsplit

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
MIN_PASSWORD = 12

# Gradio needs inline scripts and styles, eval (gr.HTML compiles its template in the browser; without it the
# page shows errors) and blob: URLs for its recorder. Nothing may load from, or send data to, another site.
CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "media-src 'self' data: blob:",
    "connect-src 'self' data: blob:",
    "worker-src 'self' blob:",
    "manifest-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

HEADERS = {
    "content-security-policy": CSP,
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "permissions-policy": "microphone=(self), camera=(), geolocation=(), payment=(), usb=()",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
}

# path suffix -> (requests, seconds) allowed per client address
LIMITS = {
    "/queue/join": (20, 60),   # conversions: expensive
    "/upload": (20, 60),
    "/login": (8, 60),         # slows password guessing
    "/api/convert": (20, 60),
    "/api/live": (90, 60),     # live mode sends one request per phrase
}

API_PREFIX = "/api/"   # the only paths other websites (SPASHT_CORS_ORIGINS) may call; see api.py


class ConfigError(RuntimeError):
    """The server settings are unsafe; the app must not start."""


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_exposure(host: str, username: str, password: str, has_tls: bool, behind_proxy: bool) -> None:
    """Raise ConfigError unless these settings are safe for where the app will be reachable."""
    if bool(username) != bool(password):
        raise ConfigError("Set both SPASHT_USERNAME and SPASHT_PASSWORD, or neither.")
    if password and len(password) < MIN_PASSWORD:
        raise ConfigError(f"SPASHT_PASSWORD must be at least {MIN_PASSWORD} characters.")
    if is_loopback(host) and not behind_proxy:
        return
    if not password:
        raise ConfigError("Opening Spasht to other devices needs SPASHT_USERNAME and SPASHT_PASSWORD.")
    if not (has_tls or behind_proxy):
        raise ConfigError("Opening Spasht to other devices needs HTTPS: set SPASHT_SSL_CERT and SPASHT_SSL_KEY, "
                          "or SPASHT_BEHIND_PROXY=1 if an HTTPS proxy sits in front. "
                          "(Browsers also block the microphone without HTTPS.)")


def password_checker(username: str, password: str):
    """A login function that takes the same time whether or not the guess is close."""
    want_user, want_pass = username.encode(), password.encode()

    def check(user: str, pw: str) -> bool:
        user_ok = hmac.compare_digest((user or "").encode(), want_user)
        pass_ok = hmac.compare_digest((pw or "").encode(), want_pass)
        return user_ok and pass_ok

    return check


def _hostname(value: str) -> str:
    """'localhost:7860' / '[::1]:7860' / 'https://a.com' -> bare lower-case host name ('' if malformed)."""
    try:
        return (urlsplit(value if "://" in value else f"//{value}").hostname or "").lower()
    except ValueError:
        return ""


def _authority(value: str, scheme: str) -> tuple[str, int] | None:
    """(host, port), with the scheme's default port filled in, so 'a.com' and 'a.com:443' compare equal."""
    try:
        parts = urlsplit(value if "://" in value else f"{scheme}://{value}")
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if not host:
        return None
    return host.lower(), port or (443 if parts.scheme == "https" else 80)


class RateLimiter:
    """Sliding-window limiter. Memory is bounded: the least recently seen clients are forgotten first."""

    def __init__(self, max_keys: int = 4096, clock=time.monotonic):
        self._hits: "OrderedDict[tuple, deque]" = OrderedDict()
        self._lock, self._max, self._clock = threading.Lock(), max_keys, clock

    def retry_after(self, key: tuple, limit: int, window: float) -> int:
        """0 if this request is allowed, otherwise how many seconds to wait."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            self._hits.move_to_end(key)
            while len(self._hits) > self._max:
                self._hits.popitem(last=False)
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, int(window - (now - hits[0])) + 1)
            hits.append(now)
            return 0


class _BodyTooLarge(Exception):
    pass


@dataclass
class Policy:
    allowed_hosts: frozenset[str]
    max_body: int
    https: bool = False          # the browser reaches us over HTTPS (directly or through a proxy)
    behind_proxy: bool = False   # only then are X-Forwarded-* headers believed
    cors_origins: frozenset[str] = frozenset()  # e.g. https://spasht.vercel.app: may call /api/ only


def normalize_origin(value: str) -> str:
    """'https://Spasht.vercel.app/' -> 'https://spasht.vercel.app' ('' if it is not a plain origin)."""
    try:
        parts = urlsplit(value.strip())
        port = parts.port
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.path not in ("", "/") \
            or parts.query or parts.fragment or parts.username or parts.password:
        return ""
    return f"{parts.scheme}://{parts.hostname.lower()}" + (f":{port}" if port else "")


def _cors_headers(origin: str) -> list:
    return [(b"access-control-allow-origin", origin.encode()), (b"vary", b"Origin"),
            (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
            (b"access-control-allow-headers", b"content-type"), (b"access-control-max-age", b"600")]


class SecurityMiddleware:
    def __init__(self, app, policy: Policy, limiter: RateLimiter | None = None):
        self.app, self.policy, self.limiter = app, policy, limiter or RateLimiter()

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        if not self.policy.behind_proxy:  # anyone could have written these headers
            scope = {**scope, "headers": [(k, v) for k, v in scope["headers"]
                                          if not k.startswith(b"x-forwarded-") and k != b"forwarded"]}
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        cors = self._cors_origin(scope, headers)
        refusal = self._refusal(scope, headers, cors)
        if scope["type"] == "websocket":
            if refusal:
                return await send({"type": "websocket.close", "code": 1008})
            return await self.app(scope, receive, send)

        started = False

        async def send_with_headers(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                replaced = {k.encode() for k in HEADERS} | {b"server"}
                raw = [(k, v) for k, v in message.get("headers", []) if k.lower() not in replaced]
                raw += [(k.encode(), v.encode()) for k, v in HEADERS.items()]
                if cors:
                    raw = [(k, v) for k, v in raw if k.lower() != b"cross-origin-resource-policy"]
                    raw += _cors_headers(cors) + [(b"cross-origin-resource-policy", b"cross-origin")]
                if self.policy.https:
                    raw.append((b"strict-transport-security", b"max-age=31536000"))
                message = {**message, "headers": raw}
            await send(message)

        if refusal:
            return await self._reply(send_with_headers, *refusal)
        if cors and scope.get("method") == "OPTIONS":  # the browser asking first whether it may send
            await send_with_headers({"type": "http.response.start", "status": 204, "headers": []})
            return await send_with_headers({"type": "http.response.body", "body": b""})

        received = 0

        async def limited_receive():  # also covers uploads that don't declare their size
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.policy.max_body:
                    raise _BodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send_with_headers)
        except _BodyTooLarge:
            if started:
                raise
            await self._reply(send_with_headers, 413, "Request is too large.")

    def _cors_origin(self, scope, headers) -> str:
        """The calling website's origin if it is one we were told to trust and it calls the API; else ''."""
        if scope["type"] != "http" or not scope["path"].startswith(API_PREFIX):
            return ""
        origin = normalize_origin(headers.get("origin", ""))
        return origin if origin and origin in self.policy.cors_origins else ""

    def _refusal(self, scope, headers, cors: str = "") -> tuple | None:
        """(status, message[, retry_after]) if the request must be refused."""
        host = headers.get("host", "")
        if _hostname(host) not in self.policy.allowed_hosts:
            return 400, "Unknown host name."

        method = scope.get("method", "GET")
        if not cors and (scope["type"] == "websocket" or method not in SAFE_METHODS):
            if headers.get("sec-fetch-site") == "cross-site":
                return 403, "Requests from other websites are not allowed."
            origin = headers.get("origin")
            if origin is not None:
                scheme = "https" if self.policy.https else "http"
                ours = _authority(host, scheme)
                if ours is None or _authority(origin, scheme) != ours:  # "null" never matches
                    return 403, "Requests from other websites are not allowed."

        if scope["type"] == "http" and method not in SAFE_METHODS:
            length = headers.get("content-length")
            if length is not None:
                if not length.isascii() or not length.isdigit():
                    return 400, "Invalid Content-Length."
                if int(length) > self.policy.max_body:
                    return 413, "Request is too large."
            path = scope["path"].rstrip("/")
            for suffix, (limit, window) in LIMITS.items():
                if path.endswith(suffix):
                    client = (scope.get("client") or ("unknown",))[0]
                    wait = self.limiter.retry_after((client, suffix), limit, window)
                    if wait:
                        return 429, f"Too many requests. Try again in {wait} seconds.", wait
        return None

    @staticmethod
    async def _reply(send, status: int, text: str, retry_after: int | None = None):
        body = text.encode()
        headers = [(b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(body)).encode()),
                   (b"cache-control", b"no-store")]
        if retry_after:
            headers.append((b"retry-after", str(retry_after).encode()))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
