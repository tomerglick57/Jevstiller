"""The drop-in Jev proxy: speaks Jev's HTTP API, answers from local students when it can, forwards otherwise.

Callers change nothing but the base URL (`TYPESAFE_BASE_URL=http://jevstiller:8080`) and keep their own Jev
API keys. For `POST /v1/systemone`:

- every `choice` question maps to a task (tenant, instructions, criteria, requested model);
- if every question can be answered locally, and the caller's key has been accepted by Jev before, the proxy
  answers in Jev's exact response shape;
- otherwise the *whole original request* is forwarded to Jev with the caller's key, Jev's response is returned
  unchanged, and each choice answer becomes a training row for its task.

Anything else (other paths, `GET /v1/models`, requests the proxy does not understand) is forwarded as is.
A failure inside the proxy's own logic falls back to forwarding: Jevstiller never makes a request fail that Jev
would have answered.

Security properties (security audit run 1, 2026-09-24; see SECURITY.md):
- a key counts as accepted only after Jev answered a /v1/systemone request with it (2xx, parseable), and
  requests with an unaccepted key are forwarded first and only recorded afterwards, so callers without a
  working Jev key can neither get local answers nor create tasks;
- /healthz, /readyz, /metrics and /jevstiller/* are served locally and never forwarded;
- the access token, network allowlist, body limit (enforced while streaming), a single Authorization
  header and dot-free paths are checked before anything else;
- the upstream client stores no cookies, so nothing leaks between callers.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from typing import Any

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from . import _images
from ._admin import Admin
from ._manager import Routing, TaskManager
from ._metrics import Registry as MetricsRegistry
from ._task import NOUL_LABELS, canonical_json, noul_labels, state_text
from .teachers import TeacherOutput

try:                                                      # as typesafe-sdk finds it: the standard library from 3.14
    if sys.version_info >= (3, 14):
        from compression import zstd as _zstd
    else:
        from backports import zstd as _zstd
except ImportError:                                       # a Python built without zstd: such bodies are forwarded
    _zstd = None

log = logging.getLogger("jevstiller.server")
access_log = logging.getLogger("jevstiller.access")

SYSTEM_ONE = "/v1/systemone"
REQUEST_ID = "x-typesafe-request-id"
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "host", "content-length"}
RESPONSE_DROP = HOP_BY_HOP | {"content-encoding",         # httpx hands us the decoded body
                              "server", "date"}           # uvicorn sets its own: no duplicate headers
PROXY_TOKEN_HEADER = "x-jevstiller-token"
FORWARD_DROP = HOP_BY_HOP | {PROXY_TOKEN_HEADER,          # the proxy's own credential never reaches Jev
                             "accept-encoding"}           # ours instead (UPSTREAM_ENCODINGS)
# what the proxy asks Jev for: encodings httpx always decodes. A caller's `br` or `zstd` reached Jev, and without
# the optional decoder installed the relayed body was still compressed but no longer labelled (security audit run 4)
UPSTREAM_ENCODINGS = (b"accept-encoding", b"gzip, deflate")


def _nominated(raw: Sequence[tuple[bytes, bytes]]) -> set[str]:
    """Header names a message's Connection header marks as hop-by-hop (RFC 9110 §7.6.1): not forwarded either."""
    return {t.strip().lower() for k, v in raw if k.lower() == b"connection"
            for t in v.decode("latin-1").split(",") if t.strip()}
KNOWN_FIELDS = {"state", "model", "questions"}
ENCODED = "content_encoding"                              # unrouted: a compressed body the proxy doesn't read
ZSTD_WINDOW_LOG = 23                                      # frames needing a window above 8 MiB (zstd's levels 20-22)
                                                          # are forwarded unread: the decoder allocates the window
IMAGES_HEADER = b"typesafe-danger-zone-images"            # Jev 1.14: required on every request that sends an image
NOUL_FIELDS = {"type", "instructions", "criteria"}      # a noul question with anything else is forwarded as is
LOCAL_PATHS = ("/healthz", "/readyz", "/metrics")          # served by the proxy itself, never forwarded
PROBE_PATHS = ("/healthz", "/readyz")                     # GET/HEAD need no access token (load balancers)
ALL_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
MAX_DETAIL_QUESTIONS = 64                                 # beyond this, x-jevstiller-detail is a summary
UPSTREAM_POOL = 16                                        # connections per upstream client (see Proxy)
MAX_RETRY_AFTER_S = 3600.0                                # an upstream back-off longer than this is capped


@dataclass
class ProxySettings:
    upstream: str = "https://api.typesafe.ai"
    upstream_timeout_s: float = 9.0                        # under the SDK's default 10 s client timeout
    max_upstream_inflight: int = 256                       # beyond this: 503 + retry-after (the SDK retries)
    tenancy: str = "shared"                                # shared: one tenant; per_key: one per API key
    key_ttl_s: float = 3600.0                              # re-verify a key with Jev after this long
    price_per_mtok: float = 0.042
    tenant_map: dict[str, str] = field(default_factory=dict)   # key hash -> tenant (overrides `tenancy`)
    access_token: str | None = None                        # if set, callers must send x-jevstiller-token
    allow_networks: list[str] = field(default_factory=list)    # if set, only these client CIDRs (the peer as
                                                           # uvicorn reports it; see trust_forwarded_for in cli)
    max_body_bytes: int = 4 * 2**20                        # larger requests get 413 (Jev's context is 64k tokens,
                                                           # 262k with long context: about 1 MiB of English)
    max_image_body_bytes: int = 32 * 2**20                 # except POST /v1/systemone with Jev's images header: up
                                                           # to this (Jev's own limit); read only with an image
                                                           # encoder, and only for a key Jev has accepted
    max_large_bodies: int = 16                             # such bodies above max_body_bytes held at once; more get
                                                           # 503 + retry-after (the SDK retries)
    max_image_reads: int = 2                               # image requests read (parsed, header-checked) at once;
                                                           # more are forwarded as `overloaded`
    body_timeout_s: float = 120.0                          # a request body must arrive within this; slower ones get
                                                           # 408 (0 = no limit)
    max_questions: int = 32                                # distinct choice questions routed per request
    max_encoder_wait_ms: float = 200.0                     # encoder busier than this: forward (0 = never)

    def tenant_for(self, kh: str | None) -> str:
        if kh and kh in self.tenant_map:
            return self.tenant_map[kh]
        return "default" if self.tenancy == "shared" else f"key:{kh}"


class KeyRegistry:
    """Which API keys Jev has accepted, by salted hash only; raw keys are never stored or logged.

    A key must have been accepted by Jev (a successful /v1/systemone answer) within `ttl_s` before the proxy
    answers anything for it locally; a 401/403 from Jev on any path revokes it at once. Also remembers per-key
    upstream back-off from 429 `retry-after`.
    """

    def __init__(self, salt: bytes, ttl_s: float):
        self.salt, self.ttl_s = salt, ttl_s
        self._verified: dict[str, float] = {}
        self._blocked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def hash(self, key: str | None) -> str | None:
        return hashlib.sha256(self.salt + key.encode()).hexdigest()[:32] if key else None

    def verified(self, kh: str | None) -> bool:
        with self._lock:
            t = self._verified.get(kh) if kh is not None else None
            return t is not None and time.monotonic() - t < self.ttl_s

    def accept(self, kh: str | None) -> None:
        if kh:
            with self._lock:
                self._verified[kh] = time.monotonic()

    def revoke(self, kh: str | None) -> None:
        if kh:
            with self._lock:
                self._verified.pop(kh, None)

    def block(self, kh: str | None, seconds: float) -> None:
        if kh and seconds > 0:
            with self._lock:
                self._blocked_until[kh] = max(self._blocked_until.get(kh, 0), time.monotonic() + seconds)

    def blocked_for(self, kh: str | None) -> float:
        with self._lock:
            return max(0.0, self._blocked_until.get(kh, 0) - time.monotonic()) if kh else 0.0


def load_salt(data_dir: str | Path, create: bool = True) -> bytes:
    """A per-deployment secret for hashing API keys, created on first start (mode 0600). With
    `create=False`, a missing salt is an error (e.g. `jevstiller key-hash` pointed at the wrong directory)."""
    p = Path(data_dir) / "key-salt"
    if not p.exists():
        if not create:
            raise FileNotFoundError(f"no key-salt in {Path(data_dir).resolve()}: is this the server's data dir?")
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(32))
    salt = p.read_bytes()
    if len(salt) < 16:
        raise ValueError(f"{p} is shorter than 16 bytes; refusing to use it as a salt")
    return salt


def _retry_after_s(headers: Mapping[str, str]) -> float:
    """The upstream's requested back-off in seconds: 0 if absent or unparseable, at most MAX_RETRY_AFTER_S."""
    try:
        if "retry-after-ms" in headers:
            s = float(headers["retry-after-ms"]) / 1000
        else:
            s = float(headers.get("retry-after", 0))
    except ValueError:
        return 0.0
    return min(s, MAX_RETRY_AFTER_S) if math.isfinite(s) and s > 0 else 0.0


def _bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    return auth[7:].strip() or None if auth.lower().startswith("bearer ") else None


def _error(status: int, detail: str, retry_after: float | None = None) -> JSONResponse:
    headers = {REQUEST_ID: f"jvs_{uuid.uuid4().hex}"}
    if retry_after is not None:
        headers["retry-after"] = str(max(1, round(retry_after)))
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


def _under(path: str, base: str) -> bool:
    """`path` is `base` or below it (no dot segments can remain in an httpx-merged path)."""
    return not base or path == base or path.startswith(base + "/")


def _usable(a: Any, kind: str = "choice") -> bool:
    """Jev's answer to one question is a usable answer of the question's kind: a choice with its distribution,
    or a noul with its probability."""
    if not isinstance(a, dict) or a.get("type") != kind:
        return False
    if kind == "noul":
        p = a.get("noul")
        return isinstance(p, (int, float)) and not isinstance(p, bool) and 0.0 <= p <= 1.0
    return isinstance(a.get("probabilities"), dict)


def _kind(q: Mapping) -> str:
    return "noul" if q.get("type") == "noul" else "choice"


def _answered(answer: Mapping, groups: Mapping[str, list[str]], specs: Mapping[str, dict]) -> set[str]:
    """The specs whose question Jev answered usably."""
    answers = answer.get("answers") or {}
    return {spec for spec, names in groups.items() if _usable(answers.get(names[0]), _kind(specs[spec]))}


def _noul_value(res: Any, cutoffs: Sequence[float]) -> float:
    """The yes probability a local noul answer returns: the student's, to four decimals unless rounding would
    move it across a cut-off (the answer was checked for the side it is on, not for a rounded neighbour)."""
    p = float(res.probs["true"])
    v = round(p, 4)
    return v if str(noul_labels([v], cutoffs)[0]) == res.label else p


def _images_requested(raw: Sequence[tuple[bytes, bytes]]) -> bool:
    """The request carries Jev's opt-in header for images, `TypeSafe-Danger-Zone-Images: true`."""
    return any(k.lower() == IMAGES_HEADER and v.strip().lower() == b"true" for k, v in raw)


def _content_coding(raw: Sequence[tuple[bytes, bytes]]) -> str | None:
    """The request body's Content-Encoding: None (not compressed), "zstd" (what typesafe-sdk sends from 0.7.5 for
    bodies of 1 KiB or more), or "?" for anything else, which the proxy forwards unread."""
    values = [v.decode("latin-1").strip().lower() for k, v in raw if k.lower() == b"content-encoding"]
    if not values:
        return None
    return "zstd" if values == ["zstd"] else "?"


def _unzstd(data: bytes, limit: int) -> bytes | None:
    """`data` decoded, when it is exactly one complete zstd frame holding at most `limit` bytes; else None.

    At most `limit + 1` bytes are ever produced, so a small body can't expand into a large one. Bytes after the
    frame, a second frame or a cut-off frame are not decoded: Jev might read them differently, so Jev decides."""
    if _zstd is None:
        return None
    try:
        d = _zstd.ZstdDecompressor(options={_zstd.DecompressionParameter.window_log_max: ZSTD_WINDOW_LOG})
        out = d.decompress(data, max_length=limit + 1)
        while not d.eof and not d.needs_input and len(out) <= limit:
            out += d.decompress(b"", max_length=limit + 1 - len(out))
    except Exception:
        return None
    if len(out) > limit or not d.eof or d.unused_data:
        return None
    return out


def _body_limit(settings: ProxySettings, method: str, path: str, raw: Sequence[tuple[bytes, bytes]]) -> int:
    """The largest body the proxy takes: Jev's own limit for a request with images, `max_body_bytes` otherwise.
    With the usual 4 MiB, a single large PNG got a 413 that Jev would have answered."""
    if method == "POST" and path == SYSTEM_ONE and _images_requested(raw):
        return max(settings.max_body_bytes, settings.max_image_body_bytes)
    return settings.max_body_bytes


def _no_cookies() -> CookieJar:
    """A cookie jar that stores nothing: the proxy must not carry one caller's upstream cookies into another
    caller's request. (httpx keeps a raw CookieJar as is; wrapping it in httpx.Cookies would copy it into a
    default jar and lose the policy.)"""
    return CookieJar(policy=DefaultCookiePolicy(allowed_domains=[]))


def _systemone_answer(resp: httpx.Response | Response | None) -> dict | None:
    """Jev's parsed answer when `resp` is a successful, well-formed /v1/systemone response, else None."""
    if not isinstance(resp, httpx.Response) or not resp.is_success:
        return None
    try:
        data = resp.json()
    except Exception:
        return None
    if isinstance(data, dict) and isinstance(data.get("answers"), dict) and isinstance(data.get("model"), str):
        return data
    return None


class ProxyMetrics:
    def __init__(self, registry: MetricsRegistry):
        self.registry = registry
        self.requests = registry.counter("jevstiller_requests_total", "Requests handled, by route and outcome",
                                         ["route", "source"])
        self.latency = registry.histogram("jevstiller_request_duration_seconds",
                                          "Time to answer a /v1/systemone request", ["source"])
        self.questions = registry.counter("jevstiller_questions_total", "Choice questions, by what answered them",
                                          ["outcome"])
        self.upstream = registry.counter("jevstiller_upstream_responses_total", "Upstream responses by status class",
                                         ["status"])
        self.upstream_latency = registry.histogram("jevstiller_upstream_duration_seconds", "Upstream call time")
        self.rejected = registry.counter("jevstiller_rejected_total", "Requests refused by the proxy itself",
                                         ["reason"])
        self.unrouted = registry.counter("jevstiller_unrouted_total",
                                         "/v1/systemone requests forwarded without routing or recording, by reason",
                                         ["reason"])


class Proxy:
    def __init__(self, manager: TaskManager, settings: ProxySettings, keys: KeyRegistry,
                 client: httpx.AsyncClient | None = None, metrics: ProxyMetrics | None = None):
        self.manager, self.settings, self.keys = manager, settings, keys
        # Connections to Jev are split over several small clients, each request going to the least busy one.
        # httpcore's pool does work per connection per waiting request on every event: one pool of 256 forwarded
        # ~90 req/s at 256 callers, 16 pools of 16 ~840 (Jev's own ceiling with 290 ms answers: ~880).
        n = max(1, settings.max_upstream_inflight)
        self._base_path = httpx.URL(settings.upstream).path.rstrip("/")   # forwarded paths must stay under it
        self.clients = [client] if client is not None else [
            httpx.AsyncClient(base_url=settings.upstream.rstrip("/"), timeout=settings.upstream_timeout_s,
                              cookies=_no_cookies(), limits=httpx.Limits(max_connections=UPSTREAM_POOL,
                                                                         max_keepalive_connections=UPSTREAM_POOL))
            for _ in range(-(-n // UPSTREAM_POOL))]
        self.client = self.clients[0]
        self._client_busy = [0] * len(self.clients)             # event-loop only
        self.metrics = metrics or ProxyMetrics(MetricsRegistry())
        self._upstream_slots = settings.max_upstream_inflight   # event-loop only: no lock needed
        self._routing = 0                                       # requests inside _route (event loop only)
        self._image_reads = 0                                   # image requests being read (event loop only)
        self.stats = {"local": 0, "forwarded": 0, "passthrough": 0, "errors": 0}

    # ---- upstream -----------------------------------------------------------------
    async def forward(self, request: Request, body: bytes, kh: str | None) -> httpx.Response | Response:
        """Send the caller's request to Jev unchanged. Returns Jev's response, or a Jev-style error response
        of our own (back-off, overload, timeout, unreachable). Never marks a key as accepted: only a parsed
        /v1/systemone answer does (system_one)."""
        wait = self.keys.blocked_for(kh)
        if wait > 0:
            self.metrics.upstream.inc("backoff")
            return _error(429, "rate limited by the upstream API; retry later (jevstiller)", wait)
        if self._upstream_slots <= 0:
            self.metrics.upstream.inc("overload")
            return _error(503, "jevstiller is overloaded; retry shortly", 1)
        self._upstream_slots -= 1
        t0 = time.perf_counter()
        try:
            i = min(range(len(self.clients)), key=self._client_busy.__getitem__)
            self._client_busy[i] += 1
            try:
                # raw bytes: header values may hold any byte h11 accepts (obs-text); httpx would encode str
                # values as ASCII and fail on them
                # a caller's Connection header can't drop the bearer the proxy took its identity from: the key
                # would be accepted for a request Jev authenticated some other way (security audit run 5)
                drop = FORWARD_DROP | (_nominated(request.headers.raw) - {"authorization"})
                headers = [(k, v) for k, v in request.headers.raw if k.decode("latin-1").lower() not in drop]
                headers.append(UPSTREAM_ENCODINGS)
                for attempt in (0, 1):
                    req = self.clients[i].build_request(request.method, request.url.path,
                                                        params=request.query_params, headers=headers, content=body)
                    if not _under(req.url.path, self._base_path):
                        return _error(400, "invalid path (jevstiller)")
                    try:
                        resp = await self.clients[i].send(req)
                        break
                    except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError):
                        # Typically a pooled connection the upstream had just closed as idle (both sides
                        # time out around 5 s by default): 7 in 1.15M requests in the soak. Once, at once.
                        if attempt:
                            raise
                        self.metrics.upstream.inc("retried")
            finally:
                self._client_busy[i] -= 1
        except httpx.TimeoutException:
            self.metrics.upstream.inc("timeout")
            return _error(504, "upstream API timed out (jevstiller)")
        except httpx.InvalidURL:
            # the request's own URL can't be sent (a malformed path): the caller's error, not ours to log in full
            self.metrics.upstream.inc("invalid_url")
            return _error(400, "invalid request URL (jevstiller)")
        except httpx.HTTPError as e:
            log.warning("upstream unreachable: %s", type(e).__name__)
            self.metrics.upstream.inc("unreachable")
            return _error(502, "upstream API unreachable (jevstiller)")
        except Exception:
            # e.g. httpx.InvalidURL: a request the proxy could not send is a bad gateway, never a 500 that
            # skips the caller's cleanup
            log.exception("forwarding failed")
            self.metrics.upstream.inc("error")
            return _error(502, "could not forward the request (jevstiller)")
        finally:
            self._upstream_slots += 1
        self.metrics.upstream_latency.observe(time.perf_counter() - t0)
        self.metrics.upstream.inc(f"{resp.status_code // 100}xx")
        if resp.status_code == 429:
            self.keys.block(kh, _retry_after_s(resp.headers))
        elif resp.status_code in (401, 403):
            self.keys.revoke(kh)
        return resp

    @staticmethod
    def relay(resp: httpx.Response | Response, extra: Mapping[str, str] | None = None) -> Response:
        if isinstance(resp, Response):
            if extra:
                resp.headers.update(extra)
            return resp
        out = Response(resp.content, status_code=resp.status_code, headers=extra)
        # every upstream header, repeated ones (Set-Cookie) included, except those `extra` replaces
        drop = RESPONSE_DROP | _nominated(resp.headers.raw) | {k.lower() for k in (extra or {})}
        out.raw_headers.extend((k.lower(), v) for k, v in resp.headers.raw if k.decode("latin-1").lower() not in drop)
        return out

    # ---- handlers -----------------------------------------------------------------
    async def _body(self, request: Request) -> bytes:
        body = await request.body()                     # bounded while streaming by AccessMiddleware
        if len(body) > _body_limit(self.settings, request.method, request.scope.get("path", ""), request.headers.raw):
            raise _TooLarge()
        return body

    async def passthrough(self, request: Request) -> Response:
        body = await self._body(request)
        kh = self.keys.hash(_bearer(request))
        self.stats["passthrough"] += 1
        self.metrics.requests.inc("passthrough", "upstream")
        return self.relay(await self.forward(request, body, kh))

    async def system_one(self, request: Request) -> Response:
        t0 = time.perf_counter()
        body = await self._body(request)
        key = _bearer(request)
        kh = self.keys.hash(key)
        log_rec: dict[str, Any] = {"path": SYSTEM_ONE}
        ctype = request.headers.get("content-type", "")
        image: _images.ImageRequest | None = None
        req: Any = None
        multipart = ctype.lower().startswith("multipart/")
        small = len(body) <= self.settings.max_body_bytes
        # `body` goes to Jev as the caller sent it; `data` is what the proxy reads. typesafe-sdk 0.7.5 and later
        # send bodies of 1 KiB or more zstd-compressed: read as JSON they were `not_understood`, so such callers
        # got every answer from Jev and no task ever learned.
        data: bytes | None = body
        coding = _content_coding(request.headers.raw)
        if coding is not None:
            # decoded here only when that is as cheap as reading the JSON; a request with images is decoded where
            # it is read (_read_image), behind the same checks as the reading
            data = _unzstd(body, self.settings.max_body_bytes) if coding == "zstd" and small and not multipart else None
            if coding != "zstd" or _zstd is None or (data is None and small and not multipart):
                return await self._plain_forward(request, body, kh, ENCODED, t0, log_rec)
        if data is not None and not multipart and small:
            try:
                req = json.loads(data)
            except Exception:                           # includes RecursionError on absurd nesting
                req = None
        if multipart or not small or (isinstance(req, dict) and "assets" in req):
            # images (Jev 1.14): a multipart body, `assets`, or a body only a request with images may send
            if self.manager.image_encoder is None:
                return await self._plain_forward(request, body, kh, "images", t0, log_rec)
            if not (key and self.keys.verified(kh)):
                return await self._image_unverified(request, body, kh, t0, log_rec)
            if self._image_reads >= self.settings.max_image_reads:
                return await self._plain_forward(request, body, kh, "overloaded", t0, log_rec)
            self._image_reads += 1
            try:
                read = await anyio.to_thread.run_sync(self._read_image, ctype, body, data,
                                                      _images_requested(request.headers.raw))
            except Exception as e:                      # a mistake here forwards the request, never fails it
                log.warning("image request not readable (%s); forwarding", type(e).__name__)
                read = _images.UNREADABLE
            finally:
                self._image_reads -= 1
            if isinstance(read, str):                   # not one an image task can take: Jev decides
                return await self._plain_forward(request, body, kh, read, t0, log_rec)
            image, req = read, read.req
        if not (isinstance(req, dict) and set(req) <= KNOWN_FIELDS and isinstance(req.get("questions"), dict)
                and req["questions"] and isinstance(req.get("model"), str) and "state" in req and key):
            return await self._plain_forward(request, body, kh, "not_understood", t0, log_rec)

        # one routing per distinct choice or noul question; duplicates under other names share it
        groups: dict[str, list[str]] = {}
        specs: dict[str, dict] = {}
        others: list[str] = []
        noul = self.manager.noul_cutoffs is not None
        for name, q in req["questions"].items():
            try:
                if isinstance(q, dict) and q.get("type") == "choice" and isinstance(q.get("criteria"), dict):
                    spec = canonical_json([q.get("instructions"), q["criteria"]])
                elif (noul and isinstance(q, dict) and q.get("type") == "noul" and set(q) <= NOUL_FIELDS
                      and (q.get("criteria") is None or isinstance(q["criteria"], dict))):
                    # normalised as Task does: spellings of the same criteria ({}, {"true": null}, none) were one task
                    # but separate groups, each counted, stored and drawn once per request (security audit run 4)
                    c = q.get("criteria") or {}
                    if set(c) <= set(NOUL_LABELS):              # (anything else isn't a task: Jev decides)
                        c = {k: c.get(k) for k in NOUL_LABELS}
                    spec = canonical_json(["noul", q.get("instructions"), c])
                else:
                    others.append(name)
                    continue
            except Exception:
                others.append(name)
                continue
            groups.setdefault(spec, []).append(name)
            specs[spec] = q
        log_rec["questions"] = len(req["questions"])
        if not groups or len(groups) > self.settings.max_questions:
            return await self._plain_forward(request, body, kh, "too_many_questions" if groups else "no_choice",
                                             t0, log_rec)
        try:
            tenant = self.settings.tenant_for(kh)
        except Exception:
            log.exception("tenant lookup failed; forwarding")
            return await self._plain_forward(request, body, kh, "proxy_error", t0, log_rec)
        log_rec["tenant"] = tenant

        if not self.keys.verified(kh):
            # Never route, admit or answer for a key Jev hasn't accepted: forward first, learn afterwards.
            resp = await self.forward(request, body, kh)
            answer = _systemone_answer(resp)
            if answer is not None:
                self.keys.accept(kh)
            if answer is not None and not self._overloaded(image):  # record it, unless the encoder is saturated
                routings, _ = await self._route(groups, specs, tenant, req, image=image,
                                                answered=_answered(answer, groups, specs), kh=kh)
                if routings is not None:                # None: routing failed and released everything
                    try:
                        self._defer_all(routings, "key_unverified")
                    finally:
                        await self._finish(routings, groups, answer, resp, (time.perf_counter() - t0) * 1000)
                    log_rec["tasks"] = [r.key for r in routings.values()][:8]
            return self._upstream_reply(resp, {n: "key_unverified" for g in groups.values() for n in g}, t0,
                                        log_rec)

        if self._overloaded(image):                     # the local path would be slower than Jev: forward
            return await self._plain_forward(request, body, kh, "overloaded", t0, log_rec)
        routings, unsupported = await self._route(groups, specs, tenant, req, kh=kh, image=image)
        if routings is None:                            # routing itself failed: fail open
            return await self._plain_forward(request, body, kh, "proxy_error", t0, log_rec)
        log_rec["tasks"] = [r.key for r in routings.values()][:8]
        if not others and not unsupported and all(r.local for r in routings.values()):
            try:
                resp = await self._local_response(req, groups, routings)
            except Exception:
                log.exception("local answer failed; forwarding")
                self.stats["errors"] += 1
                return await self._plain_forward(request, body, kh, "proxy_error", t0, log_rec)
            self.stats["local"] += 1
            self.metrics.requests.inc("systemone", "local")
            self.metrics.questions.inc("local", by=sum(len(v) for v in groups.values()))
            self.metrics.latency.observe(time.perf_counter() - t0, "local")
            self._log(log_rec, "local", 200, t0, resp.headers.get(REQUEST_ID))
            return resp

        # to the teacher: the whole request, with the caller's key
        t_up = time.perf_counter()
        answer = resp = None
        try:                                            # whatever happens, the routed engines are released
            self._defer_all(routings, "co_deferred")
            resp = await self.forward(request, body, kh)
            answer = _systemone_answer(resp)
            if answer is not None:
                self.keys.accept(kh)                    # refresh
        finally:
            admitted = await self._finish(routings, groups, answer, resp, (time.perf_counter() - t_up) * 1000)
        if admitted and answer is not None:             # this answer made them tasks: record it as their first row
            more, _ = await self._route({s: groups[s] for s in admitted}, specs, tenant, req, image=image,
                                        answered=set(admitted),
                                        kh=kh)
            if more:
                try:
                    self._defer_all(more, "co_deferred")
                finally:
                    await self._finish(more, groups, answer, resp, (time.perf_counter() - t_up) * 1000)
        reasons = {}
        for spec, names in groups.items():
            r = routings.get(spec)
            for n in names:
                reasons[n] = (r.reason or "co_deferred") if r is not None else "unsupported"
        for n in others:
            reasons[n] = "unsupported"
        return self._upstream_reply(resp, reasons, t0, log_rec)

    def _read_image(self, ctype: str, body: bytes, data: bytes | None, requested: bool) -> _images.ImageRequest | str:
        """An image request as an image task can take it, or the reason it goes to Jev as it is. `data` is the
        body as the proxy reads it, None when it is compressed and not decoded yet.

        Decoded, a body may be as large as it could have been uncompressed: `max_body_bytes`, or Jev's limit for
        image requests when the compressed body is itself above `max_body_bytes` and so holds one of the
        `max_large_bodies` slots. A few KiB that decode to an image of several MiB would be held without one."""
        if data is None:
            s = self.settings
            limit = s.max_body_bytes if len(body) <= s.max_body_bytes else max(s.max_body_bytes, s.max_image_body_bytes)
            data = _unzstd(body, limit)
            if data is None:
                return ENCODED
        return _images.read(ctype, data, requested)

    def _overloaded(self, image: _images.ImageRequest | None = None) -> bool:
        """The shared encoder (the image encoder, for a request with an image) is so backed up that a local answer
        would take longer than `max_encoder_wait_ms`. Such requests go to Jev as they are: not routed, encoded or
        recorded. Without this, a burst beyond the encoder's capacity queued without bound, and callers hit their
        timeouts (the P6.4 load test)."""
        limit = self.settings.max_encoder_wait_ms
        enc = self.manager.image_encoder if image is not None else self.manager.encoder
        wait = getattr(enc, "expected_wait_s", None)
        per = getattr(enc, "time_per_text_s", None)
        pending = getattr(enc, "pending", None)
        if not limit or not callable(wait):
            return False
        if callable(pending) and pending() == 0 and self._routing == 0:
            # An idle encoder is not backed up, whatever it measured last. Letting this request through also
            # refreshes the estimate: one slow batch used to latch the gate shut until restart (audit run 2).
            return False
        # requests already routing wait for a worker thread before they reach the encoder's queue
        ahead = max(wait(), (self._routing + 1) * per()) if callable(per) else wait()
        if ahead * 1000 <= limit:
            return False
        self.metrics.questions.inc("overloaded")
        return True

    async def _plain_forward(self, request: Request, body: bytes, kh: str | None, reason: str, t0: float,
                             log_rec: dict, accept: bool = False) -> Response:
        """Forward without routing or recording anything (`accept`: a usable answer accepts the caller's key)."""
        self.stats["passthrough"] += 1
        self.metrics.unrouted.inc(reason)               # e.g. how much image traffic passes through (Jev 1.14)
        resp = await self.forward(request, body, kh)
        if accept and kh is not None and _systemone_answer(resp) is not None:
            self.keys.accept(kh)
        log_rec["reason"] = reason
        return self._upstream_reply(resp, None, t0, log_rec)

    async def _image_unverified(self, request: Request, body: bytes, kh: str | None, t0: float,
                                log_rec: dict) -> Response:
        """An image request from a key Jev hasn't accepted: forwarded unread. Reading an image body (parsing it,
        checking the image's header) costs far more than reading a text request, and nothing had checked the key
        before it (security audit run 5). Jev's answer accepts the key; its next image request is read."""
        return await self._plain_forward(request, body, kh, "key_unverified", t0, log_rec, accept=True)

    def _upstream_reply(self, resp: httpx.Response | Response, reasons: dict[str, str] | None, t0: float,
                        log_rec: dict) -> Response:
        self.stats["forwarded"] += 1
        self.metrics.requests.inc("systemone", "upstream")
        self.metrics.latency.observe(time.perf_counter() - t0, "upstream")
        extra = {"x-jevstiller-source": "upstream"}
        if reasons:
            for r in reasons.values():
                self.metrics.questions.inc(r)
            detail: Any = reasons if len(reasons) <= MAX_DETAIL_QUESTIONS else {"questions": len(reasons)}
            extra["x-jevstiller-detail"] = json.dumps(detail, separators=(",", ":"))
        out = self.relay(resp, extra)
        self._log(log_rec, "upstream", out.status_code, t0, out.headers.get(REQUEST_ID), reasons)
        return out

    def _log(self, rec: dict, source: str, status: int, t0: float, request_id: str | None,
             reasons: dict[str, str] | None = None) -> None:
        if not access_log.isEnabledFor(logging.INFO):
            return
        rec.update(source=source, status=status, request_id=request_id,
                   latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        if reasons:
            counts: dict[str, int] = {}
            for r in reasons.values():
                counts[r] = counts.get(r, 0) + 1
            rec["reasons"] = counts
        access_log.info(json.dumps(rec, separators=(",", ":")))

    async def _route(self, groups: Mapping[str, list[str]], specs: Mapping[str, dict], tenant: str,
                     req: dict, answered: set[str] | None = None, kh: str | None = None,
                     image: _images.ImageRequest | None = None) -> tuple[dict[str, Routing] | None, list[str]]:
        """Route each distinct question once. Returns (routings by spec, specs that can't be tasks), or
        (None, []) if routing failed unexpectedly (everything routed so far is released).

        `answered`: the specs Jev has already answered usably (the unverified-key path routes after Jev's
        answer). Otherwise Jev hasn't answered yet, and questions that aren't tasks yet are not counted towards
        admission here: `_finish` counts those Jev answers (a question Jev rejects never becomes a task)."""
        routings: dict[str, Routing] = {}
        unsupported: list[str] = []
        self._routing += 1
        try:
            # the state is the same for every question: canonical text and embedding once per request, and the
            # embedding only if some question is a task (requests that are only forwarded never pay for it). With
            # an image, the text stored is the state with the image's content hash, and the embedding the image's
            if image is not None:
                stexts, items, modality = [image.state_text], [image.image], "image"
                encoder = self.manager.image_encoder
            else:
                stexts = [state_text(req["state"])]
                encoder, items, modality = self.manager.encoder, stexts, "text"
            memo: list = []

            def X():
                if not memo:
                    memo.append(encoder.encode(items))
                return memo[0]
            for spec in groups:
                q = specs[spec]
                try:
                    admit = answered is not None and spec in answered
                    routings[spec] = await anyio.to_thread.run_sync(
                        lambda q=q, admit=admit: self.manager.route(
                            tenant, q.get("instructions"), q.get("criteria"), [req["state"]], req["model"],
                            stexts=stexts, X=X, admit=admit, caller=kh, kind=_kind(q), modality=modality))
                except ValueError:
                    unsupported.append(spec)            # not a valid task (e.g. one class): Jev decides
        except Exception:
            log.exception("routing failed; forwarding")
            self._defer_all(routings, "proxy_error")
            await self._finish(routings, groups, None, None, 0.0)   # releases; nothing is recorded
            self.stats["errors"] += 1
            return None, []
        finally:
            self._routing -= 1
        return routings, unsupported

    @staticmethod
    def _defer_all(routings: Mapping[str, Routing], reason: str) -> None:
        """The request goes to Jev as a whole: nothing in it is answered by a student."""
        for r in routings.values():
            if r.engine is not None:
                for i in range(len(r.routed.recs)):
                    r.engine.defer(r.routed, i, reason)

    def _teacher_output(self, a: Any, labels: Sequence[str], tokens: int, latency_ms: float, rid: str | None,
                        model: Any, kind: str = "choice") -> TeacherOutput | Exception:
        try:
            if not _usable(a, kind):
                raise ValueError(f"no {kind} answer")
            if kind == "noul":          # Jev's yes probability as two classes; the engine names the outcome
                p = float(a["noul"])
                label, probs, z = "true" if p >= 0.5 else "false", {"false": 1.0 - p, "true": p}, 1.0
                confidence = abs(2 * p - 1)
            else:
                probs = {c: float(a["probabilities"].get(c, 0.0)) for c in labels}
                z = sum(probs.values()) or 1.0
                label, confidence = str(a.get("choice")), float(a.get("confidence", 0.0))
            return TeacherOutput(label=label, probs={c: p / z for c, p in probs.items()},
                                 confidence=confidence, input_tokens=tokens,
                                 cost_usd=tokens * self.settings.price_per_mtok / 1e6, latency_ms=latency_ms,
                                 request_id=rid, model=f"jev:{model}" if isinstance(model, str) and model else None)
        except Exception as e:
            return RuntimeError(f"no usable teacher answer: {e}")

    async def _finish(self, routings: Mapping[str, Routing], groups: Mapping[str, list[str]], answer: dict | None,
                      resp: httpx.Response | Response | None, latency_ms: float) -> list[str]:
        """Complete every routing (always: it releases the engine) with Jev's answer to its question, or an
        error, which is not recorded. Questions not admitted yet count towards admission only if Jev answered
        them usably; returns the specs that became tasks just now. Shielded from cancellation: an engine that is
        never released stays loaded and undeletable."""
        with anyio.CancelScope(shield=True):
            return await self._finish_all(routings, groups, answer, resp, latency_ms)

    async def _finish_all(self, routings: Mapping[str, Routing], groups: Mapping[str, list[str]],
                          answer: dict | None, resp: httpx.Response | Response | None,
                          latency_ms: float) -> list[str]:
        admitted: list[str] = []
        try:
            tokens = int((answer or {}).get("usage", {}).get("input_tokens") or 0) // max(1, len(routings))
        except Exception:
            tokens = 0
        model = (answer or {}).get("model")
        rid = resp.headers.get(REQUEST_ID) if resp is not None else None
        answers = (answer or {}).get("answers") or {}
        for spec, r in routings.items():
            first = groups[spec][0]
            if r.engine is None:
                if r.uncounted and _usable(answers.get(first), r.task.kind):
                    try:
                        if await anyio.to_thread.run_sync(self.manager.observe, r):
                            admitted.append(spec)
                    except Exception:
                        log.exception("admission count for task %s failed", r.key)
                continue
            out = self._teacher_output(answers.get(first), r.task.labels, tokens, latency_ms, rid, model,
                                       r.task.kind)
            try:
                await anyio.to_thread.run_sync(self.manager.complete, r, [out] * len(r.routed.to_teacher), "jev")
            except Exception:
                log.exception("recording task %s failed", r.key)
        return admitted

    async def _local_response(self, req: dict, groups: Mapping[str, list[str]],
                              routings: Mapping[str, Routing]) -> Response:
        answers: dict[str, Any] = {}
        detail: dict[str, str] = {}
        model = None
        released: set[str] = set()
        try:
            for spec, names in groups.items():
                r = routings[spec]
                released.add(spec)                       # complete() releases the engine even if it raises
                [res] = await anyio.to_thread.run_sync(self.manager.complete, r, [], "jev")
                for name in names:     # confidence: Jev's definition, at least the floor the student was calibrated for
                    if r.task.kind == "noul":
                        answers[name] = {"type": "noul", "noul": _noul_value(res, r.task.cutoffs)}
                    else:
                        answers[name] = {"type": "choice", "choice": res.label,
                                         "confidence": res.confidence, "probabilities": res.probs}
                    detail[name] = res.source
                lineage = r.engine._teacher_model or ""
                model = model or (lineage[4:] if lineage.startswith("jev:") else None)
        finally:
            for spec, r in routings.items():             # a failure part-way: release the rest unrecorded
                if spec not in released and r.engine is not None:
                    self.manager._release(r.key)
        answers = {name: answers[name] for name in req["questions"] if name in answers}   # request order
        body = {"model": model or req["model"], "answers": answers, "usage": {"input_tokens": 0, "output_tokens": 0}}
        d: Any = detail if len(detail) <= MAX_DETAIL_QUESTIONS else {"questions": len(detail)}
        return JSONResponse(body, headers={REQUEST_ID: f"jvs_{uuid.uuid4().hex}", "x-jevstiller-source": "local",
                                           "x-jevstiller-detail": json.dumps(d, separators=(",", ":"))})

    # ---- local endpoints ------------------------------------------------------------
    async def healthz(self, request: Request) -> Response:
        """Liveness: the process answers. No counters here (it is usually unauthenticated)."""
        if request.method not in ("GET", "HEAD"):
            return _error(405, "method not allowed")
        return JSONResponse({"ok": True})


class _TooLarge(Exception):
    pass


class _Busy(Exception):
    """`max_large_bodies` requests with a body above `max_body_bytes` are already held."""


class _SlowBody(Exception):
    """The body didn't arrive within `body_timeout_s`."""


_BAD_PATH_CHARS = re.compile(r"[\x00-\x1f\x7f?#\\]|%(?:2e|2f|5c)|^//", re.IGNORECASE)
# control characters, ? and # (decoded from %xx), backslashes, dot, slash or backslash still percent-encoded after
# one decoding (%252e arrives as %2e), and a leading // (a scheme-relative URL to httpx): none appear in Jev's API,
# and each can be read differently by the proxy and by whatever resolves the forwarded URL


class AccessMiddleware:
    """Who may use the proxy at all, checked before anything else.

    GET/HEAD /healthz and /readyz (probes) skip the network and token checks; every other request must pass:
    client network (`allow_networks`, against the peer uvicorn reports), the shared token, a single
    Authorization header, no `.`/`..` path segments, and the body limit, enforced on the declared
    Content-Length and again while the body streams in (chunked bodies included).

    A request with images may be larger (`_body_limit`). Once more than `max_body_bytes` of its body has arrived it
    holds one of `max_large_bodies` slots, until its response is sent: the larger limit is 8 times the usual one by
    default, and without a cap 100 slow uploads could hold 3 GiB. Every body must arrive within `body_timeout_s`
    (408 otherwise): a slot taken on the declared length, before any byte, let 16 connections that sent only
    headers deny every large request for as long as they stayed open (security audit run 5).
    """

    def __init__(self, app, settings: ProxySettings, metrics: ProxyMetrics | None = None):
        import ipaddress
        self.app, self.settings, self.metrics = app, settings, metrics
        self.networks = [ipaddress.ip_network(n, strict=False) for n in settings.allow_networks]
        self._large = 0                                 # large bodies held (event loop only: no lock needed)

    def _client_allowed(self, scope) -> bool:
        if not self.networks:
            return True
        import ipaddress
        host = (scope.get("client") or ("",))[0]
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return False
        return any(ip in n for n in self.networks)

    async def _refuse(self, reason: str, status: int, detail: str, scope, receive, send,
                      retry_after: float | None = None) -> None:
        if self.metrics is not None:
            self.metrics.rejected.inc(reason)
        await _error(status, f"{detail} (jevstiller)", retry_after)(scope, receive, send)

    def _take_large(self) -> bool:
        if self._large >= self.settings.max_large_bodies:
            return False
        self._large += 1
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method = scope.get("path", ""), scope.get("method", "")
        if path in PROBE_PATHS and method in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        raw = scope.get("headers", [])
        if not self._client_allowed(scope):
            return await self._refuse("network", 403, "client network not allowed", scope, receive, send)
        token = self.settings.access_token
        if token:
            given = [v for k, v in raw if k.lower() == PROXY_TOKEN_HEADER.encode()]
            if len(given) != 1 or not hmac.compare_digest(given[0], token.encode()):
                return await self._refuse("token", 401, "missing or invalid x-jevstiller-token",
                                          scope, receive, send)
        if sum(1 for k, _ in raw if k.lower() == b"authorization") > 1:
            return await self._refuse("duplicate_auth", 400, "more than one Authorization header",
                                      scope, receive, send)
        if any(seg in (".", "..") for seg in path.split("/")) or _BAD_PATH_CHARS.search(path):
            # each of these can be rebuilt into a different path upstream than the one checked here (security
            # audits runs 2 and 3; see _BAD_PATH_CHARS)
            return await self._refuse("path", 400, "invalid path", scope, receive, send)
        limit, usual = _body_limit(self.settings, method, path, raw), self.settings.max_body_bytes
        lengths = [v for k, v in raw if k.lower() == b"content-length"]
        try:
            declared = int(lengths[-1]) if lengths else 0
        except ValueError:
            return await self._refuse("body", 400, "invalid content-length", scope, receive, send)
        if declared > limit:
            return await self._refuse("body", 413, "request body too large", scope, receive, send)
        busy = ("large_bodies", 503, "too many large requests at once; retry shortly")
        held = complete = False
        received = 0
        timeout = self.settings.body_timeout_s
        deadline = time.monotonic() + timeout if timeout else None

        async def limited_receive():
            nonlocal received, held, complete
            if deadline is None or complete:            # the body's deadline only (later receives: disconnects)
                message = await receive()
            else:
                try:
                    with anyio.fail_after(max(0.0, deadline - time.monotonic())):
                        message = await receive()
                except TimeoutError:
                    raise _SlowBody() from None
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                complete = complete or not message.get("more_body", False)
                if received > limit:
                    raise _TooLarge()
                if received > usual and not held:       # a slot once the bytes are here, not on the declared length
                    if not self._take_large():
                        raise _Busy()
                    held = True
            return message
        try:
            await self.app(scope, limited_receive, send)
        except _TooLarge:
            await self._refuse("body", 413, "request body too large", scope, receive, send)
        except _Busy:
            await self._refuse(*busy, scope, receive, send, retry_after=1)
        except _SlowBody:
            await self._refuse("body_timeout", 408, "request body too slow", scope, receive, send)
        finally:
            if held:
                self._large -= 1


def create_app(manager: TaskManager, settings: ProxySettings | None = None, keys: KeyRegistry | None = None,
               client: httpx.AsyncClient | None = None, closers: Sequence[Callable[[], Any]] = (),
               admin_token: str | None = None, metrics_public: bool = False,
               ready: Callable[[], dict[str, bool]] | None = None) -> Starlette:
    """The proxy as an ASGI app.

    - `admin_token` enables the admin API under /jevstiller/v1 and protects GET /metrics (unless
      `metrics_public`). Neither is ever forwarded upstream.
    - `ready()` returns named readiness checks for GET /readyz (all must be True); default: manager open.
    - On shutdown: close the upstream client and the manager, then call `closers` in order.
    """
    settings = settings or ProxySettings()
    keys = keys or KeyRegistry(secrets.token_bytes(32), settings.key_ttl_s)
    registry = MetricsRegistry()
    metrics = ProxyMetrics(registry)
    proxy = Proxy(manager, settings, keys, client, metrics)
    from . import __version__
    admin = Admin(manager, admin_token, stats=lambda: {"proxy": dict(proxy.stats)}, version=__version__)
    _task_gauges(registry, manager, keys)

    def _ready() -> dict[str, bool]:
        checks = {"manager": not manager._stop.is_set()}
        if ready is not None:
            checks.update(ready())
        return checks

    async def readyz(request: Request) -> Response:
        if request.method not in ("GET", "HEAD"):
            return _error(405, "method not allowed")
        checks = await anyio.to_thread.run_sync(_ready)
        ok = all(checks.values())
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    async def metrics_endpoint(request: Request) -> Response:
        if not metrics_public:
            if (denied := admin.authorized(request)) is not None:
                return denied
        if request.method != "GET":
            return _error(405, "method not allowed")
        return Response(await anyio.to_thread.run_sync(registry.render),
                        media_type="text/plain; version=0.0.4; charset=utf-8")

    async def local_not_found(request: Request) -> Response:
        return _error(404, "not found")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        for c in proxy.clients:
            await c.aclose()
        await anyio.to_thread.run_sync(manager.close)
        for close in closers:
            await anyio.to_thread.run_sync(close)

    async def client_gone(request: Request, exc: Exception) -> Response:
        # the caller hung up while sending its request: nobody to answer, and not the proxy's error
        return Response(status_code=499)

    app = Starlette(exception_handlers={ClientDisconnect: client_gone}, routes=[
        Route(SYSTEM_ONE, proxy.system_one, methods=["POST"]),
        Route("/healthz", proxy.healthz, methods=ALL_METHODS),
        Route("/readyz", readyz, methods=ALL_METHODS),
        Route("/metrics", metrics_endpoint, methods=ALL_METHODS),
        *admin.routes(),
        Route("/jevstiller/{rest:path}", local_not_found, methods=ALL_METHODS),   # never forwarded
        Route("/{path:path}", proxy.passthrough, methods=ALL_METHODS),
    ], lifespan=lifespan)
    app.state.proxy = proxy
    app.state.metrics = registry
    app.add_middleware(AccessMiddleware, settings=settings, metrics=metrics)
    return app


def _task_gauges(registry: MetricsRegistry, manager: TaskManager, keys: KeyRegistry) -> None:
    def tasks():
        return [((), len(manager.tasks()))]

    def loaded():
        return [((), len(manager.loaded()))]

    def memory():
        return [((), manager.memory_mb() * 2**20)]

    def training():
        stats = getattr(manager.train_executor, "stats", None)
        if not callable(stats):
            return []
        s = stats()
        return [(("running",), s["running"]), (("queued",), s["queued"])]

    def verified_keys():
        now = time.monotonic()
        with keys._lock:
            return [((), sum(1 for t in keys._verified.values() if now - t < keys.ttl_s))]

    def per_task():
        out = []
        for key in manager.loaded():
            with manager._lock:
                e = manager._engines.get(key)
            if e is not None:
                out.append(((key, e._prod.name if e._prod else "-", e.mode), e._training_priority()))
        return out

    def dropped():
        from ._store import dropped_records
        return [((), dropped_records())]

    def encoder_wait():
        wait = getattr(manager.encoder, "expected_wait_s", None)
        return [((), wait())] if callable(wait) else []

    registry.gauge("jevstiller_tasks", "Registered tasks", fn=tasks)
    registry.gauge("jevstiller_encoder_wait_seconds", "How long a request would now wait for the shared encoder",
                   fn=encoder_wait)
    registry.counter_fn("jevstiller_store_dropped_records_total",
                        "Records the sample stores failed to write (disk full, I/O errors)", fn=dropped)
    registry.gauge("jevstiller_tasks_loaded", "Tasks loaded in memory", fn=loaded)
    registry.gauge("jevstiller_student_memory_bytes", "Memory held by loaded students", fn=memory)
    registry.gauge("jevstiller_training_jobs", "Training jobs by state", ["state"], fn=training)
    registry.gauge("jevstiller_verified_keys", "API keys accepted by Jev within the TTL", fn=verified_keys)
    registry.gauge("jevstiller_task_teacher_calls_per_minute", "Recent teacher-call rate per loaded task",
                   ["task", "production", "mode"], fn=per_task)
