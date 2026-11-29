"""Compressed request bodies. typesafe-sdk 0.7.5 and later send bodies of 1 KiB or more with
`Content-Encoding: zstd` (always on Python 3.14, with its `zstd` extra before). The proxy read every body as JSON,
so such a request was `not_understood`: Jev answered it, and nothing was learned or ever answered locally.

Now the proxy decodes one zstd frame, up to the size the body could have had uncompressed, and reads that. Jev
still gets the caller's bytes. Anything else compressed is forwarded unread and counted
(`jevstiller_unrouted_total{reason="content_encoding"}`)."""
import gzip
import json
from importlib.metadata import version

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from test_proxy import GOOD, LABELS, QUESTION, FakeJev, client, sent, serve, ts, zstd

from jevstiller import Admission, Config, HashEncoder, SyntheticWorld, TaskManager
from jevstiller import _server as server
from jevstiller.server import KeyRegistry, ProxySettings, create_app

LIMIT = 4_000                                           # max_body_bytes here (small, so the bodies are)
REQUEST = {"state": "my card was charged twice, " * 60, "model": "jev-latest", "questions": {"label": QUESTION}}
PLAIN = json.dumps(REQUEST).encode()                    # ~1.8 KiB: above the SDK's 1 KiB, under LIMIT
UNROUTED = 'jevstiller_unrouted_total{reason="content_encoding"}'


class RecordingJev:
    """Answers what it can read as Jev would (zstd included), and keeps each body and coding as it arrived."""

    def __init__(self):
        self.got: list[tuple[str | None, bytes]] = []

    async def system_one(self, request: Request):
        self.got.append((", ".join(request.headers.getlist("content-encoding")) or None, await request.body()))
        try:
            questions = json.loads(await sent(request))["questions"]
        except Exception:
            return JSONResponse({"detail": "could not read the request body"}, 400)
        probs = {c: 0.9 if c == "billing" else 0.025 for c in LABELS}
        return JSONResponse({"model": "jev-1.14.0", "usage": {"input_tokens": 400, "output_tokens": 1},
                             "answers": {n: {"type": "choice", "choice": "billing", "confidence": 0.875,
                                             "probabilities": probs} for n in questions}},
                            headers={"x-typesafe-request-id": f"req_{len(self.got)}"})

    def app(self):
        return Starlette(routes=[Route("/v1/systemone", self.system_one, methods=["POST"])])


@pytest.fixture
def stack(tmp_path):
    jev = RecordingJev()
    m = TaskManager(tmp_path, None, HashEncoder(dim=64), Config(training="manual"),
                    admission=Admission(min_requests=1), janitor_interval_s=3600)
    with serve(jev.app()) as up:
        app = create_app(m, ProxySettings(upstream=up, max_body_bytes=LIMIT), KeyRegistry(b"salt", 3600))
        with serve(app) as proxy:
            yield proxy, jev, m, app
    m.close()


def post(proxy, body: bytes, *codings: str):
    headers = [("authorization", f"Bearer {GOOD}"), ("content-type", "application/json")]
    return httpx.post(f"{proxy}/v1/systemone", content=body, timeout=10,
                      headers=headers + [("content-encoding", c) for c in codings])


def rows(m: TaskManager) -> int:
    e = m.engine(m.tasks()[0].key)
    e.store.flush()
    return e.store.counts(e.task.version)["total"]


def streamed(data: bytes, window_log: int) -> bytes:
    """One frame that declares a window of 2**window_log bytes (and no content size), whatever `data`'s length."""
    c = zstd.ZstdCompressor(options={zstd.CompressionParameter.window_log: window_log})
    return c.compress(data) + c.flush()


# ---- read, and still sent to Jev as the caller sent it ---------------------------------------------------------

def test_a_zstd_body_is_read_and_reaches_jev_as_it_was_sent(stack):
    proxy, jev, m, app = stack
    packed = zstd.compress(PLAIN)
    for coding in ("zstd", "Zstd", "ZSTD"):
        r = post(proxy, packed, coding)
        assert r.status_code == 200 and r.headers["x-jevstiller-source"] == "upstream"
        assert set(json.loads(r.headers["x-jevstiller-detail"])) == {"label"}       # routed: a reason per question
    assert [body for _, body in jev.got] == [packed] * 3                # Jev gets the caller's bytes, still labelled
    assert [c for c, _ in jev.got] == ["zstd", "Zstd", "ZSTD"]
    assert len(m.tasks()) == 1 and rows(m) == 3                        # one task, a row per answer
    post(proxy, PLAIN)                                                  # uncompressed: the same question, the same task
    assert len(m.tasks()) == 1 and rows(m) == 4
    assert UNROUTED not in app.state.metrics.render()


def test_the_sdks_own_requests_are_learned_and_answered_locally(tmp_path):
    """The unmodified SDK, a question long enough for it to compress, and a task trained behind the proxy."""
    if tuple(int(p) for p in version("typesafe-sdk").split(".")[:3]) < (0, 7, 5):
        pytest.skip("this typesafe-sdk sends every body uncompressed")
    world = SyntheticWorld(LABELS, seed=1)
    jev = FakeJev(world)
    cfg = Config(audit_rate=0.05, min_train_samples=400, min_samples_per_class=20, min_calib_samples=150,
                 min_new_samples=10**9, shadow_min_samples=150, seed=0, training="inline")
    question = ts.Choice(instructions=QUESTION["instructions"],
                         criteria={c: f"Messages for the {c} team. " * 12 for c in LABELS})    # ~1.6 KiB of criteria
    with serve(jev.app()) as upstream:
        m = TaskManager(tmp_path, None, HashEncoder(dim=512), cfg, target_agreement=0.95,
                        admission=Admission(min_requests=1), janitor_interval_s=3600)
        app = create_app(m, ProxySettings(upstream=upstream), KeyRegistry(b"salt", 3600))
        with serve(app) as proxy:
            c, local = client(proxy), 0
            for text, _ in world.sample(3000):
                r = c.system_one(state=text, questions={"label": question})
                local += r.raw_http_response.headers["x-jevstiller-source"] == "local"
                if local >= 50:
                    break
            assert jev.last_headers.get("content-encoding") == "zstd"   # the SDK did compress what Jev got
            assert local >= 50, m.engine(m.tasks()[0].key).status().report()
            assert UNROUTED not in app.state.metrics.render()
        m.close()


# ---- forwarded unread ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("body,codings", [
    pytest.param(gzip.compress(PLAIN), ["gzip"], id="another coding"),
    pytest.param(zstd.compress(zstd.compress(PLAIN)), ["zstd, zstd"], id="two codings"),
    pytest.param(zstd.compress(PLAIN), ["zstd", "zstd"], id="two headers"),
    pytest.param(PLAIN, ["identity"], id="identity"),
    pytest.param(PLAIN, ["zstd"], id="not compressed at all"),
    pytest.param(zstd.compress(PLAIN) + b"\n", ["zstd"], id="bytes after the frame"),
    pytest.param(zstd.compress(PLAIN[:900]) + zstd.compress(PLAIN[900:]), ["zstd"], id="a second frame"),
    pytest.param(zstd.compress(PLAIN)[:-8], ["zstd"], id="a frame cut short"),
    pytest.param(streamed(PLAIN, server.ZSTD_WINDOW_LOG + 1), ["zstd"], id="a window above 8 MiB"),
])
def test_what_the_proxy_does_not_decode_goes_to_jev_unread(stack, body, codings):
    proxy, jev, m, app = stack
    r = post(proxy, body, *codings)
    assert r.headers["x-jevstiller-source"] == "upstream" and "x-jevstiller-detail" not in r.headers
    assert jev.got == [(", ".join(codings), body)]                      # Jev's to accept or refuse
    assert m.tasks() == [] and f"{UNROUTED} 1" in app.state.metrics.render()


def test_a_small_body_cannot_expand_past_the_body_limit(stack):
    """Uncompressed, a body above `max_body_bytes` gets a 413 before it is held. A few hundred bytes that decode to
    more are not decoded past the limit, and nothing of them is parsed: forwarded as they came."""
    proxy, jev, m, app = stack
    big = json.dumps({**REQUEST, "state": "a" * 50 * LIMIT}).encode()
    packed = zstd.compress(big)
    assert len(packed) < LIMIT // 10 and len(big) > 50 * LIMIT
    r = post(proxy, packed, "zstd")
    assert r.status_code == 200 and jev.got == [("zstd", packed)]
    assert m.tasks() == [] and f"{UNROUTED} 1" in app.state.metrics.render()
    assert post(proxy, big[:LIMIT + 1]).status_code == 413              # as before, for a body sent that large


def test_unzstd_gives_one_whole_frame_within_the_limit_or_nothing():
    data = b"refund " * 1000
    packed = zstd.compress(data)
    assert server._unzstd(packed, len(data)) == data
    assert server._unzstd(packed, len(data) - 1) is None                # one byte over
    assert server._unzstd(streamed(data, 10), len(data)) == data        # no declared size: the limit still holds
    assert server._unzstd(streamed(data, 10), len(data) - 1) is None
    assert server._unzstd(zstd.compress(b""), 0) == b""
    for bad in (b"", data, packed + packed, packed + b"\0", packed[:-1], gzip.compress(data)):
        assert server._unzstd(bad, 10 * len(data)) is None
    wide = streamed(data, server.ZSTD_WINDOW_LOG + 1)
    assert zstd.decompress(wide) == data and server._unzstd(wide, len(data)) is None
    assert server._unzstd(streamed(data, server.ZSTD_WINDOW_LOG), len(data)) == data


def test_without_a_zstd_decoder_compressed_bodies_are_forwarded(stack, monkeypatch):
    proxy, jev, m, app = stack
    monkeypatch.setattr(server, "_zstd", None)                          # a Python built without zstd
    packed = zstd.compress(PLAIN)
    assert post(proxy, packed, "zstd").status_code == 200 and jev.got == [("zstd", packed)]
    assert m.tasks() == [] and f"{UNROUTED} 1" in app.state.metrics.render()
