"""Regression tests for security audit run 5 (2026-10-24). See docs/security.md."""
import base64
import contextlib
import io
import json
import os
import socket
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
import types
import zlib

import httpx
import numpy as np
import pytest
from test_audit_fixes import Upstream, _body
from test_image_tasks import HEADER as IMAGES
from test_image_tasks import QUESTION as IMAGE_Q
from test_image_tasks import ColourEncoder, ColourJev, png, request_body
from test_images import ImageJev
from test_proxy import GOOD, serve

from jevstiller import Admission, Config, HashEncoder, Jevstiller, Task, TaskManager, _images
from jevstiller._images import UNREADABLE
from jevstiller.encoders import BatchingEncoder
from jevstiller.encoders._image import check_image
from jevstiller.server import KeyRegistry, ProxySettings, create_app

LABELS = ["billing", "technical", "cancellation", "sales", "other"]
QA, QB = "Which team handles this?", "Which team handles this, really?"


def _cfg(**kw):
    base = dict(audit_rate=0.05, min_train_samples=400, min_samples_per_class=20, min_calib_samples=150,
                min_new_samples=10**9, shadow_min_samples=150, training="inline", train_threads=1)
    return Config(**{**base, **kw})


def _rows(m, tmp_path, question, where="1"):
    key = m.resolve("acme", question, LABELS)[0]
    m.engine(key).store.flush()
    with sqlite3.connect(tmp_path / "tasks" / key / "samples.sqlite") as c:
        return c.execute(f"SELECT channel, split, COUNT(*) FROM samples WHERE {where} GROUP BY 1, 2").fetchall()


def test_a_task_reloaded_before_every_request_is_still_audited(tmp_path, teacher, world):
    """1: every engine load restarted the audit draw at the same first number (0.637 for seed 0), so a task whose
    engine was reloaded before each request (more active tasks than max_loaded, or a caller cycling its own) was
    never audited: no drift fallback, no shadow judged. The draw's position now survives an unload."""
    m = TaskManager(tmp_path, teacher, HashEncoder(dim=512), _cfg(audit_rate=0.1), max_loaded=1,
                    admission=Admission(1), target_agreement=0.9, janitor_interval_s=3600)
    for _ in range(30):                                  # A alone until its student answers
        res = m.classify("acme", QA, LABELS, [t for t, _ in world.sample(200)])
        if any(r.source.startswith("student") for r in res):
            break
    keyA = m.resolve("acme", QA, LABELS)[0]
    assert m.engine(keyA)._prod is not None
    m.engine(keyA).store.flush()
    last = m.engine(keyA).store.max_id()
    loads = m.loads
    for _ in range(300):                                 # A and B in turn: each request reloads its engine
        m.classify("acme", QA, LABELS, [world.sample(1)[0][0]])
        m.classify("acme", QB, LABELS, [world.sample(1)[0][0]])
    assert m.loads - loads >= 550
    audits = sum(n for ch, _, n in _rows(m, tmp_path, QA, f"id > {last}") if ch == "audit")
    assert audits >= 8                                   # ~30 expected at 10%; 0 before the fix (0.637 > 0.1)
    m.close()


def test_rows_of_a_task_reloaded_before_every_request_still_reach_calibration(tmp_path, teacher, world):
    """1: the split draw restarted too, so every row of such a task landed in the same split, and it never got the
    calibration rows a first student needs (or never any training rows)."""
    m = TaskManager(tmp_path, teacher, HashEncoder(dim=512), _cfg(), max_loaded=1, admission=Admission(1),
                    janitor_interval_s=3600)
    for _ in range(200):
        m.classify("acme", QA, LABELS, [world.sample(1)[0][0]])
        m.classify("acme", QB, LABELS, [world.sample(1)[0][0]])
    splits = {s: n for ch, s, n in _rows(m, tmp_path, QB) if ch == "bootstrap"}
    assert splits.get("calib", 0) >= 15 and splits.get("train", 0) >= 100   # ~40 / ~160 expected
    m.close()


def test_a_servers_draws_are_keyed_and_a_replays_are_not(tmp_path, teacher):
    """1: the draws were seeded from public values (the config seed and the task version), so a caller who knew
    the question could compute which of its requests would be audited or held out. With a hash key (the server's
    salt) they are keyed with it; without one (a replay), unchanged."""
    task = Task(name="q", instructions=QA, classes=LABELS)
    plain = Jevstiller(task, teacher, tmp_path / "a", config=Config(seed=0))
    keyed = Jevstiller(task, teacher, tmp_path / "b", config=Config(seed=0), hash_key=b"salt")
    other = Jevstiller(task, teacher, tmp_path / "c", config=Config(seed=0), hash_key=b"other")
    first = [e.rng.random(4).tolist() for e in (plain, keyed, other)]
    assert first[0] == np.random.default_rng(0).random(4).tolist()
    assert first[1] != first[0] and first[2] != first[1]
    assert plain.store.split_state() != keyed.store.split_state()
    for e in (plain, keyed, other):
        e.close()


class _Tokenizer:
    """A slow encoder that refuses what the tokenizers library refuses (a lone surrogate: TypeError), so that
    concurrent calls queue up into one batch."""

    def __init__(self):
        self.inner = HashEncoder(dim=64)
        self.id, self.dim, self.sizes = self.inner.id, self.inner.dim, []

    def encode(self, texts):
        self.sizes.append(len(texts))
        time.sleep(0.05)
        if any("poison" in t or any(0xD800 <= ord(c) <= 0xDFFF for c in t) for t in texts):
            raise TypeError("TextEncodeInput must be Union[TextInputSequence, ...]")
        return self.inner.encode(texts)


def test_one_callers_bad_text_fails_only_its_own_call():
    """2: the shared encoder merged every queued call into one batch and, when it raised, failed every call in it,
    so one request the tokenizer refused cost every other caller in the batch its local answer and training row."""
    enc = BatchingEncoder(_Tokenizer())
    results: dict = {}

    def call(name, text):
        try:
            results[name] = enc.encode([text])
        except Exception as e:
            results[name] = e
    first = threading.Thread(target=call, args=("first", "keeps the worker busy"))
    first.start()
    time.sleep(0.01)                                     # the rest queue up behind it, as one batch
    ts = [threading.Thread(target=call, args=(f"good{i}", f"honest text {i}")) for i in range(5)]
    ts.append(threading.Thread(target=call, args=("bad", "poison")))
    [t.start() for t in ts]
    [t.join() for t in [first, *ts]]
    assert max(enc.inner.sizes) >= 6                     # they were one batch
    assert isinstance(results["bad"], TypeError)
    assert all(results[f"good{i}"].shape == (1, 64) for i in range(5))
    enc.close()


def test_a_lone_surrogate_is_encoded():
    """2: a JSON escape such as \\udc80 becomes a lone surrogate, which the model encoders' tokenizer refuses; it is
    replaced before encoding, so the request that carried it is served too."""
    enc = BatchingEncoder(_Tokenizer())
    X = enc.encode(["hello \udc80"])
    assert np.allclose(X, HashEncoder(dim=64).encode(["hello \ufffd"]))
    enc.close()


# ---- the image path (3, 4, 8) and the HTTP layer (6, 7) -------------------------------------------------------

@contextlib.contextmanager
def _image_proxy(tmp_path, upstream_app=None, verified=True, image_encoder=True, **settings):
    """A proxy with an image encoder in front of a mock Jev that answers anything (ImageJev)."""
    with serve(upstream_app or ImageJev().app()) as upstream:
        m = TaskManager(tmp_path, None, HashEncoder(dim=64), _cfg(), admission=Admission(1),
                        janitor_interval_s=3600, image_encoder=ColourEncoder() if image_encoder else None)
        keys = KeyRegistry(b"salt", 3600)
        if verified:
            keys.accept(keys.hash(GOOD))
        app = create_app(m, ProxySettings(upstream=upstream, **settings), keys)
        with serve(app) as proxy:
            yield proxy, app, keys
        m.close()


def _send(proxy, content_type, body, **headers):
    return httpx.post(f"{proxy}/v1/systemone", content=body, timeout=30,
                      headers={"authorization": f"Bearer {GOOD}", "content-type": content_type, **IMAGES, **headers})


def test_a_boundary_hidden_in_another_parameter_is_not_read():
    """3: the boundary was the first `boundary=` anywhere in Content-Type, even inside another parameter's quoted
    value, so the proxy and Jev (reading the real parameter) could frame one body differently, and the proxy record
    Jev's answer about one image against another. Now: exactly one, parsed as standard parsers parse it."""
    ct, body = request_body(png("red"))
    b = ct.split("boundary=")[1]
    assert isinstance(_images.read(ct, body, True), _images.ImageRequest)
    assert _images.read(f'multipart/form-data; foo="x; boundary={b}"; boundary=REAL', body, True) == UNREADABLE
    assert _images.read(f"{ct}; boundary=OTHER", body, True) == UNREADABLE


def test_an_asset_with_two_sources_is_not_read():
    """3: with both `part` and `data_base64`, the proxy used the part, on the unverified assumption that Jev does."""
    asset = {"type": "image", "part": "asset-0", "format": "png",
             "data_base64": base64.b64encode(png("green")).decode()}
    ct, body = request_body(png("red"), asset=asset)
    assert _images.read(ct, body, True) == _images.INVALID


def test_bytes_after_the_image_are_not_read():
    """3: an image part with bytes after the image's end passed (Pillow ignores them), so the image the proxy
    embedded could carry what another reader frames as more of the request."""
    ct, body = request_body(png("red") + b"\r\n--REAL\r\nmore")
    assert _images.read(ct, body, True) == _images.SCOPE


def test_malformed_image_requests_are_forwarded_not_failed(tmp_path):
    """8: these raised out of the reader and the caller got a 500, not Jev's answer."""
    ref = "<image:1>"
    data = base64.b64encode(png("red")).decode()

    def js(assets, state=f'"{ref}"'):
        return (f'{{"state": {state}, "model": "jev-latest", "questions": {json.dumps({"label": IMAGE_Q})}, '
                f'"assets": {json.dumps(assets)}}}').encode()
    deep = "[" * 1200 + "]" * 1200
    bodies = [js({ref: {"type": "image", "data_base64": data, "format": {}}}),
              js({ref: {"type": "image", "data_base64": data, "format": []}}),
              js({ref: {"type": "image", "data_base64": data, "format": "png"}},
                 state=f'{{"photo": "{ref}", "deep": {deep}}}')]
    ct, mixed = request_body(png("red"), extra_parts=[("asset-1", "image/png", png("blue"))],
                             asset={"type": "image", "part": "asset-0"})
    mixed = mixed.replace(b'"assets": {', b'"assets": {"<image:2>": {"type": "image", "part": 5}, ', 1)
    with _image_proxy(tmp_path) as (proxy, _, _):
        for body in bodies:
            r = _send(proxy, "application/json", body)
            assert r.status_code == 200 and r.headers["x-jevstiller-source"] == "upstream", r.text
        r = _send(proxy, ct, mixed)
        assert r.status_code == 200 and r.headers["x-jevstiller-source"] == "upstream", r.text


def test_an_unaccepted_keys_image_requests_are_forwarded_unread(tmp_path, monkeypatch):
    """4: an image body was parsed, and its image's header checked, before anything had checked the caller's key:
    up to 800 MiB and seconds of CPU per request from anyone who could reach the port. Now a key Jev hasn't accepted
    is forwarded unread, Jev's answer accepts it, and its next image request is read."""
    reads = []
    real = _images.read
    monkeypatch.setattr(_images, "read", lambda *a: reads.append(1) or real(*a))
    ct, body = request_body(png("red"))
    with _image_proxy(tmp_path, verified=False) as (proxy, app, keys):
        r = _send(proxy, ct, body)
        assert r.status_code == 200 and r.headers["x-jevstiller-source"] == "upstream"
        assert reads == [] and keys.verified(keys.hash(GOOD))
        assert 'jevstiller_unrouted_total{reason="key_unverified"} 1' in app.state.metrics.render()
        _send(proxy, *request_body(png("blue")))
        assert reads == [1]


def test_image_reads_are_capped(tmp_path, monkeypatch):
    """4: nothing bounded how many image bodies were read at once beyond anyio's 40 threads; past the cap they are
    forwarded."""
    monkeypatch.setattr(_images, "read", lambda *a: pytest.fail("read past the cap"))
    with _image_proxy(tmp_path, max_image_reads=0) as (proxy, app, _):
        r = _send(proxy, *request_body(png("red")))
        assert r.status_code == 200 and r.headers["x-jevstiller-source"] == "upstream"
        assert 'jevstiller_unrouted_total{reason="overloaded"} 1' in app.state.metrics.render()


def test_a_json_body_with_too_many_items_is_not_parsed(monkeypatch):
    """4: a 32 MiB `[{},{},...]` body cost ~800 MiB to parse; 16 at once went past a 4 GiB container."""
    body = b"[" + b"{}," * 60_000 + b"{}]"
    monkeypatch.setattr(_images.json, "loads", lambda *a, **k: pytest.fail("parsed"))
    assert _images.read("application/json", body, True) == UNREADABLE


def _png_with(chunk: bytes, n: int) -> bytes:
    """png("red") with `n` copies of a chunk (type + data) before its pixel data."""
    data = png("red")
    one = struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk))
    return data[:33] + one * n + data[33:]               # after the signature and IHDR


def test_pngs_with_many_chunks_before_their_pixels_are_refused():
    """4: Pillow reads every chunk before IDAT (and inflates each zTXt up to 1 MiB) in the header check:
    325,000 empty chunks took 0.7 s, 63 zTXt chunks 64 MiB."""
    assert check_image(_png_with(b"prVt", 4)).ok
    assert not check_image(_png_with(b"prVt", 300)).ok
    ztxt = b"zTXtk\x00\x00" + zlib.compress(b"x" * 1000)
    assert check_image(_png_with(ztxt, 2)).ok
    assert not check_image(_png_with(ztxt, 9)).ok


def _jpeg_with_exif(exif: bytes) -> bytes:
    """A 400 x 400 JPEG with this EXIF, in as many segments as it takes (Pillow joins them)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (400, 400)).save(buf, "JPEG")
    segments = [b"Exif\0\0" + exif[i:i + 65_000] for i in range(0, len(exif), 65_000)]
    return (buf.getvalue()[:2] + b"".join(b"\xff\xe1" + struct.pack(">H", len(s) + 2) + s for s in segments)
            + buf.getvalue()[2:])


def _exif_tags(n: int, size: int) -> bytes:
    """EXIF with `n` tags that all point at the same `size` bytes."""
    tags = b"".join(struct.pack("<HHLL", tag, 7, size, 8) for tag in range(1, n + 1))
    return b"II*\0" + struct.pack("<LH", 8, n) + tags + bytes(4 + size)


@pytest.mark.filterwarnings("ignore:Tag data larger than file")
def test_exif_tags_that_share_their_bytes_are_not_each_copied():
    """Open item: Pillow reads a JPEG's EXIF when it opens the file. Before 13 it copied every tag's bytes, also where
    they all point at one block: 2,000 tags in a 222 KiB file took ~380 MiB."""
    check_image(_jpeg_with_exif(_exif_tags(1, 100)))         # the first EXIF imports Pillow's reader: not counted
    data = _jpeg_with_exif(_exif_tags(500, 100_000))         # 109 kB; 50 MB if every tag is copied
    tracemalloc.start()
    try:
        check_image(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000


@pytest.mark.filterwarnings("ignore:Tag data larger than file")
def test_jpegs_with_many_exif_segments_are_refused():
    """Open item: 65,535 tags (13 segments) took 0.5 s of CPU per check, on Pillow 13 too."""
    assert check_image(_jpeg_with_exif(_exif_tags(100, 100))).ok
    assert not check_image(_jpeg_with_exif(_exif_tags(65_535, 100))).ok
    assert not check_image(_jpeg_with_exif(b"Exif\0\0" * 100)).ok      # quadratic in their number before Pillow 13


def test_connection_cannot_drop_the_bearer(tmp_path):
    """6: a caller could name `authorization` in Connection; the proxy then forwarded the request without the bearer
    it had taken the caller's identity from, and accepted that key if Jev authenticated another credential."""
    up = Upstream()
    with serve(up.app()) as upstream:
        m = TaskManager(tmp_path, None, HashEncoder(dim=64), _cfg(), admission=Admission(1), janitor_interval_s=3600)
        app = create_app(m, ProxySettings(upstream=upstream), KeyRegistry(b"salt", 3600))
        with serve(app) as proxy:
            r = httpx.post(f"{proxy}/v1/systemone", json=_body(), timeout=10,
                           headers={"Authorization": f"Bearer {GOOD}", "Connection": "authorization"})
        m.close()
    assert r.status_code == 200
    assert up.requests[-1][2].get("authorization") == f"Bearer {GOOD}"


def _headers_only(port: int, length: int, body: bytes = b"") -> socket.socket:
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall((f"POST /v1/systemone HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {GOOD}\r\n"
               f"TypeSafe-Danger-Zone-Images: true\r\nContent-Type: application/json\r\n"
               f"Content-Length: {length}\r\n\r\n").encode() + body)
    return s


def test_a_connection_that_sends_only_headers_holds_no_large_body_slot(tmp_path):
    """7: a large-body slot was taken on the declared Content-Length, before any byte arrived, and nothing bounded
    how long the body could take: 16 connections that sent only headers denied every caller's large request."""
    with _image_proxy(tmp_path, image_encoder=False, max_body_bytes=2_000, max_image_body_bytes=20_000,
                      max_large_bodies=1) as (proxy, _, _):
        idle = _headers_only(int(proxy.rsplit(":", 1)[1]), 15_000)
        time.sleep(0.3)
        r = _send(proxy, "application/json", b"x" * 10_000)
        idle.close()
    assert r.status_code == 200


def test_a_body_that_never_arrives_gets_408(tmp_path):
    """7: with no body deadline, a request whose body stopped arriving held its connection (and, past 4 MiB, its
    slot) for as long as the client kept it open."""
    with _image_proxy(tmp_path, image_encoder=False, body_timeout_s=0.5) as (proxy, _, _):
        s = _headers_only(int(proxy.rsplit(":", 1)[1]), 15_000, b"x" * 100)
        s.settimeout(5)
        reply = s.recv(4096)
        s.close()
    assert reply.startswith(b"HTTP/1.1 408")


def _trained(tmp_path, teacher, world, encoder):
    m = TaskManager(tmp_path, teacher, encoder, _cfg(), admission=Admission(1), target_agreement=0.9,
                    janitor_interval_s=3600)
    for _ in range(30):
        if any(r.source.startswith("student") for r in m.classify("acme", QA, LABELS, [t for t, _ in world.sample(200)])):
            break
    key = m.resolve("acme", QA, LABELS)[0]
    assert m.engine(key)._prod is not None
    m.close()
    return key


def test_a_student_from_another_encoder_is_not_served(tmp_path, teacher, world):
    """5: nothing compared a production student's encoder with the current one. After a change to another dimension
    (small -> base, or images = "auto" on a host that lost its GPU) every request failed in the student and was
    forwarded unrecorded, so the task never learned again; with the same dimension the old student answered from
    embeddings it wasn't trained on."""
    key = _trained(tmp_path, teacher, world, HashEncoder(dim=512))
    for other in (HashEncoder(dim=256), HashEncoder(dim=512, seed=1)):        # other dimension; same, other id
        m = TaskManager(tmp_path, teacher, other, _cfg(), admission=Admission(1), target_agreement=0.9,
                        janitor_interval_s=3600)
        e = m.engine(key)
        assert e._prod is None and e.mode == "teacher_only"
        before = e.store.max_id()
        res = m.classify("acme", QA, LABELS, [t for t, _ in world.sample(50)])
        assert all(r.source == "teacher" for r in res)
        e.store.flush()
        assert e.store.max_id() - before == 50                                 # recorded: it learns again
        assert e.store.last_event(("encoder_changed",))["encoder"] == other.id
        m.close()


def test_a_task_learns_again_after_an_encoder_change(tmp_path, teacher, world):
    """5: ... and the rows it records under the new encoder train a new student."""
    key = _trained(tmp_path, teacher, world, HashEncoder(dim=512))
    m = TaskManager(tmp_path, teacher, HashEncoder(dim=256), _cfg(), admission=Admission(1), target_agreement=0.9,
                    janitor_interval_s=3600)
    for _ in range(30):
        if any(r.source.startswith("student") for r in m.classify("acme", QA, LABELS, [t for t, _ in world.sample(200)])):
            break
    prod = m.engine(key)._prod
    assert prod is not None and prod.meta["encoder"] == HashEncoder(dim=256).id
    m.close()


# ---- open items of run 5, fixed in 0.6.1 -------------------------------------------------------------------------

TOKEN = "admin-token-0123456789"


def _image_and_text_tasks(tmp_path) -> tuple[str, str]:
    """(image task key, text task key), each with a few of Jev's answers, made by a server with images on."""
    jev = ColourJev()
    with serve(jev.app()) as upstream:
        m = TaskManager(tmp_path, None, HashEncoder(dim=64), Config(training="manual"),
                        admission=Admission(min_requests=1), janitor_interval_s=3600, image_encoder=ColourEncoder())
        keys = KeyRegistry(b"salt", 3600)
        keys.accept(keys.hash(GOOD))                     # a key Jev has accepted: its image requests are read
        with serve(create_app(m, ProxySettings(upstream=upstream), keys)) as proxy:
            for i in range(5):
                ct, body = request_body(png("red", seed=i))
                r = httpx.post(f"{proxy}/v1/systemone", content=body, timeout=30,
                               headers={"authorization": f"Bearer {GOOD}", "content-type": ct, **IMAGES})
                assert r.status_code == 200, r.text
                text = {"state": f"tile {i}", "model": "jev-latest", "questions": {"label": IMAGE_Q}}
                r = httpx.post(f"{proxy}/v1/systemone", json=text, headers={"authorization": f"Bearer {GOOD}"},
                               timeout=30)
                assert r.status_code == 200, r.text
        by = {i.modality: i.key for i in m.tasks()}
        m.close()
    return by["image"], by["text"]


def test_an_image_task_is_managed_after_a_restart_without_images(tmp_path):
    """Open item: after a restart without images (or without jevstiller[images]), the admin calls that load a task
    answered 500 for an image task. Now the list says why it can't load, the calls that need it get a 409 saying
    why, and the rest (settings, delete, the status page) work; text tasks are unaffected."""
    image, text = _image_and_text_tasks(tmp_path)
    m = TaskManager(tmp_path, None, HashEncoder(dim=64), Config(training="manual"), janitor_interval_s=3600)
    with serve(create_app(m, ProxySettings(upstream="http://127.0.0.1:9"), admin_token=TOKEN)) as proxy:
        def admin(method, path, **kw):
            return httpx.request(method, f"{proxy}/jevstiller/v1{path}", timeout=60,
                                 headers={"authorization": f"Bearer {TOKEN}"}, **kw)

        listed = {t["key"]: t for t in admin("GET", "/tasks").json()}
        assert listed[image]["modality"] == "image" and "images are off" in listed[image]["unavailable"]
        assert listed[text]["modality"] == "text" and listed[text]["unavailable"] is None
        for method, path, body in [("GET", "", None), ("GET", "/versions", None), ("POST", "/train", None),
                                   ("POST", "/promote", {"version": "student:v1"}), ("POST", "/rollback", None)]:
            r = admin(method, f"/tasks/{image}{path}", json=body)
            assert r.status_code == 409 and "images are off" in r.json()["detail"], (path, r.status_code, r.text)
        assert admin("GET", f"/tasks/{text}").status_code == 200
        assert admin("GET", f"/tasks/{text}/versions").status_code == 200
        assert admin("POST", f"/tasks/{image}/mode", json={"mode": "teacher_only"}).status_code == 200
        assert admin("POST", f"/tasks/{image}/target", json={"target_agreement": 0.99}).status_code == 200
        assert next(i for i in m.tasks() if i.key == image).mode == "teacher_only"            # persisted
        page = httpx.get(f"{proxy}/jevstiller/status", headers={"authorization": f"Bearer {TOKEN}"}, timeout=30)
        assert page.status_code == 200 and "images off" in page.text
        assert admin("DELETE", f"/tasks/{image}").status_code == 200
        assert [t["key"] for t in admin("GET", "/tasks").json()] == [text]
        assert not (tmp_path / "tasks" / image).exists()
    m.close()


def test_a_manager_without_images_says_why_it_cant_load_an_image_task(tmp_path):
    image, _ = _image_and_text_tasks(tmp_path)
    m = TaskManager(tmp_path, None, HashEncoder(dim=64), Config(training="manual"), janitor_interval_s=3600)
    with pytest.raises(ValueError, match="images are off"):
        m.engine(image)
    assert m.loaded() == [] and m.delete(image)                  # the failed load left nothing held
    m.close()


@pytest.mark.parametrize("args,build_arg", [
    pytest.param(["--encoder", "small"], "--build-arg PRELOAD_ENCODER=small", id="text"),
    pytest.param(["--encoder", "hash", "--images", "siglip"], "--build-arg EXTRAS=images --build-arg PRELOAD_IMAGES=siglip",
                 id="images"),
])
def test_a_model_that_isnt_baked_in_stops_the_server_saying_which(tmp_path, args, build_arg):
    """Open item: HF_HUB_OFFLINE in the image follows PRELOAD_ENCODER only, so an image run with images on (or
    another text encoder) and that model not baked in failed at start with the hub library's "check your
    connection" traceback. An image with a model baked in stays offline (docs/deploy.md, "Models and the
    network"): the server now stops saying which model is missing and the build argument that bakes it in."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError as e:     # a platform without ONNX Runtime, or a build this glibc won't load (1.16 on 2.41+)
        pytest.skip(f"ONNX Runtime doesn't load here, so the server stops before it looks for the model: {e}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("JEVSTILLER_", "TYPESAFE_", "HF_"))}
    env.update(HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "models"), JEVSTILLER_DATA_DIR=str(tmp_path / "data"))
    r = subprocess.run([sys.executable, "-c", "from jevstiller._cli import main; main()", "serve", "--port", "0", *args],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1, r.stderr
    assert "isn't in the local model cache" in r.stderr and "HF_HUB_OFFLINE is set" in r.stderr, r.stderr
    assert build_arg in r.stderr and "Traceback" not in r.stderr, r.stderr


def test_a_model_that_cant_be_had_is_named_without_onnx_runtime(tmp_path):
    """The checks behind that message, without ONNX Runtime, so they run on every huggingface_hub this project
    allows (before 0.24, its errors are in huggingface_hub.utils). A subprocess: HF_HUB_OFFLINE is read on import."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("JEVSTILLER_", "TYPESAFE_", "HF_"))}
    env.update(HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "models"))
    code = ("from jevstiller.encoders._hub import ModelNotAvailable, hub_file, require_cached\n"
            "for check in (lambda: hub_file('Xenova/bge-small-en-v1.5', 'onnx/model.onnx'),\n"
            "              lambda: require_cached('google/siglip-so400m-patch14-384')):\n"
            "    try:\n"
            "        check()\n"
            "    except ModelNotAvailable as e:\n"
            "        print(e.repo, e.backend, e.offline, e, sep='|')\n")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    lines = [line.split("|") for line in r.stdout.splitlines()]
    assert [line[:3] for line in lines] == [["Xenova/bge-small-en-v1.5", "onnx", "True"],
                                            ["google/siglip-so400m-patch14-384", "torch", "True"]], r.stdout
    assert all("isn't in the local model cache" in line[3] and "HF_HUB_OFFLINE is set" in line[3] for line in lines)


# ---- open item of runs 4 and 5, fixed in 0.6.3: model downloads pinned to a commit ------------------------------

def test_every_shipped_model_is_pinned_to_a_commit():
    """Each model jevstiller ships, text and image, PyTorch and ONNX, has a pinned commit, and no pin is left over."""
    from jevstiller.encoders import IMAGE_MODELS, TIERS
    from jevstiller.encoders._hub import REVISIONS
    shipped = {repo for pair in TIERS.values() for repo in pair}
    shipped |= {m["torch"] for m in IMAGE_MODELS.values() if m["torch"]}
    shipped |= {m["onnx"][0] for m in IMAGE_MODELS.values() if m["onnx"]}
    assert set(REVISIONS) == shipped
    assert all(len(sha) == 40 and set(sha) <= set("0123456789abcdef") for sha in REVISIONS.values()), REVISIONS


def test_downloads_ask_for_the_pinned_commit(monkeypatch, tmp_path):
    """hub_file and require_cached ask the Hub (or the cache) for the pinned commit; a repo jevstiller doesn't ship
    (an onnx:<repo> spec) follows its main branch."""
    import huggingface_hub
    from huggingface_hub import constants

    from jevstiller.encoders._hub import REVISIONS, hub_file, require_cached
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, file, revision=None, **kw: asked.append((repo, file, revision)) or "path")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, file, revision=None, **kw: asked.append((repo, file, revision)) or "path")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    hub_file("Xenova/bge-small-en-v1.5", "onnx/model.onnx")
    hub_file("someone/their-model", "onnx/model.onnx")
    require_cached("google/siglip-so400m-patch14-384")
    assert asked == [("Xenova/bge-small-en-v1.5", "onnx/model.onnx", REVISIONS["Xenova/bge-small-en-v1.5"]),
                     ("someone/their-model", "onnx/model.onnx", None),
                     ("google/siglip-so400m-patch14-384", "config.json",
                      REVISIONS["google/siglip-so400m-patch14-384"])]


def test_the_pytorch_encoders_load_the_pinned_commit(monkeypatch, tmp_path):
    """TorchEncoder and TorchImageEncoder pass the pinned commit to transformers (stand-in torch and transformers
    modules, so this runs without them)."""
    import huggingface_hub

    from jevstiller.encoders._hub import REVISIONS
    loaded = []

    class Model:
        config = types.SimpleNamespace(hidden_size=4, to_json_string=lambda: "{}")

        @classmethod
        def from_pretrained(cls, name, revision=None, **kw):
            loaded.append((name, revision))
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

    logging = types.SimpleNamespace(get_verbosity=lambda: 0, set_verbosity_error=lambda: None,
                                    set_verbosity=lambda level: None)
    fake_transformers = types.SimpleNamespace(AutoModel=Model, AutoTokenizer=Model, SiglipVisionModel=Model,
                                              utils=types.SimpleNamespace(logging=logging))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(get_num_threads=lambda: 1))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.utils", fake_transformers.utils)
    cfg = tmp_path / "preprocessor_config.json"
    cfg.write_text(json.dumps({"size": {"height": 224, "width": 224}}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, file, revision=None, **kw: loaded.append((repo, revision)) or str(cfg))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *args, **kw: None)     # nothing is there yet
    from jevstiller.encoders._hf import TorchEncoder
    from jevstiller.encoders._image import TorchImageEncoder
    TorchEncoder("BAAI/bge-small-en-v1.5", device="cpu")
    TorchImageEncoder("google/siglip-so400m-patch14-384", device="cpu")
    small, so400m = REVISIONS["BAAI/bge-small-en-v1.5"], REVISIONS["google/siglip-so400m-patch14-384"]
    assert loaded == [("BAAI/bge-small-en-v1.5", small)] * 2 + [("google/siglip-so400m-patch14-384", so400m)] * 2


def test_an_offline_cache_must_hold_the_pinned_commit(tmp_path):
    """With the real huggingface_hub and no network: a cache holding the pinned commit serves it (without the
    `refs/main` a commit download doesn't write, which is why the image's smoke test asks for the commit too); one
    holding only another commit of the same repo is a missing model, as the startup error says; a repo that isn't
    pinned is served from its main branch. A subprocess: HF_HUB_OFFLINE is read on import."""
    from jevstiller.encoders._hub import REVISIONS
    hub = tmp_path / "models" / "hub"
    pinned, other = REVISIONS["Xenova/bge-small-en-v1.5"], "0" * 40

    def cached(repo, commit, main=False):
        d = hub / f"models--{repo.replace('/', '--')}"
        (d / "snapshots" / commit / "onnx").mkdir(parents=True)
        (d / "snapshots" / commit / "onnx" / "model.onnx").write_bytes(b"onnx")
        if main:
            (d / "refs").mkdir()
            (d / "refs" / "main").write_text(commit)

    cached("Xenova/bge-small-en-v1.5", pinned)
    cached("Xenova/bge-base-en-v1.5", other, main=True)
    cached("someone/their-model", other, main=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("JEVSTILLER_", "TYPESAFE_", "HF_"))}
    env.update(HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "models"))
    code = ("from jevstiller.encoders._hub import ModelNotAvailable, hub_file\n"
            "for repo in ('Xenova/bge-small-en-v1.5', 'Xenova/bge-base-en-v1.5', 'someone/their-model'):\n"
            "    try:\n"
            "        print(repo, hub_file(repo, 'onnx/model.onnx').split('/snapshots/')[1][:40], sep='|')\n"
            "    except ModelNotAvailable as e:\n"
            "        print(repo, 'missing', sep='|')\n")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [f"Xenova/bge-small-en-v1.5|{pinned}", "Xenova/bge-base-en-v1.5|missing",
                                     f"someone/their-model|{other}"], r.stdout
