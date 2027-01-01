"""The unmodified TypeSafe JavaScript SDK (`@typesafe-ai/sdk`), pointed at the proxy over real HTTP, against a fake Jev.

The Python SDK's tests are in test_proxy.py; these send the same requests from Node. They need Node.js 22.15 or later
and the SDK installed with `npm ci` in tests/js_sdk/ (CI's js-sdk job); without them they are skipped.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_proxy import GOOD, LABELS, OTHER, FakeJev, serve

from jevstiller import Admission, Config, HashEncoder, TaskManager
from jevstiller.server import KeyRegistry, ProxySettings, create_app

HERE = Path(__file__).parent / "js_sdk"
NODE = shutil.which("node")
if not NODE or not (HERE / "node_modules" / "@typesafe-ai" / "sdk").is_dir():
    pytest.skip("the JavaScript SDK isn't installed: npm ci in tests/js_sdk", allow_module_level=True)

CHOICE = {"type": "choice", "instructions": "Which team handles this?", "labels": LABELS}
SPAM = {"type": "noul", "instructions": "Is this spam?"}


def ask(proxy: str, calls: list[dict], **plan) -> dict:
    """What the JavaScript SDK returned for each of `calls`, sent in order with TYPESAFE_BASE_URL set to `proxy`."""
    env = {**os.environ, "TYPESAFE_BASE_URL": proxy, "TYPESAFE_API_KEY": GOOD, "TYPESAFE_LOG_LEVEL": "off"}
    r = subprocess.run([NODE, "ask.mjs"], cwd=HERE, env=env, input=json.dumps({"calls": calls, **plan}),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def label(state, **extra) -> dict:
    return {"state": state, "questions": {"label": CHOICE}, **extra}


@pytest.fixture
def stack(tmp_path, world):
    """(proxy url, fake jev, manager, app), as in test_proxy.py: a task trains within a test."""
    jev = FakeJev(world)
    cfg = Config(audit_rate=0.05, min_train_samples=400, min_samples_per_class=20, min_calib_samples=150,
                 min_new_samples=10**9, shadow_min_samples=150, seed=0, training="inline")
    with serve(jev.app()) as upstream:
        m = TaskManager(tmp_path, None, HashEncoder(dim=512), cfg, target_agreement=0.95,
                        admission=Admission(min_requests=1), janitor_interval_s=3600)
        settings = ProxySettings(upstream=upstream, tenancy="shared")
        app = create_app(m, settings, KeyRegistry(b"salt", settings.key_ttl_s))
        with serve(app) as proxy:
            yield proxy, jev, m, app
        m.close()


def test_choice_and_noul_are_forwarded_and_parsed(stack):
    proxy, jev, m, _ = stack
    out = ask(proxy, [label("w1 w2 w3"), {"state": "w4 w5", "questions": {"spam": SPAM}},
                      label({"subject": "w1", "body": "w2 w3"}, questions={"label": CHOICE, "spam": SPAM})],
              models=True)
    first, yes_no, mixed = out["results"]
    assert first["ok"] and first["source"] == "upstream" and first["requestId"] == "req_1"
    data = first["data"]
    assert data["model"] == "jev-1.13.0" and data["usage"] == {"input_tokens": 50, "output_tokens": 1}
    assert data["answers"]["label"]["choice"] in LABELS and set(data["answers"]["label"]["probabilities"]) == set(LABELS)
    assert yes_no["ok"] and yes_no["data"]["answers"]["spam"] == {"type": "noul", "noul": 0.9}
    assert mixed["ok"] and mixed["data"]["answers"]["spam"]["noul"] == 0.9
    assert mixed["data"]["answers"]["label"]["choice"] in LABELS
    assert jev.calls == 3 and out["models"][0]["name"] == "jev-latest"
    assert {i.model for i in m.tasks()} == {"jev-latest"}


def test_a_local_answer_is_accepted(stack, world):
    proxy, jev, m, app = stack
    out = ask(proxy, [label(t) for t, _ in world.sample(3000)], untilLocal=20)
    local = [r for r in out["results"] if r["source"] == "local"]
    assert len(local) == 20, m.engine(m.tasks()[0].key).status().report()
    assert all(r["ok"] for r in out["results"])
    r = local[-1]
    assert r["requestId"].startswith("jvs_") and r["data"]["model"] == "jev-1.13.0"
    assert r["data"]["usage"] == {"input_tokens": 0, "output_tokens": 0}
    ans = r["data"]["answers"]["label"]
    assert set(ans["probabilities"]) == set(LABELS) and ans["choice"] == max(ans["probabilities"], key=ans["probabilities"].get)
    assert 0 <= ans["confidence"] <= 1
    assert json.loads(r["detail"])["label"].startswith("student:")
    assert app.state.proxy.stats["local"] == 20


def test_a_compressed_body_is_read_and_recorded(stack):
    """The SDK sends bodies of 1 KiB or more zstd-compressed (Node.js 22.15 and later)."""
    proxy, jev, m, _ = stack
    [r] = ask(proxy, [label("w1 " * 600)])["results"]
    assert r["ok"] and r["source"] == "upstream"
    assert jev.last_headers.get("content-encoding") == "zstd"
    engine = m.engine(m.tasks()[0].key)
    assert engine.store.counts(engine.task.version)["total"] == 1


def test_a_bad_key_raises_as_from_jev(stack):
    proxy, jev, *_ = stack
    [r] = ask(proxy, [label("w1 w2", apiKey="tsk_revoked")])["results"]
    assert not r["ok"] and r["error"] == "AuthenticationError" and r["status"] == 401
    assert r["requestId"] == "req_401"


def test_rate_limit_raises_with_retry_after(stack):
    proxy, jev, *_ = stack
    jev.rate_limit_next = 1
    jev_429, proxy_429, other_key = ask(proxy, [label("w1"), label("w2"), label("w3", apiKey=OTHER)])["results"]
    assert jev_429["error"] == "RateLimitError" and jev_429["status"] == 429 and jev_429["retryAfterMs"] == 30_000
    # the proxy backs off without calling Jev, and says for how long, as Jev does
    assert proxy_429["error"] == "RateLimitError" and 0 < proxy_429["retryAfterMs"] <= 30_000
    assert other_key["ok"] and jev.calls == 2


def test_upstream_down(tmp_path):
    m = TaskManager(tmp_path, None, HashEncoder(dim=64), Config(training="manual"),
                    admission=Admission(min_requests=1), janitor_interval_s=3600)
    app = create_app(m, ProxySettings(upstream="http://127.0.0.1:9", upstream_timeout_s=2))
    with serve(app) as proxy:
        [r] = ask(proxy, [label("w1")])["results"]
    assert not r["ok"] and r["error"] == "InternalServerError" and r["status"] == 502
    m.close()
