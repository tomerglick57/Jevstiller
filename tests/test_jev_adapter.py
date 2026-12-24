"""JevTeacher against a fake typesafe_sdk, so the adapter is tested without a key or network."""
import shutil
import sys
import types

import pytest

from jevstiller import Config, Jevstiller, SyntheticTeacher, Task

ALIASES = {"jev-latest": "jev-1.14.0"}                # what it resolved to on 2026-12-24


class _Answer:
    def __init__(self, choice, probs, conf):
        self.choice, self.probabilities, self.confidence = choice, probs, conf


class _Result:
    def __init__(self, ans, tokens, model):
        self.choices = {"label": ans}
        self.request_id = "req_test"
        self.model = ALIASES.get(model, model)

        class _Raw:
            def json(_self):
                return {"usage": {"input_tokens": tokens}}
        self.raw_http_response = _Raw()


class _Client:
    calls = []

    def __init__(self, api_key=None, model=None, retry=None, timeout=None):
        self.model, self.timeout = model, timeout

    def system_one(self, state, questions):
        _Client.calls.append((state, questions))
        if isinstance(state, dict):
            state = " ".join(f"{k} {v}" for k, v in state.items())
        if state == "boom":
            raise RuntimeError("529 overloaded")
        q = questions["label"]
        first = next(iter(q.criteria))
        probs = {c: (0.7 if c == first else 0.3 / (len(q.criteria) - 1)) for c in q.criteria}
        return _Result(_Answer(first, probs, 0.55), tokens=len(state.split()) + 30, model=self.model)


class _Choice:
    def __init__(self, instructions, criteria):
        self.instructions, self.criteria = instructions, criteria


@pytest.fixture
def fake_sdk(monkeypatch):
    mod = types.ModuleType("typesafe_sdk")
    mod.TypeSafeClient, mod.Choice, mod.RetryPolicy = _Client, _Choice, lambda **kw: kw
    monkeypatch.setitem(sys.modules, "typesafe_sdk", mod)
    _Client.calls.clear()
    return mod


def test_jev_adapter_maps_answers(fake_sdk):
    from jevstiller.teachers.jev import JevTeacher
    task = Task(name="t", instructions="Which team?", classes={"billing": "money", "tech": "bugs"})
    t = JevTeacher(rpm=100000, concurrency=2)
    outs = t.classify(["charged twice", "app crashes", "x"], task)
    assert [o.label for o in outs] == ["billing"] * 3
    assert all(abs(sum(o.probs.values()) - 1) < 1e-9 and set(o.probs) == {"billing", "tech"} for o in outs)
    assert outs[0].input_tokens == 32 and abs(outs[0].cost_usd - 32 * 0.042 / 1e6) < 1e-12
    assert outs[0].confidence == 0.55 and outs[0].request_id == "req_test"
    state, q = _Client.calls[0]
    assert q["label"].instructions == "Which team?" and q["label"].criteria == task.classes
    assert t.name == "jev:jev-1.16.0" and {o.model for o in outs} == {"jev:jev-1.16.0"}


def test_jev_adapter_isolates_failed_items(fake_sdk):
    from jevstiller.teachers.jev import JevTeacher
    task = Task(name="t", instructions="Which team?", classes={"billing": "money", "tech": "bugs"})
    t = JevTeacher(rpm=100000, concurrency=2, timeout=3.0)
    assert t.client.timeout == 3.0
    outs = t.classify(["charged twice", "boom", "app crashes"], task)
    assert outs[0].label == "billing" and outs[2].label == "billing"
    assert isinstance(outs[1], RuntimeError)
    assert isinstance(t.classify(["boom"], task)[0], RuntimeError)


def test_jev_adapter_reports_resolved_model_and_passes_objects(fake_sdk):
    from jevstiller.teachers.jev import JevTeacher
    task = Task(name="t", instructions={"q": "Which team?"}, classes={"billing": {"covers": "money"}, "tech": None})
    t = JevTeacher(model="jev-latest", rpm=100000)
    state = {"subject": "charged twice", "body": "please refund"}
    out = t.classify([state], task)[0]
    assert out.model == "jev:jev-1.14.0" and t.name == "jev:jev-latest"
    sent_state, q = _Client.calls[-1]
    assert sent_state is state and q["label"].criteria == {"billing": {"covers": "money"}, "tech": None}


def test_a_data_directory_of_jev_1_13_under_the_new_default(fake_sdk, monkeypatch, tmp_path, task, world, teacher):
    """What the default's move from jev-1.13.0 to jev-1.16.0 does to a data directory with a student of 1.13. Asked for
    by name, 1.13 keeps that student answering. With the default, everything goes to Jev from the 20th answer of 1.16
    until a student of 1.16 has passed shadow: at least about 3,500 requests with the default settings, as the
    changelog says."""
    from jevstiller.teachers.jev import JevTeacher
    newer = SyntheticTeacher(world, temperature=0.7, noise=1.5)          # 1.16 answers some texts differently

    def system_one(client, state, questions):
        o = (newer if client.model == "jev-1.16.0" else teacher).answer(state, task)
        return _Result(_Answer(o.label, o.probs, o.confidence), o.input_tokens, client.model)

    def texts(n):
        return [t for t, _ in world.sample(n)]

    def opened(name, jev, **kw):
        return Jevstiller(task, jev, tmp_path / name, config=Config(training="inline", **kw))

    monkeypatch.setattr(_Client, "system_one", system_one)
    js = opened("data", JevTeacher(model="jev-1.13.0", rpm=10**6),       # what JevTeacher() was until 0.8
                min_train_samples=400, min_calib_samples=150, shadow_min_samples=150)
    while js.mode == "teacher_only":
        js.classify_batch(texts(100))
    old = js.status().production
    js.close()
    shutil.copytree(tmp_path / "data", tmp_path / "by-name")

    js = opened("by-name", JevTeacher(model="jev-1.13.0", rpm=10**6))
    assert {r.source for r in js.classify_batch(texts(500))} == {"teacher", old}
    st = js.status()
    assert (st.mode, st.production, st.teacher_model) == ("cascade", old, "jev:jev-1.13.0")
    assert not any(e["kind"] == "teacher_changed" for e in st.events)
    js.close()

    js = opened("data", JevTeacher(rpm=10**6))
    sources = []
    while js.mode == "cascade":                                          # the student of 1.13 still answers
        sources += [r.source for r in js.classify_batch(texts(1))]
    assert set(sources) == {"teacher", old} and sources.count("teacher") == 20
    changed = js.status().events[-1]
    assert (changed["kind"], changed["previous"], changed["current"], changed["action"]) == (
        "teacher_changed", "jev:jev-1.13.0", "jev:jev-1.16.0", "fallback")
    warmup = 0
    while js.mode == "teacher_only":
        assert {r.source for r in js.classify_batch(texts(100))} == {"teacher"}
        warmup += 100
    assert 3300 <= warmup <= 4000
    st = js.status()
    meta = js.registry.load(st.production).meta
    assert st.production != old and meta["teacher_model"] == st.teacher_model == "jev:jev-1.16.0"
    assert meta["n_train"] + meta["n_calib"] <= 20 + warmup - 1000        # none of 1.13's answers
    assert st.production in {r.source for r in js.classify_batch(texts(100))}
    js.close()
