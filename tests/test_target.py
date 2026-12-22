"""Jevstiller.set_target: a new target agreement applies without a retrain. Production's confidence threshold is picked
again on the calibration rows, and a version checked against a looser target answers nothing until it has been.

Up to 0.6.3 a raised target was stored and reported, but the version calibrated for the old one kept answering. A
retrain didn't end it either: a candidate for the stricter target covers less than production did, so it was rejected."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_loop import _cfg

from jevstiller import Admission, HashEncoder, Jevstiller, TaskManager
from jevstiller._calibrate import RoutingPolicy
from jevstiller._status_page import _state
from jevstiller._training import fit_candidate, refit_policy

LOOSE, STRICT = 0.90, 0.97


def _engine(tmp_path, task, teacher, target, **cfg):
    return Jevstiller(replace(task, target_agreement=target), teacher, tmp_path, encoder=HashEncoder(dim=256),
                      config=_cfg(min_calib_samples=400, min_new_samples=10**9, **cfg))


def _feed(js, world, n, batch=100):
    return [r for _ in range(0, n, batch) for r in js.classify_batch([t for t, _ in world.sample(batch)])]


def _local(results):
    return sum(r.source.startswith("student") for r in results) / len(results)


def _trained(tmp_path, task, teacher, world, target):
    js = _engine(tmp_path, task, teacher, target)
    for _ in range(60):
        _feed(js, world, 100)
        if js.status().production:
            return js
    raise AssertionError(js.status().report())


def _wrong(js, world, teacher, n=2000):
    """Share of all requests answered locally with another label than the teacher's."""
    tail = [t for t, _ in world.sample(n)]
    res = js.classify_batch(tail)
    return sum(r.source != "teacher" and r.label != teacher.answer(t, js.task).label
               for t, r in zip(tail, res, strict=True)) / n


def test_a_raised_target_applies_at_once(tmp_path, task, world, teacher):
    js = _trained(tmp_path, task, teacher, world, LOOSE)
    before, loose = js._prod.policy, _wrong(js, world, teacher)
    assert 1 - STRICT < loose <= 1 - LOOSE                      # fine for the old target, too much for the new one
    trained = js.registry.versions()

    js.set_target(STRICT)
    assert js.store.last_event(("target",))["previous"] == LOOSE
    assert "picked for a looser target" in js.status().report()
    first = _feed(js, world, 100)                               # not one answer under the old threshold
    assert _local(first) == 0 and {r.routing_reason for r in first} == {"bootstrap"}

    after = js._prod.policy                                     # the batch's maintenance pass picked a new one
    assert after.conf_threshold > before.conf_threshold and after.expected_coverage < before.expected_coverage
    assert after.disagreement_ub <= after.budget == pytest.approx((1 - STRICT) * (1 - js.cfg.fit_headroom))
    assert js.registry.versions() == trained                    # the same version: no retrain
    assert js.store.last_event(("recalibrated",))["version"] == js._prod.name
    assert "looser target" not in js.status().report()
    assert _local(_feed(js, world, 500)) > 0.4
    assert _wrong(js, world, teacher) <= 1 - STRICT + 0.005
    js.close()

    js = _engine(tmp_path, task, teacher, STRICT)               # and it survives a restart
    assert js._prod.policy == after and js.mode == "cascade" and _local(_feed(js, world, 100)) > 0.4
    js.close()


def test_in_the_background_it_needs_no_request(tmp_path, task, world, teacher):
    js = _trained(tmp_path, task, teacher, world, LOOSE)
    js.cfg.training = "background"                              # as in the server
    js.set_target(STRICT)
    assert js.drain(timeout=60) and js._on_target(js._prod.policy) and js.mode == "cascade"
    js.close()


@pytest.mark.parametrize("kind", ["choice", "floor", "rare", "noul"])
def test_the_threshold_is_the_one_a_fit_at_that_target_picks(kind):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 4000)
    X = np.column_stack([x, np.ones_like(x), rng.normal(0, 0.01, (len(x), 6))]).astype(np.float32)
    p = 1 / (1 + np.exp(-8 * x + rng.normal(0, 2, len(x))))     # a teacher that wavers near the boundary
    Y = np.column_stack([1 - p, p]).astype(np.float32)
    y, conf = Y.argmax(1), np.abs(2 * p - 1)
    tr, ca = slice(0, 2500), slice(2500, None)
    variant = {"choice": {}, "floor": dict(yc_conf=conf[ca], confidence_floor=0.6),
               "rare": dict(deferred_labels=["true"]), "noul": dict(cutoffs=[0.3, 0.6])}[kind]
    fits = {b: fit_candidate(X[tr], Y[tr], None, X[ca], y[ca], budget=b, delta=0.05, ood_quantile=0.99, ood_k=10,
                             epochs=2000, l2=1e-6, patience=4, seed=0, labels=["false", "true"], Yc=Y[ca], **variant)
            for b in (0.03, 0.06)}
    for old, new in ((0.03, 0.06), (0.06, 0.03)):
        c = fits[old]
        got = refit_policy(c.student, c.ood, c.policy, X[ca], y[ca], budget=new, delta=0.05, labels=["false", "true"],
                           yc_conf=conf[ca], Yc=Y[ca])
        assert got == fits[new].policy
    assert fits[0.03].policy.conf_threshold > fits[0.06].policy.conf_threshold


def test_a_lowered_target_answers_more(tmp_path, task, world, teacher):
    js = _trained(tmp_path, task, teacher, world, STRICT)
    before = js._prod.policy.expected_coverage
    js.set_target(LOOSE)
    assert _local(_feed(js, world, 300)) > 0.3                  # the stricter threshold keeps the looser promise
    assert js._prod.policy.expected_coverage > before + 0.1
    assert _wrong(js, world, teacher) <= 1 - LOOSE + 0.005
    js.close()


def test_a_lowered_target_keeps_a_threshold_the_rows_can_no_longer_test(tmp_path, task, world, teacher):
    js = _trained(tmp_path, task, teacher, world, STRICT)
    before = js._prod.policy
    js.store.db.execute("UPDATE samples SET split='train'")     # e.g. a store restored without its older rows
    js.store.db.commit()
    js.set_target(LOOSE)
    js.maintain()
    assert js._prod.policy.conf_threshold == before.conf_threshold and js.mode == "cascade"
    assert js._on_target(js._prod.policy) and js._retrain_requested
    js.close()


def test_a_target_no_threshold_meets(tmp_path, task, world, teacher):
    js = _trained(tmp_path, task, teacher, world, LOOSE)
    js.set_target(0.9999)                                       # needs ~35,000 calibration rows
    res = _feed(js, world, 400)
    assert _local(res) == 0 and js.mode == "teacher_only" and not js._prod.policy.usable
    # every one of these requests can calibrate the next student, unlike requests a student passed on ("deferred")
    assert {r.routing_reason for r in res} == {"bootstrap"}
    retrained = js.store.last_event(("rejected",))              # another student was tried, and can't meet it either
    assert retrained["reason"] == "no threshold satisfies the budget"
    st = js.status()
    assert "no confidence threshold meets the 99.99% target" in st.report()
    assert "target out of reach" in _state(SimpleNamespace(mode=None), st)
    js.set_target(LOOSE)                                        # back: the threshold is found again
    _feed(js, world, 100)
    assert js.mode == "cascade" and _local(_feed(js, world, 300)) > 0.6
    js.close()


def test_a_candidate_for_the_old_target_starts_over_and_the_new_one_passes(tmp_path, task, world, teacher):
    js = _trained(tmp_path, task, teacher, world, LOOSE)
    first = js._prod.name
    assert js.train_now().accepted
    stale = js._shadow.name
    js.set_target(STRICT)
    _feed(js, world, 100)
    [event] = [e for e in js.store.events() if e["kind"] == "rejected" and e.get("version") == stale]
    assert event["reason"] == "calibrated for another target"
    _feed(js, world, 600)
    # the comparison with production is at the same target, so a candidate for the stricter one can win
    assert js._prod.name not in (first, stale), js.status().report()
    assert js._on_target(js._prod.policy)
    js.close()


def test_a_job_that_trained_for_the_old_target_is_dropped(tmp_path, task, world, teacher, monkeypatch):
    import jevstiller._core as core
    js = _trained(tmp_path, task, teacher, world, LOOSE)
    real = core.run_fit_job

    def slow(job):                                              # the target changes while the job runs
        res = real(job)
        js.set_target(STRICT)
        return res
    monkeypatch.setattr(core, "run_fit_job", slow)
    report = js.train_now()
    assert not report.accepted and "changed during training" in report.reason
    assert js._shadow is None and js._retrain_requested
    js.close()


def test_changed_while_the_task_was_not_loaded(tmp_path, world, teacher):
    q, labels = "Which team handles this?", world.labels
    kw = dict(admission=Admission(min_requests=1), target_agreement=LOOSE, janitor_interval_s=3600)
    m = TaskManager(tmp_path, teacher, HashEncoder(dim=256), _cfg(min_new_samples=10**9), **kw)

    def feed(n):
        return [r for _ in range(0, n, 100) for r in m.classify("acme", q, labels, [t for t, _ in world.sample(100)])]
    for _ in range(60):
        feed(100)
        if m.engine(m.tasks()[0].key).status().production:
            break
    [info] = m.tasks()
    assert _local(feed(200)) > 0.5
    m.close()

    m = TaskManager(tmp_path, teacher, HashEncoder(dim=256), _cfg(min_new_samples=10**9),
                    task_overrides={info.key: {"target_agreement": STRICT}}, **kw)      # [tasks."<key>"] in the config
    assert m.loaded() == []
    assert _local(feed(100)) == 0                               # loaded with the new target: the old threshold is out
    policy = m.engine(info.key)._prod.policy
    assert policy.budget == pytest.approx((1 - STRICT) * 0.85) and _local(feed(300)) > 0.3
    m.close()


def test_a_full_disk_keeps_the_new_threshold_in_memory(tmp_path, task, world, teacher, monkeypatch):
    js = _trained(tmp_path, task, teacher, world, LOOSE)
    on_disk = tmp_path / task.name / "versions" / js._prod.name.replace(":", "-") / "policy.json"
    old = on_disk.read_text()

    def full(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(js.registry, "set_policy", full)
    js.set_target(STRICT)
    _feed(js, world, 100)
    assert js._on_target(js._prod.policy) and _local(_feed(js, world, 200)) > 0.3
    assert on_disk.read_text() == old
    js.close()
    js = _engine(tmp_path, task, teacher, STRICT)               # a restart finds the old one, and doesn't use it
    assert js._prod.policy == RoutingPolicy(**json.loads(old)) and _local(_feed(js, world, 100)) == 0
    assert js._on_target(js._prod.policy)
    js.close()
