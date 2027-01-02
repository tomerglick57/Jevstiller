"""P1: teacher calls overlap, training stays off the request path, audit rate holds, failures stay local."""
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import pytest
from threadpoolctl import threadpool_info

import jevstiller._core as core
import jevstiller._training as training
from jevstiller import Config, Jevstiller, TeacherError, TrainScheduler, _cpus


def _cfg(**kw):
    base = dict(audit_rate=0.05, min_train_samples=400, min_samples_per_class=20, min_calib_samples=150,
                min_new_samples=1500, shadow_min_samples=150, drift_min_samples=100, seed=0)
    base.update(kw)
    return Config(**base)


class SlowTeacher:
    def __init__(self, inner, delay_s):
        self.inner, self.delay_s, self.name = inner, delay_s, "slow"

    def classify(self, texts, task):
        time.sleep(self.delay_s)
        return self.inner.classify(texts, task)


class FlakyTeacher:
    """Fails the items containing `bad`; raises for the whole call if any text contains `down`."""

    name = "flaky"

    def __init__(self, inner):
        self.inner = inner

    def classify(self, texts, task):
        if any("down" in t for t in texts):
            raise ConnectionError("teacher unreachable")
        outs = self.inner.classify(texts, task)
        return [TimeoutError(t) if "bad" in t else o for t, o in zip(texts, outs, strict=True)]


def _threads(n, fn):
    ts = [threading.Thread(target=fn) for _ in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]


def test_teacher_calls_overlap(tmp_path, task, world, teacher):
    js = Jevstiller(task, SlowTeacher(teacher, 0.1), tmp_path, config=_cfg(training="manual"))
    t0 = time.perf_counter()
    _threads(16, lambda: [js.classify(t) for t, _ in world.sample(4)])
    wall = time.perf_counter() - t0
    js.close()
    assert wall < 6.4 / 4, f"64 calls x 100 ms took {wall:.2f}s; serial would be 6.4s"


def test_training_runs_off_the_request_path(tmp_path, task, world, teacher, monkeypatch):
    fit_threads = []
    real = core.run_fit_job

    def spy(*a, **kw):
        fit_threads.append(threading.get_ident())
        return real(*a, **kw)
    monkeypatch.setattr(core, "run_fit_job", spy)
    js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="background", maintenance_interval_s=0.0))
    for _ in range(40):
        js.classify_batch([t for t, _ in world.sample(200)])
        assert js.drain(timeout=60)
        if js.status().production:
            break
    assert js.status().production, js.status().report()
    assert fit_threads and threading.get_ident() not in fit_threads
    js.close()


def test_close_commits_queued_records(tmp_path, task, world, teacher):
    js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="background"))
    _threads(8, lambda: [js.classify_batch([t for t, _ in world.sample(25)]) for _ in range(4)])
    js.close()
    js2 = Jevstiller(task, teacher, tmp_path, config=_cfg(training="manual"))
    assert js2.store.counts(task.version)["total"] == 8 * 4 * 25
    js2.close()


def test_audit_rate_holds_under_concurrency(tmp_path, task, world, teacher):
    js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="inline"))
    for _ in range(40):
        js.classify_batch([t for t, _ in world.sample(200)])
        if js.status().production and js.status().shadow is None:
            break
    assert js.mode == "cascade", js.status().report()
    js.cfg.training = "manual"                           # freeze the routing state while we measure
    rate = js.audit_rate
    start = js.store.max_id()
    _threads(8, lambda: [js.classify_batch([t for t, _ in world.sample(50)]) for _ in range(20)])
    n, audits = js.store.db.execute(
        "SELECT COUNT(*), SUM(channel='audit') FROM samples WHERE id > ?", (start,)).fetchone()
    assert n == 8 * 20 * 50
    sd = (n * rate * (1 - rate)) ** 0.5
    assert abs(audits - n * rate) < 5 * sd, (audits, n * rate)
    js.close()


def test_one_failed_teacher_item_does_not_fail_the_batch(tmp_path, task, world, teacher):
    js = Jevstiller(task, FlakyTeacher(teacher), tmp_path, config=_cfg(training="manual"))
    texts = ["w1 w2 good", "w3 bad", "w4 w5 good"]
    with pytest.raises(TeacherError) as ei:
        js.classify_batch(texts)
    err = ei.value
    assert set(err.errors) == {1} and isinstance(err.errors[1], TimeoutError)
    assert err.results[0].label and err.results[1] is None and err.results[2].label
    assert js.store.counts(task.version)["total"] == 2          # the failed item is not recorded

    res = js.classify_batch(texts, errors="return")
    assert res[1].label is None and res[1].source == "error" and isinstance(res[1].error, TimeoutError)
    assert res[0].source == "teacher" and res[2].source == "teacher"
    assert js.status().teacher_errors == 2
    js.close()


def test_teacher_outage_fails_only_teacher_items(tmp_path, task, world, teacher):
    js = Jevstiller(task, FlakyTeacher(teacher), tmp_path, config=_cfg(training="manual"))
    with pytest.raises(TeacherError) as ei:
        js.classify("down")
    assert isinstance(ei.value.__cause__, ConnectionError)
    assert js.store.counts(task.version)["total"] == 0
    js.close()


def test_train_in_a_worker_process(tmp_path, task, world, teacher):
    with ProcessPoolExecutor(1) as pool:
        js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="manual"), train_executor=pool)
        for _ in range(10):
            js.classify_batch([t for t, _ in world.sample(200)])
        rep = js.train_now()
        js.close()
    assert rep.accepted and rep.version == "student:v1"


def test_config_and_mode_validation(tmp_path, task, teacher):
    with pytest.raises(ValueError):
        Config(training="sometimes")
    with pytest.raises(ValueError):
        Config(mode="shadow")
    js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="manual"))
    with pytest.raises(ValueError):
        js.set_mode("hedge")
    with pytest.raises(ValueError):
        js.promote("student:v9")
    js.close()


def _blas_threads():                                     # empty when threadpoolctl sees no BLAS library
    return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}


def test_fit_caps_blas_threads(monkeypatch):
    import numpy as np
    seen = []
    real = training._fit

    def spy(*a, **kw):
        seen.append(_blas_threads())
        return real(*a, **kw)
    monkeypatch.setattr(training, "_fit", spy)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    Y = np.eye(2, dtype=np.float32)[rng.integers(0, 2, 200)]
    kw = dict(budget=0.05, delta=0.05, ood_quantile=0.99, ood_k=5, epochs=50, l2=1e-6, patience=2, seed=0)
    training.fit_candidate(X, Y, None, X, Y.argmax(1), threads=1, **kw)
    assert seen[-1] in ({1}, set())


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="limits the CPUs the test may use")
def test_training_on_one_cpu_uses_one_blas_thread(tmp_path, task, world, teacher, monkeypatch):
    """By default a training asks for two. On one CPU those waited for each other in busy loops, and a small training
    took 20 times as long."""
    seen = []
    real = training.LinearStudent.predict_proba

    def spy(self, X):
        seen.append(_blas_threads())
        return real(self, X)
    js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="manual", student_epochs=100))
    js.classify_batch([t for t, _ in world.sample(1500)])
    monkeypatch.setattr(training.LinearStudent, "predict_proba", spy)
    cpus = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(cpus)})                 # as `taskset -c 0` does, for this thread
    try:
        js.promote(js.train_now().version)
        js.train_now()                                   # also scores the version in production
        fits = len(seen)
        js.set_target(0.96)
        js.maintain()                                    # picks that version's threshold again
    finally:
        os.sched_setaffinity(0, cpus)
    js.close()
    assert js.cfg.train_threads == 2 and len(seen) > fits >= 3
    assert all(s in ({1}, set()) for s in seen), seen


@pytest.mark.parametrize("limit, cpus", [("100000 100000", 1), ("50000 100000", 1), ("190000 100000", 1),
                                         ("200000 100000", 2), ("800000 100000", 4), ("max 100000", 4), (None, 4)])
def test_a_containers_cpu_limit_counts(tmp_path, monkeypatch, limit, cpus):
    """`docker run --cpus 1` on a machine with four CPUs: the process sees all four, and the limit only in its cgroup."""
    monkeypatch.setattr(os, "process_cpu_count", lambda: 4, raising=False)      # Python 3.13; used if it exists
    monkeypatch.setattr(_cpus, "_LIMIT_FILE", tmp_path / "cpu.max")
    if limit:
        (tmp_path / "cpu.max").write_text(limit + "\n")
    assert _cpus.usable_cpus() == cpus
    before = _blas_threads()
    with training._cap_blas(2):
        assert _blas_threads() in ({min(cpus, 2)}, set())
    with training._cap_blas(0):                          # train_threads = 0: no cap
        assert _blas_threads() == before


@pytest.mark.parametrize("found, cpus", [(8, 8), (None, 1)])
def test_without_an_affinity_every_cpu_counts(tmp_path, monkeypatch, found, cpus):       # macOS and Windows
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: found)
    monkeypatch.setattr(_cpus, "_LIMIT_FILE", tmp_path / "cpu.max")
    assert _cpus.usable_cpus() == cpus


def _threads_per_training(cpus):                         # runs in a training worker, and changes only that process
    training.usable_cpus = lambda: cpus
    with training._cap_blas(2):
        return _blas_threads()


@pytest.mark.parametrize("workers, threads", [(1, [1, 2, 2, 2]), (2, [1, 1, 1, 2]), (3, [1, 1, 1, 1])])
def test_trainings_at_once_share_the_cpus(workers, threads):
    """The server trains two questions at once by default. Each took two threads, even on two CPUs. Those four waited
    for each other in busy loops, and two small trainings took up to two minutes each instead of 2.5 s or less."""
    with training.train_pool(workers) as pool:
        seen = [pool.submit(_threads_per_training, cpus).result(60) for cpus in (1, 2, 3, 4)]
    assert all(s in ({t}, set()) for s, t in zip(seen, threads, strict=True)), seen


def test_the_servers_trainings_share_the_cpus():
    sched = TrainScheduler(workers=2)                    # as `jevstiller serve` makes it
    try:
        assert sched.submit(_threads_per_training, 2).result(60) in ({1}, set())
    finally:
        sched.shutdown()
    assert training._at_once == 1                        # this process is no worker: a fit here may use every CPU


def test_failed_fit_leaves_no_staging_dir(tmp_path, task, world, teacher, monkeypatch):
    def boom(job):
        raise MemoryError("fit blew up")
    monkeypatch.setattr(core, "run_fit_job", boom)
    js = Jevstiller(task, teacher, tmp_path, config=_cfg(training="manual"))
    js.classify_batch([t for t, _ in world.sample(100)])
    with pytest.raises(MemoryError):
        js.train_now()
    assert not [p for p in js.registry.root.iterdir() if p.name.startswith(".staging")]
    js.close()


def test_train_pool_runs_at_lower_priority():
    import os

    from jevstiller._training import train_pool
    with train_pool(workers=1, niceness=5) as pool:
        child = pool.submit(os.nice, 0).result()
    assert child >= min(os.nice(0) + 5, 19)
