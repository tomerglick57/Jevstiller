"""How often the student's own answers differ from the teacher's (Status.local_disagreement).

The target counts differing answers per request, forwarded ones included, so a student that answers little can be wrong
often and still be well inside it: with 77 to 150 classes and the old per-class minimum of 50, about a quarter of the
few local answers differed while the reported agreement was 98.6%. The status says both."""
import numpy as np
import pytest
from test_loop import _cfg

from jevstiller import HashEncoder, Jevstiller
from jevstiller._status_page import _agreement


@pytest.fixture
def js(tmp_path, task, world, teacher):
    js = Jevstiller(task, teacher, tmp_path, encoder=HashEncoder(dim=256), config=_cfg(min_new_samples=10**9))
    for _ in range(40):
        js.classify_batch([t for t, _ in world.sample(100)])
        if js.status().production:
            yield js
            js.close()
            return
    raise AssertionError(js.status().report())


def _audited(js, monkeypatch, answered, differing, forwarded, forwarded_differing=0):
    """Make the audit window: rows the student would have answered, and rows it would have forwarded."""
    n, conf = answered + forwarded, js._prod.policy.conf_threshold
    student = np.array(["billing"] * n, dtype=object)
    jev = np.array(["sales"] * differing + ["billing"] * (answered - differing)
                   + ["sales"] * forwarded_differing + ["billing"] * (forwarded - forwarded_differing), dtype=object)
    served = (student, np.array([min(1.0, conf + 1e-3)] * answered + [conf - 1e-3] * forwarded), np.zeros(n), jev,
              np.ones(n))
    monkeypatch.setattr(js.store, "audit_served", lambda *a, **k: served)


def test_a_student_that_answers_little_and_badly_shows(js, monkeypatch):
    # what the teacher says about a request the student forwards is served as it is, so it never counts
    _audited(js, monkeypatch, answered=20, differing=5, forwarded=480, forwarded_differing=200)
    st = js.status()
    assert st.audit_n == 500 and st.audit_agreement == pytest.approx(0.99)                 # 5 of 500 requests
    assert st.audit_local_n == 20 and st.local_disagreement == pytest.approx(0.25)         # 5 of 20 local answers
    # one-sided 95% Clopper-Pearson bounds, from scipy: beta.ppf(.05, 5, 16) and beta.ppf(.95, 6, 15)
    assert st.local_disagreement_lb == pytest.approx(0.10408083591, abs=1e-6)
    assert st.local_disagreement_ub == pytest.approx(0.45558240400, abs=1e-6)
    assert "of the student's own answers (n=20), 25.0% differ from the teacher's [10.4%, 45.6%]" in st.report()
    assert "local answers: 25.0% differ [10.4%, 45.6%] n=20" in _agreement(st)


def test_nothing_is_said_about_no_local_answers(js, monkeypatch):
    _audited(js, monkeypatch, answered=0, differing=0, forwarded=300)
    st = js.status()
    assert st.audit_n == 300 and st.audit_agreement == 1.0
    assert st.audit_local_n == 0 and st.local_disagreement is st.local_disagreement_lb is st.local_disagreement_ub is None
    assert "own answers" not in st.report() and "local answers" not in _agreement(st)


def test_both_rates_count_the_same_answers(js, world):
    for _ in range(20):
        js.classify_batch([t for t, _ in world.sample(100)])
    st = js.status()
    assert 0 < st.audit_local_n < st.audit_n
    assert st.local_disagreement * st.audit_local_n == pytest.approx((1 - st.audit_agreement) * st.audit_n)
