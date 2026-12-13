"""Calibration only: today's calibration set against stratified inverse-probability weighting (issue 61).

After a task's first student is promoted, today's calibration set grows only from audit rows. Every other row
Jev labels after that is a deferred row, which never enters calibration (CONTRIBUTING.md, rule 1). But each
Jev-labelled row has a known labelling probability, so deferred rows can count if they are weighed by it.

Stratified by the production student P's routing decision:

- U, rows P sends to Jev. Every such row is labelled: before promotion everything goes to Jev, after it P
  defers them. Its errors are counted on every calibration row: an exact binomial over all of them.
- V, rows P answers locally. Labelled before promotion, and after it only when audited (probability a). Its
  errors: Bin(m_boot, R_V) + Bin(m_post, a * R_V), one parameter, an exact bound.

R(t) <= UB_U(t) + UB_V(t) with probability at least 1 - delta_U - delta_V, tested strictest threshold first
(fixed-sequence testing, as `fit_policy` does).

The models are fixed: P trained on the bootstrap's training rows, the candidate f on more rows. What varies
between repetitions is the calibration data: which requests arrived, which were drawn into the calibration
split, which were audited. Requests are drawn with replacement from the rows neither model trained on, so the
candidate's true disagreement rate at any threshold is known: its mean over those rows.

    python experiments/embed_cache.py --out DIR banking77 clinc150
    python experiments/ipw_calibration.py --emb DIR --tasks banking77 clinc150 --out sim.json

Results, and the outcome (not adopted): docs/benchmarks.md, "Audited rows in calibration".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jevstiller import Config  # noqa: E402
from jevstiller._calibrate import threshold_grid  # noqa: E402
from jevstiller._ood import KnnOOD  # noqa: E402
from jevstiller._student import LinearStudent  # noqa: E402

METHODS = ("today", "today_ac", "ipw", "ipw_indep", "ipw_ac", "oracleU", "oracleU_ac", "all_labelled")
LOGF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 400_001)))])


def _binom_logpmf(i: np.ndarray, n: int, p: np.ndarray) -> np.ndarray:
    i = np.minimum(i, n)
    with np.errstate(divide="ignore", invalid="ignore"):         # p = 1 only where k >= n, set to 1 after
        return LOGF[n] - LOGF[i] - LOGF[n - i] + i * np.log(p) + (n - i) * np.log1p(-p)


def _bisect(cdf_at, kmax: int, start: np.ndarray, delta: float) -> np.ndarray:
    """Per k: the largest p with cdf_at(k, p) > delta (cdf decreasing in p)."""
    lo, hi = start.astype(float), np.ones(kmax + 1)
    for _ in range(60):
        mid = (lo + hi) / 2
        above = cdf_at(mid) > delta
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return hi


def cp_table(n: int, kmax: int, delta: float) -> np.ndarray:
    """Clopper-Pearson upper bounds for k = 0..kmax successes in n trials (as clopper_pearson_upper)."""
    if n <= 0:
        return np.ones(kmax + 1)
    k = np.arange(kmax + 1)
    i = np.arange(kmax + 1)
    mask = i[None, :] <= k[:, None]

    def cdf(p):
        return (np.exp(_binom_logpmf(i[None, :], n, p[:, None])) * mask).sum(1)

    ub = _bisect(cdf, kmax, k / n, delta)
    ub[k >= n] = 1.0
    return ub


def pooled_table(m_boot: int, m_post: int, a: float, kmax: int, delta: float) -> np.ndarray:
    """Upper bounds on R for k = 0..kmax, where k ~ Bin(m_boot, R) + Bin(m_post, a * R)."""
    k = np.arange(kmax + 1)
    i = np.arange(kmax + 1)
    J = np.clip(k[:, None] - i[None, :], 0, kmax)
    mask = i[None, :] <= k[:, None]

    def cdf(p):
        px = np.exp(_binom_logpmf(i[None, :], m_boot, p[:, None])) if m_boot else (i[None, :] == 0) * np.ones((len(p), 1))
        py = np.exp(_binom_logpmf(i[None, :], m_post, a * p[:, None])) if m_post else (i[None, :] == 0) * np.ones((len(p), 1))
        cy = np.cumsum(py, axis=1)
        return (px * np.take_along_axis(cy, J, axis=1) * mask).sum(1)

    n_eff = m_boot + a * m_post
    return np.minimum(_bisect(cdf, kmax, np.minimum(k / max(n_eff, 1), 1 - 1e-12), delta), 1.0)


def counts_on_grid(conf: np.ndarray, grid_desc: np.ndarray) -> np.ndarray:
    """For each threshold (strictest first): how many of `conf` are at or above it."""
    s = np.sort(conf)
    return len(s) - np.searchsorted(s, grid_desc, side="left")


def fst(ub: np.ndarray, n_sel: np.ndarray, budget: float) -> int | None:
    """Fixed-sequence testing as in fit_policy: the loosest threshold before the first failure (index into the
    strictest-first grid), if it answers anything."""
    fail = np.nonzero(ub > budget)[0]
    last = (fail[0] if len(fail) else len(ub)) - 1
    if last < 0 or n_sel[last] == 0:
        return None
    return int(last)


class Tables:
    def __init__(self):
        self.cache = {}

    def cp(self, n, delta, kmax):
        key = ("cp", n, delta, kmax)
        if key not in self.cache:
            self.cache[key] = cp_table(n, kmax, delta)
        return self.cache[key]

    def pooled(self, m_boot, m_post, a, delta, kmax):
        key = ("pool", m_boot, m_post, a, delta, kmax)
        if key not in self.cache:
            self.cache[key] = pooled_table(m_boot, m_post, a, kmax, delta)
        return self.cache[key]


def lookup(table: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.where(k < len(table), table[np.minimum(k, len(table) - 1)], 1.0)


def load(task: str, emb: Path, cache: Path):
    X = np.load(emb / f"{task}.X.npy")
    labels, Y, y = None, [], []
    for line in open(cache / f"{task}.jsonl"):
        d = json.loads(line)
        if labels is None:
            labels = sorted(d["probs"])
        Y.append([float(d["probs"].get(c, 0.0)) for c in labels])
        y.append(labels.index(d["label"]))
    Y = np.asarray(Y)
    Y = Y / np.maximum(Y.sum(1, keepdims=True), 1e-12)
    assert len(Y) == len(X)
    return X, Y, np.asarray(y), labels


def train(X, Y, idx, seed, cfg, min_per_class):
    K = Y.shape[1]
    s = LinearStudent(X.shape[1], K)
    s.fit(X[idx], Y[idx], epochs=cfg.student_epochs, l2=cfg.student_l2, seed=seed, patience=cfg.student_patience)
    ood = KnnOOD(cfg.ood_k)
    ood.fit(X[idx], max_ref=cfg.ood_max_ref, seed=seed, y=Y[idx].argmax(1))
    thr = ood.threshold(cfg.ood_quantile, seed=seed)
    deferred = np.bincount(Y[idx].argmax(1), minlength=K) < min_per_class
    return s, ood, thr, deferred


def score(model, X, y):
    s, ood, thr, deferred = model
    P = s.predict_proba(X)
    pred = P.argmax(1)
    return P.max(1), (ood.score(X) <= thr) & ~deferred[pred], pred != y


def run_task(task, a):
    cfg = Config()
    X, Y, y, labels = load(task, Path(a.emb), Path(a.cache))
    K = Y.shape[1]
    grid = np.sort(threshold_grid(K))[::-1]                       # strictest first, as fit_policy scans
    budget = (1 - a.target) * (1 - cfg.fit_headroom)
    delta = 1 - cfg.confidence
    dU, dV = delta * a.delta_u_share, delta * (1 - a.delta_u_share)
    c, au = cfg.calib_fraction, a.audit
    T = Tables()
    out = []
    for draw in range(a.draws):
        rng = np.random.default_rng(1000 * draw + 7)
        perm = rng.permutation(len(X))
        n_P = int(a.boot * (1 - c))
        n_f = min(a.n_f, len(X) // 2)
        P_idx, f_idx, pop = perm[:n_P], perm[:n_f], perm[n_f:]
        t0 = time.time()
        Pm, fm = train(X, Y, P_idx, draw, cfg, a.min_per_class), train(X, Y, f_idx, draw, cfg, a.min_per_class)
        Pc, Pok, Pw = score(Pm, X[pop], y[pop])
        fc, fok, fw = score(fm, X[pop], y[pop])
        # the candidate's true rate and coverage at every threshold: means over the population
        R_true = counts_on_grid(fc[fok & fw], grid) / len(pop)
        C_true = counts_on_grid(fc[fok], grid) / len(pop)
        print(f"{task} draw {draw}: trained in {time.time() - t0:.0f}s; pop {len(pop):,}; "
              f"P agreement {1 - Pw.mean():.3f}, f agreement {1 - fw.mean():.3f}", flush=True)

        def fit(rows, table_ub, extra=None, fc=fc, fok=fok, fw=fw):
            """Fixed-sequence fit of f on calibration rows `rows` (indices into pop), all labelled."""
            k = counts_on_grid(fc[rows][fok[rows] & fw[rows]], grid)
            n_sel = counts_on_grid(fc[rows][fok[rows]], grid)
            return fst(lookup(table_ub, k), n_sel, budget)

        def p_threshold(rows, Pc=Pc, Pok=Pok, Pw=Pw):  # noqa: N803
            k = counts_on_grid(Pc[rows][Pok[rows] & Pw[rows]], grid)
            n_sel = counts_on_grid(Pc[rows][Pok[rows]], grid)
            j = fst(lookup(T.cp(len(rows), delta, kmax(len(rows))), k), n_sel, budget)
            return None if j is None else grid[j]

        def kmax(n):
            return int(budget * n + 8 * math.sqrt(budget * n + 1) + 30)

        for N in a.post:
            m_b, m_p = int(round(c * a.boot)), int(round(c * N))
            tabU = T.cp(m_b + m_p, dU, kmax(m_b + m_p))
            n_eff = m_b + au * m_p
            tabV = T.pooled(m_b, m_p, au, dV, kmax(n_eff))
            tabV_ac = T.pooled(m_b, N, au, dV, kmax(m_b + au * N))
            tabV_d = T.pooled(m_b, m_p, au, delta, kmax(n_eff))
            tabV_ac_d = T.pooled(m_b, N, au, delta, kmax(m_b + au * N))
            tabFull = T.cp(m_b + m_p, delta, kmax(m_b + m_p))
            for rep in range(a.reps):
                r = np.random.default_rng([draw, N, rep])
                boot = r.integers(0, len(pop), m_b)
                post = r.integers(0, len(pop), m_p)
                aud = r.random(m_p) < au
                res = {"task": task, "draw": draw, "post": N, "rep": rep}

                # production's threshold, from the bootstrap's calibration rows (as at its promotion)
                tP = p_threshold(boot)
                # ... and from an independent sample: a partition that doesn't depend on the calibration rows
                tP_ind = p_threshold(r.integers(0, len(pop), m_b))

                # today: bootstrap + audited rows, Clopper-Pearson
                rows = np.concatenate([boot, post[aud]])
                res["today"] = fit(rows, T.cp(len(rows), delta, kmax(len(rows))))
                # every post row labelled (what calibration could be with no labelling cost): a reference
                res["all_labelled"] = fit(np.concatenate([boot, post]), tabFull)

                # every audited request to calibration (not 1 in 5): Bin(N, a) audited rows, none to training
                aud_all = r.integers(0, len(pop), r.binomial(N, au))
                rows = np.concatenate([boot, aud_all])
                res["today_ac"] = fit(rows, T.cp(len(rows), delta, kmax(len(rows))))

                allrows = np.concatenate([boot, post])
                n_sel = counts_on_grid(fc[allrows][fok[allrows]], grid)
                for name, t_part, audited, tab_v in (("ipw", tP, post[aud], tabV), ("ipw_indep", tP_ind, post[aud], tabV),
                                                     ("ipw_ac", tP, aud_all, tabV_ac)):
                    A = np.zeros(len(pop), bool) if t_part is None else Pok & (Pc >= t_part)
                    u = allrows[~A[allrows]]                               # P sends these to Jev: all labelled
                    v = np.concatenate([boot[A[boot]], audited[A[audited]]])  # P answers these: boot + audits
                    kU = counts_on_grid(fc[u][fok[u] & fw[u]], grid)
                    kV = counts_on_grid(fc[v][fok[v] & fw[v]], grid)
                    res[name] = fst(lookup(tabU, kU) + lookup(tab_v, kV), n_sel, budget)
                    if name == "ipw":
                        res["share_in_A"] = float(A.mean())
                    if name in ("ipw", "ipw_ac"):
                        # diagnostic, not a method: U's rate known exactly (no slack, no share of delta), so V gets
                        # all of delta. No IPW bound can do better than this with the same labels
                        RU = counts_on_grid(fc[~A & fok & fw], grid) / len(pop)
                        tv = tabV_d if name == "ipw" else tabV_ac_d
                        res[name.replace("ipw", "oracleU")] = fst(RU + lookup(tv, kV), n_sel, budget)
                res["P_threshold"] = None if tP is None else float(tP)
                for m in METHODS:
                    j = res[m]
                    res[m] = {"coverage": 0.0 if j is None else float(C_true[j]),
                              "risk": 0.0 if j is None else float(R_true[j])}
                out.append(res)
    return out, budget


def summarize(rows, budget):
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["post"]), []).append(r)
    head = " | ".join(f"{m} cov" for m in METHODS) + " | " + " | ".join(f"{m} over" for m in METHODS)
    lines = [f"budget (fitted) {budget:.4f}; cov = mean held-out coverage, over = share of runs above the budget", "",
             f"| task | post requests | {head} | P answers | reps |",
             "|---|---:|" + "---:|" * (2 * len(METHODS) + 2)]
    for (task, N), rs in sorted(by.items()):
        cov = " | ".join(f"{np.mean([x[m]['coverage'] for x in rs]):.1%}" for m in METHODS)
        over = " | ".join(f"{np.mean([x[m]['risk'] > budget for x in rs]):.1%}" for m in METHODS)
        lines.append(f"| {task} | {N:,} | {cov} | {over} | {np.mean([x['share_in_A'] for x in rs]):.0%} | {len(rs)} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="directory with <task>.X.npy (bge-small embeddings of the cache)")
    ap.add_argument("--cache", default=str(Path(__file__).resolve().parent / "cache"))
    ap.add_argument("--tasks", nargs="+", default=["banking77", "clinc150", "ag_news", "tweet_sentiment",
                                                   "tweet_offensive"])
    ap.add_argument("--target", type=float, default=0.98)
    ap.add_argument("--audit", type=float, default=0.02)
    ap.add_argument("--boot", type=int, default=2000, help="requests before the first promotion")
    ap.add_argument("--post", type=int, nargs="+", default=[2000, 5000, 10000, 25000, 50000])
    ap.add_argument("--n-f", type=int, default=6000, help="the candidate's training rows")
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--delta-u-share", type=float, default=0.2, help="share of delta spent on U (the rest on V)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    budget = None
    for t in a.tasks:
        r, budget = run_task(t, a)
        rows += r
    Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}))
    print(summarize(rows, budget))


if __name__ == "__main__":
    main()
