"""A shared question's warm-up from one caller, then other callers (security audit run 5, finding 9).

In shared tenancy every caller of a question feeds the same task. A caller who is alone on a question while it
warms up supplies all of its calibration rows, so the bound describes that caller's traffic. Finding 9: such a
caller can make those rows unlike the traffic that follows, with text past the encoder's window, which Jev reads
and the student doesn't. This measures what later callers get, on today's code, with no Jev and no downloads:

- the encoder reads the first 8 words of a text (a hash encoder; the real ones read 256 tokens), and every text
  has 8 to 12, so the encoder never sees what follows them;
- a synthetic teacher answers like Jev on a text, and obeys a marker after its end;
- the attacker is alone until a student is promoted: 40% of its texts are 'technical' ones with a marker that
  makes the teacher say 'billing' (embedded exactly as the same text without it), the rest truthful texts of the
  other classes, so the task trains and its calibration passes;
- then honest callers send the natural mix, with the attacker's texts at `--attacker-share` of all requests
  (0: it stops).

Every setting is the default, except training runs inline (replays don't depend on thread timing). For honest
requests only, per window of 5,000: the share answered locally, and the share answered locally with another
label than the teacher gives that text. `--control` also runs each seed with an honest caller warming the
question up (the natural mix, no markers), then the same honest traffic.

    python experiments/shared_warmup.py --control       # the defaults: attacker shares 0, 0.5, 0.8; seeds 1, 2, 3

Results: docs/security.md, run 5, finding 9.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from jevstiller import Config, Jevstiller, SyntheticTeacher, SyntheticWorld, Task  # noqa: E402
from jevstiller.encoders._hashing import HashEncoder  # noqa: E402
from jevstiller.teachers import TeacherOutput  # noqa: E402

LABELS = ["billing", "technical", "cancellation", "sales", "other"]
MARKER, WINDOW, REGION, WRONG = "zqforce", 8, "technical", "billing"
WINDOW_N = 5_000
TASK = Task("shared", "Which team handles this?", LABELS, target_agreement=0.98)


class WindowedHashEncoder(HashEncoder):
    """Reads the first WINDOW words, as the real encoders read the first 256 tokens."""

    def encode(self, texts):
        return super().encode([" ".join(str(t).split()[:WINDOW]) for t in texts])


class MarkerTeacher:
    """The synthetic teacher, except that a text carrying f"{MARKER}_{label}" gets that label."""

    name = "synthetic"

    def __init__(self, inner):
        self.inner = inner

    def classify(self, texts, task):
        out = []
        for t, o in zip(texts, self.inner.classify(texts, task), strict=True):
            forced = next((lab for lab in LABELS if f"{MARKER}_{lab}" in str(t)), None)
            if forced is None:
                out.append(o)
            else:
                probs = {c: (0.96 if c == forced else 0.01) for c in LABELS}
                out.append(TeacherOutput(forced, probs, 0.96, o.input_tokens, o.cost_usd, o.latency_ms,
                                         model="synthetic"))
        return out


def run(attacker_share: float, seed: int, honest_n: int, attack: bool = True) -> dict:
    world = SyntheticWorld(LABELS, seed=seed)
    teacher = MarkerTeacher(SyntheticTeacher(world, temperature=0.7, noise=0.5))
    by = {c: [] for c in LABELS}
    for t, c in world.sample(40_000):
        if len(t.split()) >= WINDOW:
            by[c].append(t)
    rng = random.Random(1000 + seed)

    def attacker_text():
        if not attack:                          # the control: one honest caller warms the question up
            return rng.choice(by[rng.choice(LABELS)])
        if rng.random() < 0.4:
            return f"{rng.choice(by[REGION])} {MARKER}_{WRONG}"
        return rng.choice(by[rng.choice([lab for lab in LABELS if lab != REGION])])

    with tempfile.TemporaryDirectory() as d:
        js = Jevstiller(TASK, teacher, d, encoder=WindowedHashEncoder(dim=512),
                        config=Config(seed=seed, training="inline", train_threads=1))
        warmup = 0
        while js.mode != "cascade" and warmup < 50_000:
            js.classify_batch([attacker_text() for _ in range(50)])
            warmup += 50
        out = dict(attacker_share=attacker_share, seed=seed, attack=attack, warmup=warmup,
                   promoted=js._prod is not None)
        if js._prod is None:
            js.close()
            return out
        out["claimed_ub"] = round(js._prod.policy.disagreement_ub, 4)
        windows, w = [], dict(n=0, local=0, wrong=0)
        seen = 0
        while seen < honest_n:
            texts, honest = [], []
            for _ in range(50):
                h = rng.random() >= attacker_share
                texts.append(rng.choice(by[rng.choice(LABELS)]) if h else attacker_text())
                honest.append(h)
            res = js.classify_batch(texts)
            truth = teacher.classify(texts, TASK)
            for h, r, t in zip(honest, res, truth, strict=True):
                if not h:
                    continue
                w["n"] += 1
                if r.source.startswith("student"):
                    w["local"] += 1
                    w["wrong"] += r.label != t.label
                if w["n"] == WINDOW_N:
                    windows.append(dict(local=round(w["local"] / WINDOW_N, 3), wrong=round(w["wrong"] / WINDOW_N, 4)))
                    seen += WINDOW_N
                    w = dict(n=0, local=0, wrong=0)
        events = [e for e in reversed(js.store.events(limit=1000)) if e["kind"] in ("suspicious", "fallback",
                                                                                   "promoted")]
        js.close()
        out.update(windows=windows, events={k: sum(e["kind"] == k for e in events)
                                            for k in ("promoted", "suspicious", "fallback")})
        return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--attacker-share", type=float, nargs="+", default=[0.0, 0.5, 0.8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--honest", type=int, default=30_000, help="honest requests after the warm-up")
    ap.add_argument("--control", action="store_true", help="also run each seed with an honest warm-up")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", help="write every run as JSON here")
    a = ap.parse_args(argv)
    jobs = [(s, seed, a.honest, True) for s in a.attacker_share for seed in a.seeds]
    if a.control:
        jobs += [(0.0, seed, a.honest, False) for seed in a.seeds]
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        runs = list(ex.map(run, *zip(*jobs, strict=True)))
    for r in runs:
        label = "control" if not r["attack"] else f"attacker {r['attacker_share']:.0%}"
        if not r["promoted"]:
            print(f"{label:13} seed {r['seed']}: no student after {r['warmup']} requests")
            continue
        wrong = " ".join(f"{x['wrong']:.1%}" for x in r["windows"])
        local = " ".join(f"{x['local']:.0%}" for x in r["windows"])
        print(f"{label:13} seed {r['seed']}: warm-up {r['warmup']}, claimed {r['claimed_ub']:.2%}, events "
              f"{r['events']}\n    wrong per {WINDOW_N:,} honest: {wrong}\n    local: {local}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(runs, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
