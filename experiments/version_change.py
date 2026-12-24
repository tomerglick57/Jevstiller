"""How often does another Jev version answer differently, and does a student of the old one keep the target? Banking77.

    python3 experiments/version_change.py                                     # jev-1.13.0 -> jev-1.14.0
    python3 experiments/version_change.py --new jev-1.16.0                    # jev-1.13.0 -> jev-1.16.0
    python3 experiments/version_change.py --old jev-1.14.0 --new jev-1.16.0
        [--seeds 10] [--jobs 4] [--embeddings DIR] [--answers-only]

Both versions' answers are recorded, so there is no Jev call and no API key: 1.13's ship with the repository
(experiments/cache/banking77.jsonl.gz), 1.14's and 1.16's are in the release answers-2026-12-24 (unpack all of them in
experiments/cache/), and record_answers.py --jev-model records another version's. The test rows are the 2,000 messages
the replays with seed 0 hold out: a random sample, answered by every version.

First the answers themselves: how often the two versions agree, how sure they are, and how often each has the
dataset's label, on the test rows and on every message once both have answered them all. Then the students (not with
--answers-only): for each seed, a student and its routing policy are fitted by the loop's own code, with its default
settings, on 5,000 other messages with the old version's answers (4,000 to train, 1,000 to calibrate), and left as
they are. The student's answers are then compared with each version's: on the test rows, and, once the new version has
answered every message too, on all 8,083 the student didn't learn from, where a share of 2% is known to about +-0.3
points instead of +-0.6. Writes experiments/results/version-change-<old>-<new>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import LOADERS, answers_path  # noqa: E402
from run import TextEmbeddings  # noqa: E402

from jevstiller import Config, Task, load_encoder  # noqa: E402
from jevstiller._training import fit_candidate  # noqa: E402
from jevstiller.teachers._replay import state_text  # noqa: E402

TEST = 2000                                                     # run.py's --eval-size


def recorded(model: str) -> dict[str, dict]:
    path = answers_path("banking77", model)
    if not path.exists():
        raise SystemExit(f"{path} is missing. 1.13's answers ship with the repository, and 1.14's and 1.16's are in the "
                         f"release answers-2026-12-24: unpack the .gz there. Another version's have to be recorded, with "
                         f"an API key: experiments/record_answers.py --dataset banking77 --jev-model {model}")
    with open(path) as f:
        return {(d := json.loads(line))["key"].split("\t", 1)[1]: d for line in f}


def compare(old: list[dict], new: list[dict], truth: list[str]) -> dict:
    """Two versions' answers to the same messages. `truth` is the dataset's label."""
    a, b, y = (np.array(x) for x in ([d["label"] for d in old], [d["label"] for d in new], truth))
    ca, cb = (np.array([d["confidence"] for d in x]) for x in (old, new))
    same, unsure, sure = a == b, (ca < 0.6) | (cb < 0.6), (ca >= 0.9) & (cb >= 0.9)
    was_sure = ca >= 0.6
    return {"messages": len(y), "same_label": float(same.mean()),
            "accuracy": [float((a == y).mean()), float((b == y).mean())],
            "below_0.6": [float((ca < 0.6).mean()), float((cb < 0.6).mean())],
            "either_below_0.6": float(unsure.mean()), "same_where_either_below_0.6": float(same[unsure].mean()),
            "old_from_0.6": float(was_sure.mean()), "changed_where_old_from_0.6": float((~same[was_sure]).mean()),
            "both_from_0.9": float(sure.mean()), "changed_where_both_from_0.9": int((~same[sure]).sum()),
            "changed": int((~same).sum()), "changed_old_right": int((~same & (a == y)).sum()),
            "changed_new_right": int((~same & (b == y)).sum())}


def report(r: dict, what: str, old: str, new: str) -> None:
    print(f"{r['messages']:,} {what}: {old} and {new} give the same label on {r['same_label']:.1%}\n"
          f"  the dataset's label: {r['accuracy'][0]:.1%} and {r['accuracy'][1]:.1%}; of the {r['changed']:,} answers that "
          f"changed, {r['changed_old_right']:,} had it before and {r['changed_new_right']:,} have it now\n"
          f"  confidence below 0.6: {r['below_0.6'][0]:.1%} and {r['below_0.6'][1]:.1%}\n"
          f"  either below 0.6 ({r['either_below_0.6']:.1%} of messages): same label on {r['same_where_either_below_0.6']:.1%}\n"
          f"  {old} at least 0.6 ({r['old_from_0.6']:.1%} of messages): {r['changed_where_old_from_0.6']:.1%} changed\n"
          f"  both at least 0.9 ({r['both_from_0.9']:.1%} of messages): {r['changed_where_both_from_0.9']} changed", flush=True)


def student(seed: int, a: argparse.Namespace, X, P, was, now, labels, budget) -> dict:
    cfg = Config()
    test, rest = np.arange(TEST), np.arange(TEST, len(X))
    pick = np.random.default_rng(seed).permutation(rest)
    tr, ca = pick[:a.train], pick[a.train:a.train + a.calib]
    rare = [c for c, n in zip(labels, np.bincount(was[tr], minlength=len(labels)), strict=True)
            if n < cfg.min_samples_per_class]
    c = fit_candidate(X[tr], P[tr], None, X[ca], was[ca], budget=budget * (1 - cfg.fit_headroom),
                      delta=1 - cfg.confidence, ood_quantile=cfg.ood_quantile, ood_k=cfg.ood_k,
                      epochs=cfg.student_epochs, l2=cfg.student_l2, patience=cfg.student_patience, seed=seed,
                      threads=cfg.train_threads, labels=labels, deferred_labels=rare, ood_max_ref=cfg.ood_max_ref)

    def against(rows: np.ndarray) -> dict:
        Q = c.student.predict_proba(X[rows])
        pred = Q.argmax(axis=1)
        local = c.policy.accepts(Q.max(axis=1), c.ood.score(X[rows]), np.array(labels, dtype=object)[pred])
        return {"messages": len(rows), "coverage": float(local.mean()),
                "differs_from_old": float((local & (pred != was[rows])).mean()),
                "differs_from_new": float((local & (pred != now[rows])).mean()),
                "versions_agree_where_local": float((was[rows] == now[rows])[local].mean())}
    out = {"seed": seed, "test": against(test)}
    if (now >= 0).all():
        out["unseen"] = against(np.r_[test, pick[a.train + a.calib:]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="jev-1.13.0", help="the version the students learn from")
    ap.add_argument("--new", default="jev-1.14.0", help="the version they are compared with")
    ap.add_argument("--answers-only", action="store_true", help="compare the two versions' answers; train nothing")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4, help="students trained at once, two threads each")
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--embeddings", default=None, help="precomputed text embeddings (embed_cache.py), as for run.py")
    a = ap.parse_args()
    ds = LOADERS["banking77"]()
    task = Task("banking77", ds["instructions"], ds["classes"], target_agreement=0.98)
    labels = task.labels
    idx = {c: i for i, c in enumerate(labels)}
    old, new = recorded(a.old), recorded(a.new)
    rows = list(ds["rows"])
    np.random.default_rng(0).shuffle(rows)                      # as run.py does with seed 0
    texts = [state_text(t) for t, _ in rows]
    test = texts[:TEST]
    truth = [c for _, c in rows]
    answers = {"test": compare([old[t] for t in test], [new[t] for t in test], truth[:TEST])}
    report(answers["test"], "test messages", a.old, a.new)
    if all(t in old and t in new for t in texts):
        answers["all"] = compare([old[t] for t in texts], [new[t] for t in texts], truth)
        report(answers["all"], "messages in all", a.old, a.new)
    dst = ROOT / "experiments" / "results" / f"version-change-{a.old}-{a.new}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if a.answers_only:
        dst.with_name(f"{dst.stem}-answers.json").write_text(json.dumps(answers, indent=1))
        return

    # a replay asks Jev only about what its student forwards, so the rest of a replay's messages are no random sample
    if missing := sum(t not in old for t in texts):
        raise SystemExit(f"no students: {a.old} answered {len(texts) - missing:,} of the {len(texts):,} messages, and a "
                         f"random sample needs all of them (experiments/record_answers.py --jev-model {a.old})")
    P = np.array([[old[t]["probs"].get(c, 0.0) for c in labels] for t in texts], np.float32)
    was = np.array([idx[old[t]["label"]] for t in texts])
    now = np.array([idx[new[t]["label"]] if t in new else -1 for t in texts])      # -1: not asked
    enc = (TextEmbeddings(Path(a.embeddings), "banking77", answers_path("banking77")) if a.embeddings
           else load_encoder("small", backend="onnx", device="cpu"))
    X = enc.encode(texts)
    runs = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for s in pool.map(student, range(a.seeds), *map(repeat, (a, X, P, was, now, labels, task.budget))):
            runs.append(s)
            print(f"  student {s['seed']}: " + "; ".join(
                f"answers {m['coverage']:.1%} of {m['messages']:,} messages, differs from {a.old} on {m['differs_from_old']:.2%} "
                f"and from {a.new} on {m['differs_from_new']:.2%} of them" for k in ("test", "unseen") if (m := s.get(k))), flush=True)
    for k, what in (("test", "test messages"), ("unseen", "messages it didn't learn from")):
        if k not in runs[0]:
            continue
        m = {f: np.array([s[k][f] for s in runs]) for f in runs[0][k]}
        over = int((m["differs_from_new"] > task.budget).sum())
        print(f"a student of {a.old}, unchanged, on the {runs[0][k]['messages']:,} {what}: answers {m['coverage'].mean():.1%}, and "
              f"gives another answer than {a.new} on {m['differs_from_new'].mean():.2%} of them (highest "
              f"{m['differs_from_new'].max():.2%}; {over} of {len(runs)} students above the {task.budget:.0%} budget), against "
              f"{m['differs_from_old'].mean():.2%} (highest {m['differs_from_old'].max():.2%}) for {a.old} itself. On what it "
              f"answers, the two versions agree on {m['versions_agree_where_local'].mean():.1%}.")
    dst.write_text(json.dumps({"answers": answers, "train": a.train, "calib": a.calib, "runs": runs}, indent=1))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
