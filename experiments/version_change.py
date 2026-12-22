"""Does a student of one Jev version keep the target on the next one? Banking77, jev-1.13.0 -> jev-1.14.0.

    python3 experiments/version_change.py [--seeds 10] [--jobs 4] [--embeddings DIR]

Both versions' answers are recorded, so there is no Jev call and no API key: 1.13's ship with the repository, 1.14's
are the release asset answers-2026-10-17 (unpack it into experiments/cache/). The test rows are the 2,000 messages the
1.14 replay held out (docs/benchmarks.md, "Jev 1.14"): a random sample, answered by both versions. For each seed, a
student and its routing policy are fitted by the loop's own code, with its default settings, on 5,000 other messages
with 1.13's answers (4,000 to train, 1,000 to calibrate), and left as they are. The student's answers on the test rows
are then compared with each version's. Writes experiments/results/version-change.json.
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
from datasets import LOADERS  # noqa: E402
from run import TextEmbeddings  # noqa: E402

from jevstiller import Config, Task, load_encoder  # noqa: E402
from jevstiller._training import fit_candidate  # noqa: E402
from jevstiller.teachers._replay import state_text  # noqa: E402

CACHE = ROOT / "experiments" / "cache"


def student(seed: int, a: argparse.Namespace, X, P, was, now, labels, budget) -> dict:
    cfg = Config()
    test, rest = np.arange(len(now)), np.arange(len(now), len(X))
    pick = np.random.default_rng(seed).permutation(rest)
    tr, ca = pick[:a.train], pick[a.train:a.train + a.calib]
    rare = [c for c, n in zip(labels, np.bincount(was[tr], minlength=len(labels)), strict=True)
            if n < cfg.min_samples_per_class]
    c = fit_candidate(X[tr], P[tr], None, X[ca], was[ca], budget=budget * (1 - cfg.fit_headroom),
                      delta=1 - cfg.confidence, ood_quantile=cfg.ood_quantile, ood_k=cfg.ood_k,
                      epochs=cfg.student_epochs, l2=cfg.student_l2, patience=cfg.student_patience, seed=seed,
                      threads=cfg.train_threads, labels=labels, deferred_labels=rare, ood_max_ref=cfg.ood_max_ref)
    Q = c.student.predict_proba(X[test])
    pred = Q.argmax(axis=1)
    local = c.policy.accepts(Q.max(axis=1), c.ood.score(X[test]), np.array(labels, dtype=object)[pred])
    return {"seed": seed, "coverage": float(local.mean()), "differs_from_1.13": float((local & (pred != was[test])).mean()),
            "differs_from_1.14": float((local & (pred != now)).mean()),
            "versions_agree_where_local": float((was[test] == now)[local].mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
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
    old, new = ({(d := json.loads(line))["key"].split("\t", 1)[1]: d for line in open(CACHE / f)}
                for f in ("banking77.jsonl", "banking77-jev-1.14.0.jsonl"))
    rows = list(ds["rows"])
    np.random.default_rng(0).shuffle(rows)                      # as run.py does: the 1.14 replay was seed 0
    texts = [state_text(t) for t, _ in rows]
    P = np.array([[old[t]["probs"].get(c, 0.0) for c in labels] for t in texts], np.float32)
    was = np.array([idx[old[t]["label"]] for t in texts])
    now = np.array([idx[new[t]["label"]] for t in texts[:2000]])
    enc = (TextEmbeddings(Path(a.embeddings), "banking77", CACHE / "banking77.jsonl") if a.embeddings
           else load_encoder("small", backend="onnx", device="cpu"))
    X = enc.encode(texts)
    same = float((was[:2000] == now).mean())
    print(f"{len(now):,} test messages: 1.13 and 1.14 give the same label on {same:.1%}", flush=True)
    runs = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(student, range(a.seeds), *map(repeat, (a, X, P, was, now, labels, task.budget))):
            runs.append(r)
            print(f"  student {r['seed']}: answers {r['coverage']:.1%}; differs from 1.13 on {r['differs_from_1.13']:.2%} "
                  f"and from 1.14 on {r['differs_from_1.14']:.2%} of all requests", flush=True)

    def col(k: str) -> np.ndarray:
        return np.array([r[k] for r in runs])
    print(f"a 1.13 student, unchanged: answers {col('coverage').mean():.1%} of requests, and gives another answer than "
          f"1.14 on {col('differs_from_1.14').mean():.2%} of all requests (highest {col('differs_from_1.14').max():.2%}; the "
          f"budget is {task.budget:.0%}). On what it answers, 1.13 and 1.14 agree on "
          f"{col('versions_agree_where_local').mean():.1%}.")
    dst = ROOT / "experiments" / "results" / "version-change.json"
    dst.write_text(json.dumps({"same_label": same, "train": a.train, "calib": a.calib, "runs": runs}, indent=1))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
