"""How many training rows does a label need before the student may answer with it (Config.min_samples_per_class)?

    python3 experiments/rare_labels.py [--datasets banking77 clinc150] [--seeds 10] [--jobs 4] [--embeddings DIR]

Uses the recorded Jev answers (no API key). For each seed, a student is trained by the loop's own code at its default
settings on as many rows as a task's first student gets: 2,000 to train, 500 to calibrate. Its routing policy is then
fitted at several minimums and judged on the rows left over. Two tables:

- per minimum: the labels the student may answer with, what it answers, and how many of those answers differ from Jev's;
- at the default minimum: the same, grouped by how many training rows the answered label had.

Writes experiments/results/rare-labels.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import LOADERS  # noqa: E402
from run import TextEmbeddings  # noqa: E402

from jevstiller import Config, Task, load_encoder  # noqa: E402
from jevstiller._training import fit_candidate, refit_policy  # noqa: E402
from jevstiller.teachers._replay import state_text  # noqa: E402

CACHE = ROOT / "experiments" / "cache"
MINIMUMS = (50, 20, 10, 5)
GROUPS = ((5, 9), (10, 19), (20, 49), (50, None))


@lru_cache
def answers(dataset: str, embeddings: str | None):
    """The task, and per recorded message its embedding, Jev's probabilities and Jev's label."""
    ds = LOADERS[dataset]()
    task = Task(dataset, ds["instructions"], ds["classes"], target_agreement=0.98)
    cache = {(d := json.loads(line))["key"].split("\t", 1)[1]: d for line in open(CACHE / f"{dataset}.jsonl")}
    texts = [t for t in (state_text(r) for r, _ in ds["rows"]) if t in cache]
    enc = (TextEmbeddings(Path(embeddings), dataset, CACHE / f"{dataset}.jsonl") if embeddings
           else load_encoder("small", backend="onnx", device="cpu"))
    P = np.array([[cache[t]["probs"].get(c, 0.0) for c in task.labels] for t in texts], np.float32)
    return task, enc.encode(texts), P, np.array([task.labels.index(cache[t]["label"]) for t in texts])


def run(dataset: str, seed: int, a: argparse.Namespace) -> dict:
    task, X, P, y = answers(dataset, a.embeddings)
    cfg, labels = Config(), task.labels
    pick = np.random.default_rng(seed).permutation(len(X))
    tr, ca, te = np.split(pick, [a.train, a.train + a.calib])
    had = np.bincount(y[tr], minlength=len(labels))
    level = dict(budget=task.budget * (1 - cfg.fit_headroom), delta=1 - cfg.confidence)
    c = fit_candidate(X[tr], P[tr], None, X[ca], y[ca], **level, ood_quantile=cfg.ood_quantile, ood_k=cfg.ood_k,
                      epochs=cfg.student_epochs, l2=cfg.student_l2, patience=cfg.student_patience, seed=seed,
                      threads=cfg.train_threads, labels=labels, ood_max_ref=cfg.ood_max_ref)
    Q = c.student.predict_proba(X[te])
    pred, conf, ood = Q.argmax(axis=1), Q.max(axis=1), c.ood.score(X[te])
    differs, names = pred != y[te], np.array(labels, dtype=object)[pred]
    out = {"dataset": dataset, "seed": seed, "test": len(te), "minimums": {}, "groups": []}
    for m in MINIMUMS:
        rare = [lab for lab, n in zip(labels, had, strict=True) if n < m]
        policy = refit_policy(c.student, c.ood, replace(c.policy, deferred_labels=rare), X[ca], y[ca], **level,
                              labels=labels, yc_conf=P[ca].max(axis=1), Yc=P[ca])
        local = policy.accepts(conf, ood, names)
        out["minimums"][m] = {"labels": len(labels) - len(rare), "local": int(local.sum()),
                              "differ": int((local & differs).sum())}
        if m == cfg.min_samples_per_class:
            for lo, hi in GROUPS:
                g = (had[pred] >= lo) & (had[pred] <= (hi or len(tr)))
                out["groups"].append({"predicted": int(g.sum()), "local": int((local & g).sum()),
                                      "differ": int((local & g & differs).sum())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["banking77", "clinc150"])
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--calib", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4, help="students trained at once")
    ap.add_argument("--embeddings", default=None, help="precomputed text embeddings (embed_cache.py), as for run.py")
    a = ap.parse_args()
    todo = [(d, s) for d in a.datasets for s in range(a.seeds)]
    with ProcessPoolExecutor(a.jobs) as pool:
        runs = [f.result() for f in [pool.submit(run, d, s, a) for d, s in todo]]
    print(f"{a.train:,} training and {a.calib:,} calibration rows, {a.seeds} splits per task\n")
    print("| Task | Minimum | Labels it may use | Answered locally | Differing, of all requests | Differing, of local "
          "answers |\n|---|---:|---:|---:|---:|---:|")
    for d in a.datasets:
        mine = [r for r in runs if r["dataset"] == d]
        n = sum(r["test"] for r in mine)
        for m in MINIMUMS:
            v = [r["minimums"][m] for r in mine]
            local, differ = sum(x["local"] for x in v), sum(x["differ"] for x in v)
            print(f"| {d} | {m} | {np.mean([x['labels'] for x in v]):.0f} | {local / n:.1%} | {differ / n:.2%} | "
                  f"{differ / max(local, 1):.1%} |")
    print(f"\nAt the default minimum ({Config().min_samples_per_class}), by the training rows of the label given:\n")
    print("| Task | Training rows | Predicted for | Of those, answered locally | Differing, of local answers |\n"
          "|---|---:|---:|---:|---:|")
    for d in a.datasets:
        mine = [r for r in runs if r["dataset"] == d]
        n = sum(r["test"] for r in mine)
        for i, (lo, hi) in enumerate(GROUPS):
            pred, local, differ = (sum(r["groups"][i][k] for r in mine) for k in ("predicted", "local", "differ"))
            print(f"| {d} | {f'{lo}–{hi}' if hi else f'{lo} or more'} | {pred / n:.1%} of requests | "
                  f"{local / max(pred, 1):.1%} | {differ / max(local, 1):.1%} (of {local:,}) |")
    dst = ROOT / "experiments" / "results" / "rare-labels.json"
    dst.write_text(json.dumps({"train": a.train, "calib": a.calib, "runs": runs}, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
