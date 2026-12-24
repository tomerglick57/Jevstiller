"""Does Jev give the same message the same answer every time? One version is asked the same Banking77 messages again.

    python3 experiments/repeat_answers.py --jev-model jev-1.16.0             # asks 300 messages once: a pass
    python3 experiments/repeat_answers.py --jev-model jev-1.16.0 --compare   # no Jev call: compares the passes so far

version_change.py counts every answer that differs between two versions as a change of version, also one that a single
version would change from one call to the next. This measures how many of those there are. Each run asks the same
messages, a random sample, once more and adds the answers to experiments/results/repeat-<model>.jsonl, so run it
twice, hours apart. The passes are compared with each other, and with the version's recorded answers if
experiments/cache/ has them (1.14's and 1.16's are in the release answers-2026-12-24). Needs TYPESAFE_API_KEY from the
environment or .env. 300 messages are 510,000 input tokens: $0.02 at $0.042 per million.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import LOADERS, answers_path  # noqa: E402
from jev_profile import load_env  # noqa: E402

from jevstiller import Task  # noqa: E402
from jevstiller._calibrate import clopper_pearson_upper  # noqa: E402
from jevstiller.teachers.jev import JevTeacher  # noqa: E402

DATASET = "banking77"


def compare(name: str, a: dict[str, dict], b: dict[str, dict]) -> dict:
    """Two answers of one version to each message."""
    both = [t for t in a if t in b]
    changed = [t for t in both if a[t]["label"] != b[t]["label"]]
    moved = [max(abs(p - b[t]["probs"].get(c, 0.0)) for c, p in a[t]["probs"].items()) for t in both]
    r = {"pair": name, "messages": len(both), "changed": len(changed),
         "changed_at_most": clopper_pearson_upper(len(changed), len(both), 0.05),
         "changed_from_0.6": sum(min(a[t]["confidence"], b[t]["confidence"]) >= 0.6 for t in changed),
         "same_probabilities": sum(m == 0 for m in moved), "largest_move": max(moved, default=0.0)}
    print(f"{name}: {r['changed']} of {r['messages']} messages got another label (at most {r['changed_at_most']:.1%} of all "
          f"messages, with 95% confidence), {r['changed_from_0.6']} of them where both answers were at least 0.6 sure; "
          f"identical probabilities on {r['same_probabilities']}, largest change of one {r['largest_move']:.3f}")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-model", default="jev-1.16.0")
    ap.add_argument("--messages", type=int, default=300)
    ap.add_argument("--compare", action="store_true", help="ask nothing, only compare the passes so far")
    a = ap.parse_args()
    ds = LOADERS[DATASET]()
    task = Task(name=DATASET, instructions=ds["instructions"], classes=ds["classes"], target_agreement=0.98)
    texts = random.Random(0).sample(sorted({t for t, _ in ds["rows"]}), a.messages)
    path = ROOT / "experiments" / "results" / f"repeat-{a.jev_model}.jsonl"

    rows = [json.loads(line) for line in open(path)] if path.exists() else []
    if not a.compare:
        load_env()
        asked = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        answers = JevTeacher(model=a.jev_model).classify(texts, task)
        failed = [o for o in answers if isinstance(o, Exception)]
        if failed:
            raise SystemExit(f"{len(failed)} of {len(texts)} requests failed, nothing written: {failed[0]!r}")
        n = 1 + max((r["pass"] for r in rows), default=0)
        rows += (new := [{"pass": n, "asked": asked, "text": t, "label": o.label, "probs": o.probs, "confidence": o.confidence,
                          "latency_ms": o.latency_ms, "input_tokens": o.input_tokens, "model": o.model}
                         for t, o in zip(texts, answers, strict=True)])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)
        print(f"asked {a.jev_model} {len(texts)} messages, {asked}: {sum(o.input_tokens for o in answers):,} input tokens, "
              f"p50 {statistics.median(o.latency_ms for o in answers):.0f} ms, answered by {sorted({o.model for o in answers})}")

    passes: dict[str, dict[str, dict]] = {}
    cache = answers_path(DATASET, a.jev_model)
    if cache.exists():
        with open(cache) as f:
            old = {(d := json.loads(line))["key"].split("\t", 1)[1]: d for line in f}
        passes["recorded"] = {t: old[t] for t in texts if t in old}
    for r in rows:
        passes.setdefault(f"pass {r['pass']} ({r['asked']})", {})[r["text"]] = r
    pairs = [compare(f"{x} / {y}", passes[x], passes[y]) for x, y in combinations(passes, 2)]
    path.with_suffix(".json").write_text(json.dumps({"model": a.jev_model, "pairs": pairs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
