"""Record Jev's answer for every message of a dataset into experiments/cache/<dataset>.jsonl.

A replay only asks Jev about the rows it routes to the teacher, so a cache built from replays alone has holes,
and a later replay that routes slightly differently finds messages Jev never answered. This fills the cache
completely, so `experiments/reproduce.sh` (`--teacher cached`) can run without an API key. Messages already in the
cache are not asked again. Banking77 from nothing is 13,083 requests, 22.2M input tokens: $0.93 at $0.042 per million.

    python3 experiments/record_answers.py --dataset banking77      # TYPESAFE_API_KEY from the environment or .env
    python3 experiments/record_answers.py --dataset banking77 --jev-model jev-1.16.0   # into banking77-jev-1.16.0.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import LOADERS, answers_path  # noqa: E402
from jev_profile import load_env  # noqa: E402

from jevstiller import Task  # noqa: E402
from jevstiller.teachers import CachedTeacher  # noqa: E402
from jevstiller.teachers.jev import JevTeacher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="banking77", choices=[d for d in LOADERS if d != "synthetic"])
    ap.add_argument("--target", type=float, default=0.98, help="must match run.py's --target (part of the task version)")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--jev-model", default="jev-1.13.0", help="the Jev model asked; each has a cache of its own")
    a = ap.parse_args()
    load_env()
    ds = LOADERS[a.dataset]()
    task = Task(name=a.dataset, instructions=ds["instructions"], classes=ds["classes"], target_agreement=a.target)
    teacher = CachedTeacher(JevTeacher(model=a.jev_model), answers_path(a.dataset, a.jev_model))
    texts = [t for t, _ in ds["rows"]]
    errors = 0
    for i in range(0, len(texts), a.batch):
        out = teacher.classify(texts[i:i + a.batch], task)
        errors += sum(isinstance(o, Exception) for o in out)
        print(f"{min(i + a.batch, len(texts)):>6,}/{len(texts):,}  cache hits {teacher.hits:,}  Jev calls {teacher.misses:,}  errors {errors}",
              flush=True)
    if errors:
        print(f"{errors} answers failed; run again to fetch them.")
        sys.exit(1)
    print(f"complete: {len(teacher.cache):,} answers in {teacher.path}")


if __name__ == "__main__":
    main()
