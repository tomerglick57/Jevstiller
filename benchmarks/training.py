"""How long a training takes on the CPUs this process may use, and what answers take meanwhile. No network, no key.

    python benchmarks/training.py                          # every CPU
    taskset -c 0 python benchmarks/training.py             # one CPU
    taskset -c 0,1 python benchmarks/training.py --at-once 2     # two questions train at once, on two CPUs
    docker run --rm --cpus 1 --network none -v "$PWD/benchmarks:/b:ro" --entrypoint python \\
        ghcr.io/tomerglick57/jevstiller:0.9.2 /b/training.py     # a container limited to one CPU

It uses the public API only, so it also measures the release that is installed, or in the image. Every training reads
the same rows and ends with the same model, so they differ only in time. As in the server, they run in low-priority
worker processes, two of them by default, and answering uses one BLAS thread.
"""
from __future__ import annotations

import argparse
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from jevstiller import Config, Jevstiller, SyntheticTeacher, SyntheticWorld, Task, train_pool
from jevstiller.encoders import HashEncoder


def answer(js: Jevstiller, texts, every_s: float, stop) -> str:
    """One request every `every_s` until `stop()`. Each latency counts from when the request was due, so a stall delays
    every request that falls into it."""
    lat, due = [], time.perf_counter()
    while not stop():
        due += every_s
        time.sleep(max(0.0, due - time.perf_counter()))
        js.classify(next(texts))
        lat.append((time.perf_counter() - due) * 1000)
    return "p50 {:.1f} ms, p90 {:.1f}, p99 {:.1f} (n = {})".format(*np.quantile(lat, [.5, .9, .99]), len(lat))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2500, help="labelled requests (2,500: a first training by default)")
    ap.add_argument("--dim", type=int, default=384, help="embedding size (384: bge-small, the default encoder)")
    ap.add_argument("--classes", type=int, default=5)
    ap.add_argument("--threads", type=int, default=Config().train_threads, help="Config.train_threads")
    ap.add_argument("--workers", type=int, default=2, help="training processes (the server's train_workers)")
    ap.add_argument("--at-once", type=int, default=1, help="how many questions train at the same time")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--every-ms", type=float, default=20, help="one request every so many ms")
    a = ap.parse_args()
    threadpool_limits(limits=1, user_api="blas")            # for answering, as the server does (blas_threads)
    labels = [f"team {i}" for i in range(a.classes)]
    world = SyntheticWorld(labels, seed=1)
    requests = [t for t, _ in world.sample(a.rows)]
    with (tempfile.TemporaryDirectory() as d, train_pool(a.workers) as pool, ThreadPoolExecutor(a.at_once) as callers):
        questions = [Jevstiller(Task(f"bench{i}", "Which team?", labels, target_agreement=0.95), SyntheticTeacher(world),
                                d, encoder=HashEncoder(a.dim), train_executor=pool,
                                config=Config(training="manual", train_threads=a.threads)) for i in range(a.at_once)]
        for js in questions:
            js.classify_batch(requests)
        list(pool.map(time.sleep, [1] * a.workers))         # start the workers before measuring

        def train() -> list[float]:
            """Train every question, all at once. How long each took."""
            t0 = time.perf_counter()
            return list(callers.map(lambda js: js.train_now() and time.perf_counter() - t0, questions))
        took = [s for _ in range(a.repeats) for s in train()]
        print(f"{a.rows:,} rows x {a.dim}, {a.classes} classes, train_threads {a.threads}, {a.at_once} at once, "
              f"{a.workers} worker(s): a training takes {np.median(took):.2f} s ({', '.join(f'{s:.2f}' for s in took)})", flush=True)
        js = questions[0]
        js.promote(js.train_now().version)                  # from here on most requests are answered locally
        texts = iter([t for t, _ in world.sample(20_000)])
        end = time.perf_counter() + 3
        print("  answers, no training: ", answer(js, texts, a.every_ms / 1000, lambda: time.perf_counter() > end))
        th = threading.Thread(target=train)
        t0 = time.perf_counter()
        th.start()
        print("  answers while training:", answer(js, texts, a.every_ms / 1000, lambda: not th.is_alive()),
              f"- {'that training' if a.at_once == 1 else 'those trainings'} took {time.perf_counter() - t0:.2f} s", flush=True)
        for js in questions:
            js.close()


if __name__ == "__main__":
    main()
