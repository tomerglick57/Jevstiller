"""Embed every text of a task's Jev answer cache once, with the default text encoder (bge-small, ONNX, CPU).

Replays of the same task then skip encoding (`run.py --embeddings DIR`, with the same results), and
`ipw_calibration.py` reads them too. Writes <out>/<task>.X.npy (row i embeds the cache's i-th line) and
<out>/<task>.meta.json (the encoder id, and Jev's label and confidence per line).

    python experiments/embed_cache.py --out experiments/results/emb banking77 clinc150
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jevstiller import load_encoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+", help="dataset names with a cache in --cache (banking77, clinc150, ...)")
    ap.add_argument("--out", required=True, help="directory for <task>.X.npy and <task>.meta.json")
    ap.add_argument("--cache", default=str(Path(__file__).resolve().parent / "cache"))
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = load_encoder("small", backend="onnx", device="cpu")
    for t in a.tasks:
        texts, labels, conf = [], [], []
        with open(Path(a.cache) / f"{t}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                texts.append(d["key"].split("\t", 1)[1])
                labels.append(d["label"])
                conf.append(d["confidence"])
        t0 = time.time()
        X = np.vstack([enc.encode(texts[i:i + a.batch]) for i in range(0, len(texts), a.batch)]).astype(np.float32)
        np.save(out / f"{t}.X.npy", X)
        (out / f"{t}.meta.json").write_text(json.dumps({"labels": labels, "confidence": conf, "encoder": enc.id}))
        print(t, X.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
