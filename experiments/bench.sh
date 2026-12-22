#!/usr/bin/env bash
# The benchmark: record Jev's answers for every task (needs TYPESAFE_API_KEY; skipped for tasks whose cache
# is complete), replay each task through the loop once per seed, run the threshold-rule baselines, and rebuild the
# tables in docs/benchmarks.md and the README. Recording costs about $3 in total; replays and baselines are
# CPU-bound (a few hours; JOBS replays run at once, two threads each).
#
#   bash experiments/bench.sh                 # everything
#   JOBS=6 bash experiments/bench.sh --no-record     # from the shipped / already recorded caches only
#   TASKS="banking77 ag_news" SEEDS="0" bash experiments/bench.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi
TASKS=${TASKS:-"banking77 clinc150 ag_news tweet_sentiment tweet_offensive"}
SEEDS=${SEEDS:-"0 1 2 3 4 5"}
JOBS=${JOBS:-1}
EMB=experiments/results/emb
ANSWERS=${ANSWERS:-https://github.com/tomerglick57/Jevstiller/releases/download/answers-2026-09-26}
RECORD=1
[ "${1:-}" = "--no-record" ] && RECORD=0

replay() {  # task, seed: the replay, then its threshold at other targets
    set -euo pipefail
    local tag="bench-s$2" out="experiments/results/$1-cached-small-probs-t98-bench-s$2"
    echo "== replay: $1, seed $2"
    mkdir -p "$out"
    {
        "$PY" experiments/run.py --dataset "$1" --teacher cached --encoder small --embeddings "$EMB" --seed "$2" --tag "$tag" &&
        "$PY" experiments/target_curve.py "$1" --tag "$tag" --embeddings "$EMB"
    } > "$out/log.txt" 2>&1 || { tail -n 20 "$out/log.txt"; return 1; }
    rm -rf "$out/state"                               # its sample store, 100-600 MB
}
export -f replay
export PY EMB OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

for t in $TASKS; do
    if [ ! -f "experiments/cache/$t.jsonl" ]; then
        if [ ! -f "experiments/cache/$t.jsonl.gz" ]; then
            # Banking77's answers ship in the repo; the other tasks' are release assets (~13 MB in total)
            curl -fsSL -o "experiments/cache/$t.jsonl.gz" "$ANSWERS/$t.jsonl.gz" || rm -f "experiments/cache/$t.jsonl.gz"
        fi
        [ -f "experiments/cache/$t.jsonl.gz" ] && gunzip -k "experiments/cache/$t.jsonl.gz"
    fi
    if [ "$RECORD" = 1 ]; then
        echo "== recording Jev's answers: $t"
        "$PY" experiments/record_answers.py --dataset "$t"
    fi
    echo "== embeddings: $t"                          # once, for all its replays
    "$PY" experiments/embed_cache.py --out "$EMB" "$t"
done
for t in $TASKS; do for s in $SEEDS; do echo "$t $s"; done; done | xargs -P "$JOBS" -L 1 bash -c 'replay "$@"' _
for t in $TASKS; do
    echo "== baselines: $t"
    "$PY" experiments/baselines.py --dataset "$t"
done
"$PY" experiments/bench.py --write
