# Benchmarks

Performance scripts. No network, no API key; they use the synthetic teacher (`load.py` and `soak.py` run it as a fake Jev over HTTP). Results and dates are in
[docs/benchmarks.md](../docs/benchmarks.md).

| Script | Measures | Typical run |
|---|---|---|
| `concurrency.py` | Throughput and latency of one task with 32 concurrent callers and a slow fake teacher (P1.1) | `python benchmarks/concurrency.py` (seconds) |
| `concurrency.py --during-training` | Serving p50/p99 while 5 other tasks train, across 6 training setups (threads vs process pool, BLAS capped or not, pool size) (P1.3) | `--rows 15000 --repeats 3` (~30 min) |
| `training.py` | One training, or several at once (`--at-once 2`), on the CPUs the process may use, and the latency of answers meanwhile | `taskset -c 0 python benchmarks/training.py` (seconds); in a container limited to one CPU: see the script |
| `manager.py` | Many tasks: resident memory, loads/unloads, hit/reload/first-open latency with a hot/cold traffic mix (P2.1) | `python benchmarks/manager.py` (1,000 tasks, ~1 min); `--requests 60000` for a longer run |
| `load.py` | A real `jevstiller serve` behind closed-loop clients: throughput and latency (client- and server-side) for forward-only, local and mixed traffic (P6.4) | `python benchmarks/load.py --encoder small` (~20 min); `--scenarios forward --encoder hash` in a minute |
| `encoders.py` | The text encoder path alone (the encoder in its `BatchingEncoder`, as the server runs it) under 16/64/256 concurrent callers, on real and synthetic text: texts per second, p50/p90/p99, CPU time per text. Downloads the model and the datasets once | `python benchmarks/encoders.py` (~4 min); `--batch-sizes 8 16 64 --repeats 2` compares batch sizes in one run; two checkouts: run it with `PYTHONPATH` set to each; `--callers 1`: low load, one text every 20 ms; in a container with a CPU limit: see the script |
| `soak.py` | A real server under steady traffic for a long time, with the fake Jev silently changing its answers halfway: local share, RSS vs model memory, reloads (P6.6) | `python benchmarks/soak.py --minutes 40`; `--minutes 1440` for the full day; `--no-drift`, `--max-loaded` |

Timings on a shared or loaded machine vary by 2–4× between single runs: compare setups within one run (the
scripts interleave them) and prefer `--repeats`.
