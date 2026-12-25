# Experiments

Replays a labelled dataset through Jevstiller with the labels hidden (DESIGN.md §15). Outputs go to
`experiments/results/<run>/` (`results.json`, `report.md`, `curves.png`); Jev answers are cached in
`experiments/cache/<dataset>.jsonl` (`<dataset>-<model>.jsonl` for a model other than `jev-1.13.0`) so a re-run is free.

```bash
bash experiments/reproduce.sh                                                     # one of the benchmark's Banking77 replays, from Jev's recorded answers (shipped, gzipped); no key
JOBS=6 bash experiments/bench.sh --no-record                                      # the five-task benchmark from recorded answers (release assets); no key, a few hours
python3 experiments/run.py --dataset banking77 --teacher jev --encoder base        # the real thing (needs TYPESAFE_API_KEY in .env)
python3 experiments/run.py --dataset banking77 --teacher oracle --encoder base     # dry run: hidden labels as a perfect teacher
python3 experiments/run.py --dataset synthetic --teacher synthetic --encoder hash  # no downloads, no GPU, ~1 min
python3 experiments/jev_profile.py                                                 # live Jev latency + wire fixtures
python3 experiments/jev_profile.py --model jev-1.16.0 --fixtures-only               # another model's answers as extra fixtures (2 requests)
python3 experiments/run.py --dataset banking77 --teacher jev --jev-model jev-1.16.0 --encoder small --backend onnx --max-jev-calls 9000   # another Jev model, cached on its own
python3 experiments/record_answers.py --dataset banking77                          # record Jev's answer for every message into the cache ($0.93)
python3 experiments/record_answers.py --dataset banking77 --jev-model jev-1.16.0     # the same for another model
python3 experiments/confidence_floor.py --dataset banking77                        # a caller's confidence check, with and without Task.confidence_floor (no key)
python3 experiments/version_change.py --old jev-1.14.0 --new jev-1.16.0            # two Jev versions' answers, and students of the old one against the new (no key)
python3 experiments/rare_labels.py                                                 # how many training rows a label needs before it is answered locally (no key)
python3 experiments/shared_warmup.py --control                                     # a shared question warmed up by one caller who steers it (security audit run 5, finding 9; no key, no downloads)
python3 experiments/jev_profile.py --model jev-1.16.0 --no-fixtures --per-level 100  # one Jev version's latency at 1, 8 and 16 callers (1,325 requests, $0.02)
python3 experiments/repeat_answers.py --jev-model jev-1.16.0                         # asks one version the same 300 messages again; run it twice ($0.02 each)
python3 experiments/region_latency.py                                                # how far TypeSafe is from data centres in ten regions, through globalping.io (no key, no cost)
```

`bench.sh` runs, per task, six replays (`run.py --teacher cached`, seeds 0–5), each followed by `target_curve.py`
(coverage at other targets), and `baselines.py` (four threshold rules on identical splits: soft or hard labels × the
bound or a point estimate). `bench.py --write` then rebuilds the tables in docs/benchmarks.md and the README, and the
data of the results chart.

`run.py` runs the loop with the product's defaults. Until 2026-12-22 it used lower thresholds of its own (500 training
and 200 calibration rows, 1,000 new rows to retrain, 300 requests in shadow, 5 rows per class), so a first student
came sooner than in the product. `--early` brings them back; it is what reproduces the results below and those in
docs/benchmarks.md that say so.

More options: `--backend onnx --device cpu` (CPU-only), `--ood-max-ref N` (size of the OOD reference, default 5,000),
`--limit`, `--target`, `--audit`, `--min-*`. Replays train `inline` so results don't depend on thread timing.
All results with their dates are collected in [docs/benchmarks.md](../docs/benchmarks.md).

Arms: `--teacher jev|cached|oracle|synthetic`, `--encoder small|base|large|hash`, `--label-target probs|hard`,
`--target 0.98`, `--rare-classes defer|wait`, `--backend torch|onnx`, `--device cpu|cuda`.

## Images (Jev 1.14): step 1, the labels as the teacher

Can a frozen image encoder plus the same loop answer image questions locally? Three public datasets, each one
repeated question, embedded with three encoders (`image_data.py`, `image_embed.py`; data and embeddings go to
`~/.cache/jevstiller/images/`, outside the repository), then replayed with the dataset's own labels as the teacher.
No Jev call; about 15 minutes on one GPU, most of it embedding.

```bash
python3 experiments/image_data.py fetch food101                                     # also rvl_cdip (4.6 GB), crack
python3 experiments/image_embed.py --dataset food101 --encoder clip-b32              # needs PyTorch; GPU recommended
python3 experiments/run.py --dataset img_food101 --teacher oracle --encoder clip-b32 --early --tag img
python3 experiments/image_bench.py                                                  # the table below
```

Target agreement 98%, 2,000 rows held out, `run.py --early`'s thresholds (2026-10-17):

| Dataset | Encoder | Classes | Stream | Labels before the first student | Coverage (held out) | Agreement (held out) | Student alone | Labels used in all | CPU ms/image |
|---|---|---|---|---|---|---|---|---|---|
| Food-101 (dish in a photo) | clip-b32 | 101 | 23,250 | 1,835 | 60.5% | 99.1% | 85.8% | 12,426 | 59.0 |
| | siglip-b16 | 101 | 23,250 | 1,819 | 64.0% | 99.7% | 93.5% | 11,909 | 173.5 |
| | dinov2-s | 101 | 23,250 | 1,826 | 58.4% | 99.5% | 87.4% | 12,456 | 67.6 |
| RVL-CDIP (document type) | clip-b32 | 16 | 14,000 | 1,936 | 30.8% | 99.3% | 73.5% | 10,683 | 64.5 |
| | siglip-b16 | 16 | 14,000 | 1,963 | 46.9% | 98.4% | 79.8% | 10,219 | 206.0 |
| | dinov2-s | 16 | 14,000 | 1,948 | 18.5% | 99.2% | 68.5% | 11,888 | 70.1 |
| Concrete crack (yes/no) | clip-b32 | 2 | 22,000 | 1,330 | 99.9% | 99.9% | 99.9% | 2,100 | 75.8 |
| | siglip-b16 | 2 | 22,000 | 1,325 | 98.8% | 99.9% | 99.9% | 1,943 | 148.6 |
| | dinov2-s | 2 | 22,000 | 1,328 | 100.0% | 99.9% | 99.9% | 2,047 | 65.4 |

How to read it:
- This is not an upper bound on agreement with Jev. On Banking77 the small text encoder covered 56% against the
  labels and 72% against Jev's answers, which are easier to imitate. It says whether the encoder separates the classes.
- Photos of things (Food-101) land where text intents do: 58–64% local, against 56–71% for Banking77's labels.
  Pages whose type is in their text (RVL-CDIP) need the stronger encoder, and still reach only 31–47%. The crack
  question is easy.
- CPU ms/image is PyTorch at batch 1 with 4 threads, decoding and preprocessing included (transformers' Python
  preprocessing is most of DINOv2's and SigLIP's). Text costs ~10 ms. Batched with 8 threads: CLIP 26–37 ms.
- Coverage levels off well before the end of the stream: Food-101 with SigLIP reached 62% after 6,700 labels,
  RVL-CDIP 47% after 8,000, the crack question 98% after 1,300. That sizes step 2.

## Images: step 2, Jev's answers

The same replays against Jev (`jev-1.14.0`, 2026-10-17), with each question's best encoder from step 1 and 1,000
rows held out. `--teacher jev` asks Jev only about the held-out rows and the rows the loop sends to the teacher, not
the whole dataset; every answer is cached, and `--max-jev-calls` is required. Images are sent at Jev's minimum size
(shorter side 280 px), document pages at theirs (`image_jev.py`).

```bash
python3 experiments/image_jev.py --dataset crack --probe 3                          # 3 images: tokens per image, projected cost
python3 experiments/run.py --dataset img_crack --teacher jev --encoder clip-b32 --eval-size 1000 --limit 3000 --max-jev-calls 4000 --early --tag img
python3 experiments/run.py --dataset img_food101 --teacher jev --encoder siglip-b16 --eval-size 1000 --limit 10000 --max-jev-calls 11000 --early --tag img
python3 experiments/run.py --dataset img_rvl_cdip --teacher jev --encoder siglip-b16 --eval-size 1000 --limit 10000 --max-jev-calls 11000 --early --tag img
```

Without a key: the answers are a release asset. With the datasets and embeddings built as in step 1, the same
commands with `--teacher cached` (and no cap) reproduce the table exactly:

```bash
ANSWERS=https://github.com/tomerglick57/Jevstiller/releases/download/answers-images-2026-10-17
for f in img_crack-jev-1.14.0-s280 img_food101-jev-1.14.0-s280 img_rvl_cdip-jev-1.14.0-snative; do
    curl -fsSL "$ANSWERS/$f.jsonl.gz" | gunzip > "experiments/cache/$f.jsonl"; done
```

| Dataset | Encoder | Jev vs labels | Jev below 0.6 | Held out | Stream | Coverage (held out) | Agreement with Jev (held out) | Jev calls | Tokens | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| Concrete crack | clip-b32 | 96.4% | 9.5% | 1,000 | 3,000 | 91.4% | 99.4% | 2,491 | 1.3M | $0.06 |
| Food-101 | siglip-b16 | 88.6% | 10.0% | 1,000 | 10,000 | 62.5% | 99.0% | 6,443 | 8.8M | $0.37 |
| RVL-CDIP | siglip-b16 | 68.8% | 17.1% | 1,000 | 10,000 | 40.1% | 98.1% | 8,557 | 20.7M | $0.87 |

- The guarantee held on all three: at least 98% agreement with Jev on held-out rows (1,000 rows: about ±0.9 points).
- Jev's answers were not easier to imitate than the labels here, unlike Banking77's. At the same point of the
  stream, Food-101 came out the same (62%), the crack question and RVL-CDIP lower (91% against 98%, 40% against 47%).
  Where Jev is unsure (17% of RVL-CDIP pages below 0.6), less is answered locally, as on the noisy text tasks.
- Jev took 270–320 ms on average per image request (`teacher profile` in each run's report). Tokens per request:
  about 527 for a 280×280 photo with 2 options, 1,336 with Food-101's 101 options, 2,394 for a 755×1,000 page:
  roughly 2,100–2,500 tokens per megapixel of image.
- One run per question: no seeds, no other encoders against Jev (a replay with another encoder asks Jev about the
  rows that one sends to the teacher and the cache doesn't have).

## Images: through the proxy

The product's own path: `jevstiller/encoders/_image.py` (SigLIP in ONNX), the proxy, its settings of the time (a
per-class minimum of 50; the default is 5 since 2026-12-22), and a stand-in Jev that answers each image with Jev
1.14's recorded answer for it (step 2's cache), at Jev's measured 290 ms.

```bash
python3 experiments/image_onnx.py --dataset food101             # the ONNX encoder against the PyTorch one, and CPU cost
python3 experiments/image_proxy_replay.py --dataset food101 --encoder siglip --device cpu --concurrency 3 --min-per-class 50     # and 10
python3 experiments/image_proxy_replay.py --dataset rvl_cdip --encoder auto --concurrency 3 --min-per-class 50      # a GPU: so400m
```

- **The encoder:** ONNX SigLIP matches the PyTorch model step 2 used (cosine 0.99999 on 300 images), so step 2's
  numbers carry over. It costs ~125 ms per image on 4 CPU threads; OpenAI CLIP B/32 40–55 ms. The int8 versions save
  25–35% but drift (cosine 0.97–0.99), so they aren't used.
- **Through the proxy, on CPU** (`siglip`, ONNX; Food-101, 6,444 photos, 2026-10-18):

| `min_samples_per_class` | First local answer | Local share, all | Local share, last 1,000 | Agreement of local answers | Local p50 |
|---|---:|---:|---:|---:|---:|
| 50 (default until 0.6.3) | request 4,438 | 0.9% | 3% | 70% (60 answers) | 100 ms |
| 10 | request 4,117 | 8.4% | 23% | 98.0% | 103 ms |

  Requests Jev answered took ~390 ms: Jev's 290 ms, plus the image's encoding, which is done before forwarding.
  At 50, the first student defers every class with fewer than 50 examples, so on 101 classes it
  answers almost nothing for thousands of requests. The guarantee covers all requests: 18 local disagreements in 6,444
  are 0.3%, inside the 2% budget, even though they are 30% of the few local answers. 425 requests went to Jev
  unrecorded while the image encoder was busy (`overloaded`).
- **Through the proxy, on a GPU** (`images = "auto"`: SigLIP so400m in PyTorch on an RTX 3090, 2026-10-20). The
  encoder matches the comparison's so400m (cosine 0.99999) and takes ~33 ms an image (~21 ms batched, ~2 GB):

| Question | `min_samples_per_class` | First local answer | Local share, all | Local share, last 1,000 | Agreement of local answers | Local p50 |
|---|---|---:|---:|---:|---:|---:|
| 101 dishes (6,444 photos) | 50 (default until 0.6.3) | request 4,390 | 1.0% | 3.6% | 76% (66 answers) | 41 ms |
| 101 dishes | 10 | request 3,764 | 10.9% | 26.6% | 96.2% (705 answers) | 42 ms |
| 16 document types (8,559 pages) | 50 (default until 0.6.3) | request 3,661 | 21.0% | 38.2% | 97.9% (1,795 answers) | 54 ms |
| 16 document types | 10 | request 3,655 | 18.9% | 35.9% | 98.1% (1,621 answers) | 53 ms |

  Requests Jev answered took ~337 ms (~390 on CPU), and only 17–20 per run went to Jev unrecorded as `overloaded`
  (425 on CPU). Agreement over all requests was 99.6–99.8% in every run.
- This run found a bug, now fixed. A task admitted after several requests (the default admission) was admitted as a
  text task, so its engine had the text encoder and every training failed.
- **The per-class minimum, now 5** (2026-12-22). The same images, answers and encoder (so400m, its stored embeddings)
  through the loop with the product's defaults, without the proxy. 1,000 images are held out and the rest streamed;
  means of six seeds:

```bash
python3 experiments/run.py --dataset img_food101 --teacher cached --only-cached --encoder siglip-so400m --eval-size 1000 --seed 0     # --min-per-class 50 for the old default
```

| Question | `min_samples_per_class` | First local answer | Local share, last 1,000 | Held-out coverage | Agreement (lowest) | Local answers that differ |
|---|---|---:|---:|---:|---:|---:|
| 101 dishes (5,444 photos) | 50 | request 3,950 (never in one of six) | 3% | 2.7% | 99.33% (98.60%) | 24.4% |
| 101 dishes | 5 (default) | request 3,520 | 27% | 27.3% | 98.82% (97.90%) | 4.3% |
| 16 document types (7,559 pages) | 50 | request 3,620 | 39% | 40.4% | 99.10% (98.70%) | 2.2% |
| 16 document types | 5 (default) | request 3,620 | 39% | 40.2% | 99.08% (98.70%) | 2.3% |

  At 50 the results match the proxy's above. The minimum was what held 101 classes back; 16 classes reach 50 rows
  each soon enough, so nothing changes there. The lowest agreement, 97.90%, is 21 differing answers in 1,000, against
  a budget of 20.

## Images: which encoder

Eleven image encoders on Jev 1.14's recorded answers, with no Jev call. Only images with a recorded answer are used,
so every encoder sees the same images and the same answers. Those lean towards the harder images, because step 2's
loop answered the easy ones itself and never asked Jev about them. The numbers are therefore lower than step 2's;
the comparison between encoders is what counts. `baselines.py`, 10 fixed splits, Jevstiller's rule (soft labels, the
bound, the OOD gate), 2026-10-18:

```bash
python3 experiments/image_embed.py --dataset food101 --encoder siglip-b16-384 --only-cached jev-1.14.0
python3 experiments/baselines.py --dataset img_food101 --encoder siglip-b16-384 --seeds 10 --test-size 1000
python3 experiments/image_compare.py                                                 # the table
python3 experiments/image_onnx.py --only siglip-b16,clip-b32-openai,siglip-b16-384    # CPU cost
```

| Encoder | Crack or not | 101 dishes | 16 document types | CPU ms/image (ONNX, 4 threads) |
|---|---:|---:|---:|---:|
| CLIP B/32, OpenAI (`clip`) | 78% ± 10 | 30% ± 3 | 20% ± 2 | 41 |
| CLIP B/32, LAION | 86% ± 4 | 31% ± 3 | 20% ± 2 | – |
| DINOv2-small | 87% ± 4 | 29% ± 4 | 12% ± 2 | – |
| DINOv2-base | 85% ± 9 | 34% ± 4 | 15% ± 2 | 163 |
| **SigLIP B/16, 224 px (`siglip`)** | 84% ± 6 | **42% ± 4** | 23% ± 3 | 132 |
| SigLIP 2 B/16, 224 px | 86% ± 5 | 41% ± 4 | 21% ± 3 | 127 |
| SigLIP B/16, 384 px | 85% ± 6 | 41% ± 4 | 36% ± 3 | 535 |
| SigLIP L/16, 256 px | 88% ± 5 | 39% ± 4 | 32% ± 2 | 596 |
| **SigLIP so400m, 384 px** | 88% ± 6 | 35% ± 5 | **47% ± 2** | ~3,600 in PyTorch (no ONNX export); 33 on an RTX 3090 |
| DINOv3 ViT-S/16 † | 88% ± 5 | 29% ± 3 | 14% ± 2 | 45 |
| DINOv3 ViT-B/16 † | 89% ± 4 | 36% ± 5 | 18% ± 2 | 130 |

† DINOv3 is under Meta's DINOv3 License, accepted for this test only (it is accepted by using the weights, even through
the ungated ONNX copies). It isn't one of the product's encoders: it would need the license copy, a "Built with
DINOv3" notice and acceptance of its terms, and it didn't win a scenario.

Coverage is held-out, at 98% agreement, mean ± sd over the splits; the worst split's disagreement stayed within
1.2–2.8%. Read together:
- **A simple visual question** (crack or not): every encoder lands within the noise (78–89%), so the cheapest one
  will do.
- **Photos of things** (dishes): the 224 px SigLIPs are best, and bigger models are not better.
- **Documents:** resolution and size matter most: 23% at 224 px, 36% at 384 px, 47% with so400m. On CPU the 384 px
  model costs 535 ms per image, more than Jev's ~300 ms, so it saves calls but not time; so400m needs a GPU.

## Dry-run results (oracle teacher, Banking77, 77 classes, target agreement 98%)

Upper bound on distillation with a perfect teacher; 11,083 streamed rows, 2,000 held out.

| encoder | held-out coverage | system agreement | student path rows/s (GPU) |
|---|---:|---:|---:|
| small | 56.2% | 99.50% | 1,868 |
| **base** | **70.9%** | 99.55% | 1,950 |
| large | 59.8% | 99.45% | 1,038 |

Jev's published limit is 20 rows/s (1,200/min); on 2026-09-26 our key sustained 190/s without errors (docs/benchmarks.md), so treat the limit as a policy, not a ceiling.

Things these runs found and fixed in the loop (all now in DESIGN.md): shadow candidates starved by the 2% audit
trickle; policies fitted exactly at the budget failing the re-test by construction; training drifting toward the
deferred (hard) slice; a fixed L2 that hid the encoder differences; exact importance weights collapsing the
effective sample size.

The live run against Jev (2026-09-24) is in [docs/benchmarks.md](../docs/benchmarks.md#banking77-against-live-jev) and DESIGN.md §15.5.
