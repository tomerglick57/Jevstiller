# Benchmarks and measurements
<!-- title: Benchmarks: Jevstiller against Jev on five public tasks -->
<!-- description: Coverage, agreement and accuracy on Banking77, CLINC150, AG News and TweetEval, plus latency, load, soak, drift and chaos measurements, each with the command that produced it. -->

Every number quoted in the README, DESIGN.md and DEPLOYMENT_PLAN.md, with the command that produced it. Unless noted, the machine is a 16-vCPU WSL2 VM (Linux 6.6, Python 3.14, numpy with OpenBLAS). Several runs on 2026-09-24 overlapped with unrelated load on the machine (load averages up to 30); those are marked, and comparisons were made under the same conditions or as medians of interleaved repeats.

## Benchmark

<!-- bench:start -->
### Quality: the loop against live Jev's answers

`experiments/bench.sh`: the dataset's labels are hidden, 2,000 rows are held out, and the rest stream through the loop with Jev's recorded answers as the teacher. Every setting is at its default (target agreement 98%, audit rate 2%, bge-small on CPU). Each number is the mean of 6 replays per task, which differ in the random split, the order of the stream and the audit draw. Coverage and agreement are measured at the end of the stream on the held-out rows, against Jev, with the range (lowest and highest replay) or the lowest replay in brackets. Agreement counts every request; "local answers that differ" is the same disagreement as a share of the local answers alone. Accuracy is against the dataset's own labels, for Jev alone and for the system (student where it answers, Jev elsewhere). "First local answer" is the request the student first answered, and "local share" is over the whole stream, that cold start included.

| Task | Stream | Held-out coverage | Agreement with Jev | Local answers that differ | Accuracy: Jev / system | First local answer | Local share | Jev cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Banking77 (77 intents) | 11,083 | **66.4%** (61%–72%) | **99.23%** (98.65%) | 1.2% | 77.8% / 77.9% | 3,500 | 42% | $0.60 |
| CLINC150 (150 intents + other, 12k sample) | 10,000 | **71.9%** (65%–78%) | **98.80%** (97.80%) | 1.7% | 90.7% / 91.0% | 3,500 | 41% | $0.84 |
| AG News (4 sections, 20k sample) | 18,000 | **79.3%** (73%–86%) | **99.34%** (98.30%) | 0.8% | 89.0% / 88.9% | 3,500 | 61% | $0.16 |
| TweetEval sentiment (3) | 57,899 | **20.0%** (12%–25%) | **98.80%** (98.30%) | 6.0% | 66.0% / 66.2% | 3,600 | 18% | $0.78 |
| TweetEval offensive (2) | 12,100 | **25.5%** (20%–29%) | **98.95%** (98.45%) | 4.1% | 73.0% / 73.3% | 3,600 | 15% | $0.19 |

### Threshold rules on the same data

`experiments/baselines.py`: 20 random train / calibration / test splits per task, one head per split, then the confidence threshold is picked on the calibration split by each rule and judged on the test split. Disagreement is the share of *all* test requests the student answered differently from Jev, which is what the 2% budget limits; a violation is a split where it exceeded the budget.

| Task | Rule | Coverage | Disagreement (mean) | Disagreement (worst) | Violations | System accuracy |
|---|---|---:|---:|---:|---:|---:|
| Banking77 (77 intents) | **Jevstiller** (soft labels, bound, OOD gate) | 74.9% | 1.15% | 1.55% | 0/20 | 78.4% |
| Banking77 (77 intents) | hard labels, bound, OOD gate | 71.8% | 1.06% | 1.80% | 0/20 | 78.5% |
| Banking77 (77 intents) | soft labels, point estimate | 79.8% | 1.90% | 2.70% | 9/20 | 78.5% |
| Banking77 (77 intents) | hard labels, point estimate (stuntd's recipe) | 78.2% | 1.81% | 2.65% | 6/20 | 78.6% |
| CLINC150 (150 intents + other, 12k sample) | **Jevstiller** (soft labels, bound, OOD gate) | 78.9% | 1.25% | 1.80% | 0/20 | 91.4% |
| CLINC150 (150 intents + other, 12k sample) | hard labels, bound, OOD gate | 75.6% | 1.26% | 1.70% | 0/20 | 91.6% |
| CLINC150 (150 intents + other, 12k sample) | soft labels, point estimate | 84.3% | 2.09% | 2.85% | 12/20 | 91.3% |
| CLINC150 (150 intents + other, 12k sample) | hard labels, point estimate (stuntd's recipe) | 82.8% | 2.09% | 2.90% | 12/20 | 91.6% |
| AG News (4 sections, 20k sample) | **Jevstiller** (soft labels, bound, OOD gate) | 86.5% | 1.34% | 1.75% | 0/20 | 88.5% |
| AG News (4 sections, 20k sample) | hard labels, bound, OOD gate | 86.1% | 1.35% | 2.00% | 0/20 | 88.6% |
| AG News (4 sections, 20k sample) | soft labels, point estimate | 90.3% | 2.06% | 2.65% | 11/20 | 88.3% |
| AG News (4 sections, 20k sample) | hard labels, point estimate (stuntd's recipe) | 89.9% | 1.96% | 3.05% | 8/20 | 88.5% |
| TweetEval sentiment (3) | **Jevstiller** (soft labels, bound, OOD gate) | 24.0% | 1.46% | 2.10% | 1/20 | 66.1% |
| TweetEval sentiment (3) | hard labels, bound, OOD gate | 24.0% | 1.44% | 1.95% | 0/20 | 66.1% |
| TweetEval sentiment (3) | soft labels, point estimate | 28.2% | 1.99% | 2.60% | 8/20 | 66.2% |
| TweetEval sentiment (3) | hard labels, point estimate (stuntd's recipe) | 27.7% | 1.96% | 2.80% | 7/20 | 66.1% |
| TweetEval offensive (2) | **Jevstiller** (soft labels, bound, OOD gate) | 28.7% | 1.10% | 1.40% | 0/20 | 73.8% |
| TweetEval offensive (2) | hard labels, bound, OOD gate | 28.0% | 1.09% | 1.65% | 0/20 | 73.9% |
| TweetEval offensive (2) | soft labels, point estimate | 36.8% | 1.81% | 2.70% | 6/20 | 74.0% |
| TweetEval offensive (2) | hard labels, point estimate (stuntd's recipe) | 35.7% | 1.83% | 2.55% | 7/20 | 74.0% |

### What the agreement target buys

`experiments/target_curve.py`: at the end of each replay above, the threshold of its production student is picked again at other targets, on the replay's calibration rows, and measured on the 2,000 held-out rows. That is what `jevstiller admin target <task> 0.95` does to a running task. Each cell is held-out coverage at the agreement with Jev actually reached, averaged over the replays; one where no threshold meets the target counts as 0% (–: none does in any replay). The last column is the system's accuracy against the dataset's labels across all targets, next to Jev's.

| Task | target 99% | target 98% | target 97% | target 95% | target 93% | target 90% | Accuracy (Jev / system) |
|---|---:|---:|---:|---:|---:|---:|---|
| Banking77 (77 intents) | 55% @ 99.8% | 67% @ 99.2% | 73% @ 98.6% | 81% @ 97.1% | 86% @ 95.6% | 92% @ 93.3% | 77.8% / 77.8%–78.0% |
| CLINC150 (150 intents + other, 12k sample) | 58% @ 99.6% | 72% @ 98.8% | 77% @ 98.3% | 85% @ 96.8% | 90% @ 95.3% | 95% @ 93.0% | 90.7% / 88.9%–91.0% |
| AG News (4 sections, 20k sample) | 69% @ 99.9% | 79% @ 99.4% | 86% @ 98.6% | 93% @ 97.1% | 96% @ 95.9% | 99% @ 94.4% | 89.0% / 87.7%–89.0% |
| TweetEval sentiment (3) | 9% @ 99.7% | 20% @ 98.9% | 26% @ 98.1% | 34% @ 96.9% | 41% @ 95.5% | 50% @ 93.3% | 66.0% / 66.1%–66.5% |
| TweetEval offensive (2) | 15% @ 99.6% | 26% @ 98.9% | 33% @ 98.3% | 44% @ 96.8% | 51% @ 95.7% | 61% @ 93.2% | 73.0% / 73.0%–74.1% |
<!-- bench:end -->

What the tables say, read together:

- **The bound holds; the point estimate does not.** Over 100 splits across five tasks, Jevstiller's rule exceeded the 2% budget once (TweetEval sentiment, 2.10%); the point-estimate rule, which is what most local-model recipes use, exceeded it on 6 to 12 of 20 splits per task, by up to a full point. The price is four to eight points of coverage. The soft labels buy two to three points of coverage on the many-class tasks and nothing on the easy ones.
- **In the loop, 29 of the 30 replays ended at 98% agreement or more.** The other one, on CLINC150, ended at 97.80%: 44 of the 2,000 held-out answers differed, against a budget of 40. The bound leaves each student a 5% chance of being over budget, and on 2,000 rows a true agreement of exactly 98% gives a result this low about 30% of the time.
- **Agreement counts every request, so the local answers alone differ more often.** By little where most requests are answered locally (0.8–1.7% on the intent and topic tasks), by more where few are: 4–6% of the local answers differ on the two tweet tasks, at 98.8–99.0% agreement. `jevstiller admin status <task>` shows this number for your own question.
- **Coverage tracks Jev's own consistency, not the task's difficulty.** On the two tweet tasks Jev agrees with the dataset's labels only 66% and 73% of the time, so its answers near the class boundaries are noisy, and a student cannot reproduce noise within a 2% budget: it answers the confident fifth to quarter and forwards the rest. The system's accuracy still matches Jev's. The budget is a promise about agreement with Jev, and these tasks show what that costs when Jev itself is unsure.
- **One replay is one draw.** The lowest and the highest of a task's six replays end 9 to 14 points of coverage apart, with few classes as with many. The threshold rests on about 700 calibration rows by then, of which the bound lets 6 disagree, so one more or one fewer moves it. A difference of a few points between two single replays says nothing.
- **The target is a dial, and down to about 95% accuracy does not move with it.** Going from 98% to 95% lifts what the tweet tasks answer locally by about 70% (20% → 34%, 26% → 44%) and the other three from 67–79% to 81–93%; at 90% those answer nearly everything. Down to 95%, the system's accuracy against the datasets' labels is at most 0.4 points below Jev's, because where the student differs from Jev it is about as often right as Jev was. At 90% it is 1.3 points below on AG News and 1.9 on CLINC150. That is a property of these five tasks, not a law: on a task where Jev is much better than the student at the margin, accuracy falls sooner.
- **A label Jev never uses blocked the old default configuration.** CLINC150 has 151 labels and Jev never answered `reminder_update` in 12,000 messages, so `rare_classes = "wait"` waited for it for the whole stream. With `defer` the loop trains on the classes it has and forwards the rest. `defer` is the default since 0.3.4.

### The per-class minimum

With `rare_classes = "defer"` (the default), the student may answer with a class only once it has
`min_samples_per_class` training rows; until then, whatever it would label so goes to Jev. The default is 5. Until 0.6.3
it was 50, and this page didn't show what that cost, because `run.py` replaced it with 5 ([early
thresholds](#early-thresholds-results-before-2026-12-22)). The loop at both, six replays each (seeds 0–5, 2026-12-22;
`run.py --min-per-class 50`), with the columns of the benchmark's table:

| Task | Minimum | First local answer | Local share | Coverage | Agreement (lowest) | Local that differ |
|---|---:|---:|---:|---:|---:|---:|
| Banking77 | 50 | 3,600 | 26% | 65.0% | 99.37% (98.85%) | 1.0% |
| Banking77 | 5 | 3,500 | 42% | 66.4% | 99.23% (98.65%) | 1.2% |
| CLINC150 | 50 | 5,600 | 3% | 21.2% | 98.91% (98.65%) | 5.1% |
| CLINC150 | 5 | 3,500 | 41% | 71.9% | 98.80% (97.80%) | 1.7% |

The tasks with two to four classes don't change: each of their classes has far more than 50 rows when the first student
trains.

`experiments/rare_labels.py` looks at the answers themselves. Ten students per task are each trained like a task's first
one, on 2,000 training and 500 calibration rows; the policy is fitted at four minimums and judged on the rest of the
recorded messages:

| Task | Minimum | Classes it may use | Answered locally | Differing, of all requests | Differing, of local answers |
|---|---:|---:|---:|---:|---:|
| Banking77 | 50 | 2 of 77 | 3.8% | 0.44% | 11.4% |
| Banking77 | 20 | 58 | 53.0% | 0.91% | 1.7% |
| Banking77 | 10 | 74 | 61.1% | 0.95% | 1.6% |
| Banking77 | 5 | 77 | 61.6% | 0.96% | 1.6% |
| CLINC150 | 50 | 1 of 151 | 2.6% | 0.79% | 30.5% |
| CLINC150 | 20 | 9 | 7.7% | 0.93% | 12.0% |
| CLINC150 | 10 | 118 | 50.9% | 0.81% | 1.6% |
| CLINC150 | 5 | 146 | 57.7% | 0.77% | 1.3% |

At 5, the share of local answers that differ from Jev's, by how many training rows the answered class had:

| Task | 5–9 rows | 10–19 | 20–49 | 50 or more |
|---|---:|---:|---:|---:|
| Banking77 | 0.7% (of 535) | 1.2% (of 9,454) | 1.6% (of 52,762) | 2.3% (of 2,474) |
| CLINC150 | 0.7% (of 7,265) | 0.7% (of 41,956) | 2.4% (of 4,283) | 21.2% (of 1,281) |

- **50 held back classes the student had already learned.** At 5, a task's first student answers 16 times as much on
  Banking77 and 22 times on CLINC150, and its local answers differ less often, not more.
- **A class with 5 to 9 training rows is answered as reliably as the others.** The same confidence threshold applies to
  it, so the student gives it only when it is sure.
- **What 50 left was the least reliable part.** The one CLINC150 class with 50 rows is "other", the catch-all for
  messages outside every intent, and that is where the student errs most.
- **The bound holds at any minimum, and for no class on its own.** It counts every request, whatever its class. Raise the
  minimum if a wrong answer on a rare class costs you more than forwarding it. Below 5 wasn't measured.

### Rare classes: defer or wait

`rare_classes` decides whether a task's first student can train while some classes have fewer than
`min_samples_per_class` (5) examples.
- `defer`, the default since 0.3.4, trains as soon as the other thresholds are met and sends the rare classes to Jev.
- `wait` holds the first student back until every class has enough, which is forever if Jev never uses a label (CLINC150
  above).

On Banking77, six replays each with the other settings at their defaults (2026-12-22):

| `rare_classes` | First local answer | Local share of the stream | Held-out coverage at the end | Agreement (lowest replay) |
|---|---|---:|---:|---:|
| `defer` (default) | after 3,500 messages | 42% | 66.4% | 99.23% (98.65%) |
| `wait` | after 3,500 to 4,900 messages | 40% | 65.9% | 99.20% (98.65%) |

In three of the six, every class had its five examples in time and the two replays are the same. In the others, `wait`
started 500 to 1,400 messages later and ended between 4.6 points lower and 2.5 points higher. `run.py --rare-classes wait`, or
`rare_classes = "wait"` in `[engine]`, gives the `wait` row.

Until 2026-12-22 this section had `wait` ending 10 points higher (71.7% against 61.7%). That was one replay of each, at
the [early thresholds](#early-thresholds-results-before-2026-12-22), and an unlucky one for `defer`: there its first six
seeds average 67.2%, and 61.7% is the lowest. The benchmark numbers published before 2026-10-18 were measured with
`wait`.

### Early thresholds: results before 2026-12-22

Until 2026-12-22, `experiments/run.py` replaced the product's training thresholds with lower ones of its own, so its
replays gave their first local answer after about 1,400 requests instead of 3,500. This page and the README called
those results "default settings"; they weren't. `run.py` now runs with the product's defaults, and `--early` brings the
old thresholds back:

| | `run.py --early` | Product defaults |
|---|---:|---:|
| Training rows before the first student (`min_train_samples`) | 500 | 1,000 |
| Training rows a class needs (`min_samples_per_class`) | 5 | 5 (50 until 0.6.3) |
| Calibration rows (`min_calib_samples`) | 200 | 500 |
| New answers before a retrain (`min_new_samples`) | 1,000 | 2,000 |
| Requests in shadow (`shadow_min_samples`) | 300 | 1,000 |

The same answers and seeds at both (`--early` on 2026-12-13, the defaults in the tables above; means of six replays):

| Task | Held-out coverage, early / defaults | Agreement, early / defaults | Local share of the stream, early / defaults |
|---|---:|---:|---:|
| Banking77 | 67.2% / 66.4% | 99.15% / 99.23% | 50% / 42% |
| CLINC150 | 68.8% / 71.9% | 99.33% / 98.80% | 47% / 41% |
| AG News | 77.9% / 79.3% | 99.33% / 99.34% | 68% / 61% |
| TweetEval sentiment | 18.5% / 20.0% | 98.93% / 98.80% | 16% / 18% |
| TweetEval offensive | 23.2% / 25.5% | 99.03% / 98.95% | 17% / 15% |

They end in the same place, within what separates one seed from another. Starting early is worth 2 to 8 points of the
local share on the shorter streams. The tables published before were the early thresholds' seed 0 alone: 61.7%
(Banking77), 65.1% (CLINC150), 74.2% (AG News), 19.3% and 21.3% (TweetEval).

Still measured with the early thresholds, and marked so: "Audited rows in calibration" below, "Banking77 against live
Jev", the 1.14 student under "Jev 1.14", and the replays with an oracle teacher.

### Audited rows in calibration

After a task's first student is promoted, its only new calibration rows are audits, and by default 1 in 5 of them go
to calibration (`calib_fraction`); the rest train. `audit_calib_fraction` sets that share for audited rows alone.
Audits are drawn independently of the request, so any share of them is a valid calibration sample. A larger share
tightens the bound sooner, and leaves fewer unbiased rows to train on.

`experiments/run.py --early --teacher cached --encoder small --seed N --audit-calib-fraction F`
([early thresholds](#early-thresholds-results-before-2026-12-22)) at three shares, seeds 0–11 (0–5 for TweetEval
sentiment, whose stream is 57,899 messages): 162 replays, 2026-12-13. Coverage is the mean at the end on the 2,000 held-out
rows at the default share; the next two columns are the change from it in points, ± one standard error over the
seeds; the last is the change in Jev calls over the whole stream.

| Task | Seeds | Coverage at 0.2 (default) | 0.5 | 1.0 | Jev calls, 0.5 / 1.0 |
|---|---:|---:|---:|---:|---:|
| Banking77 | 12 | 67.4% | +1.3 ± 1.3 | +1.2 ± 1.2 | −0.7% / −2.4% |
| CLINC150 | 12 | 70.6% | +0.7 ± 2.0 | −0.4 ± 1.6 | +4.4% / +4.2% |
| AG News | 12 | 79.5% | +0.0 ± 0.9 | +2.8 ± 1.1 | −1.5% / −5.6% |
| TweetEval sentiment | 6 | 18.5% | +2.6 ± 2.5 | +2.6 ± 2.4 | −2.9% / −3.6% |
| TweetEval offensive | 12 | 22.6% | +1.7 ± 1.2 | +4.8 ± 1.3 | −0.8% / −2.9% |

- Over the 54 seed pairs, 0.5 gains 1.1 ± 0.7 points and 1.0 gains 2.2 ± 0.7 (better in 36 pairs, worse in 18).
- CLINC150 doesn't gain, and makes about 4% more Jev calls: its coverage mid-stream drops from 64% to 58–60%. With
  151 classes, the audited rows seem to matter more for training.
- Agreement on the held-out rows ended below 98% in two runs: 97.80% at 0.5 (Banking77) and 97.85% at 1.0
  (TweetEval sentiment). None at the default share went below 98.00%. On 2,000 rows, a true agreement of exactly
  98% gives a result this low about 30% of the time, so both are within sampling noise.
- The seed matters more than the share: at the default share alone, Banking77 ends between 49.6% and 78.8% over the
  12 seeds.

The default stays at `calib_fraction`. `--embeddings DIR` replays from text embeddings computed once by
`experiments/embed_cache.py`, with the same results.

Counting deferred rows too, each weighed by its chance of reaching Jev (issue 61), was measured first and not
adopted. `experiments/ipw_calibration.py` holds a production student and a candidate fixed and redraws only the
calibration rows: 5 model draws × 200 calibration draws per task. With an exact bound per routing stratum, it
covered 7–13 points less than today's rule 2,000 requests after promotion, 1–2 points less at 10,000, and the same
at 50,000. Most of a candidate's errors fall where production already answers locally, and only audits label that
region. Even knowing the deferred rows' error rate exactly would add only 1–4 points over sending every audit to
calibration.

### A caller's confidence check (`confidence_floor`, 2026-09-27)

`experiments/confidence_floor.py --dataset <task>` uses the splits and head of the threshold-rule table: 5 splits per task, bge-small, target 98%. A caller checks each answer's `confidence` against a cut-off and treats answers below it as unsure. The routing policy is fitted twice on the same calibration rows:
- **Today:** only a different label counts as disagreeing.
- **With the floor set to the cut-off** (`Task.confidence_floor`): a row also counts as disagreeing when Jev's own confidence was below it.

The columns:
- **Flags lost:** of the requests Jev would have flagged, the share that got a local answer at or above the cut-off.
- **Flags added:** local answers below the cut-off where Jev was sure, as a share of all requests.
- **Outcome changed:** a different label or the other side of the cut-off, as a share of all requests. **Over 2%** counts the splits where it broke the budget.

Each cell is today → with the floor. (This run encoded on a GPU through PyTorch. ONNX on CPU gives the same embeddings to 1e-6 cosine, and training is the library's numpy code either way.)

**Cut-off 0.6** (Jev's own suggestion for review):

| Task | Jev flags | Coverage | Flags lost | Outcome changed | Over 2% |
|---|---:|---:|---:|---:|---:|
| Banking77 | 11.5% | 74.7% → 68.1% | 15.5% → 7.7% | 2.32% → 1.22% | 3/5 → 0/5 |
| CLINC150 | 5.9% | 78.6% → 74.8% | 19.0% → 12.6% | 2.01% → 1.29% | 2/5 → 0/5 |
| AG News | 5.0% | 86.7% → 81.9% | 36.8% → 21.2% | 2.54% → 1.43% | 5/5 → 0/5 |
| TweetEval sentiment | 25.1% | 24.1% → 16.9% | 8.2% → 4.8% | 2.75% → 1.59% | 5/5 → 0/5 |
| TweetEval offensive | 26.7% | 27.8% → 16.1% | 8.6% → 2.9% | 2.67% → 0.90% | 5/5 → 0/5 |

**Cut-off 0.8:**

| Task | Jev flags | Coverage | Flags lost | Flags added | Outcome changed | Over 2% |
|---|---:|---:|---:|---:|---:|---:|
| Banking77 | 24.0% | 74.7% → 56.0% | 16.3% → 4.9% | 3.3% → 0 | 7.65% → 1.24% | 5/5 → 0/5 |
| CLINC150 | 13.4% | 78.6% → 67.1% | 17.8% → 9.1% | 2.7% → 0 | 5.72% → 1.29% | 5/5 → 0/5 |
| AG News | 9.9% | 86.7% → 76.6% | 31.2% → 14.1% | 1.8% → 0 | 5.30% → 1.42% | 5/5 → 0/5 |
| TweetEval sentiment | 40.4% | 24.1% → 13.0% | 7.2% → 3.3% | 2.3% → 0 | 5.85% → 1.48% | 5/5 → 0/5 |
| TweetEval offensive | 39.0% | 27.8% → 13.0% | 8.0% → 2.6% | 2.7% → 0 | 6.11% → 1.05% | 5/5 → 0/5 |

- **Without a floor, the label bound holds and the check doesn't.** The label disagreement stayed within 2% in every split (worst 1.75%). But the student answers only when confident: no local answer reported less than 0.70, and on the same request its confidence was below Jev's 80–90% of the time. At 0.6, flags are lost. At 0.8, flags are also added on messages Jev was sure about. Counting both, the caller's outcome broke the budget in 20 of 25 splits at 0.6 and in all 25 at 0.8.
- **With the floor, the budget covers the check:** 0 of 50 splits over.
- **The price is coverage:** 4–12 points at 0.6 and 10–19 at 0.8, most on the tweet tasks, where Jev itself is unsure about a quarter to two fifths of messages.
- **Some flags are still lost** (3–21%). The budget is shared between wrong labels and lost flags, and it counts all requests, so on a task where Jev flags 5%, a fifth of the flags fits in 1%.

### Yes/no questions (`noul`), 2026-10-05

Jev's `noul` answers were recorded for four yes/no questions over the datasets above (`experiments/record_noul.py`, 67,128 calls, $0.91): "Is this news article about sports?" (AG News, 25% yes), "Is the customer reporting a lost or stolen card?" (Banking77, 0.9% yes), "Is the overall sentiment of this tweet negative?" (19% yes) and "Is this tweet offensive?" (33% yes).

**Through the loop** (`experiments/noul_replay.py`, run again 2026-12-22 with today's defaults): each question's stream replayed through `Jevstiller` as a proxy task would see it (bootstrap, training, shadow, promotion, a 2% audit), default settings, bge-small on CPU, target 98%, with the recorded answers as the teacher. 2,000 rows are held out and scored at the end against Jev's side of the cut-off.

| Question | Cut-offs | Stream | Held-out coverage | Agreement with Jev's outcome | Local answers that differ | First local answer | Local share of the stream | Audit agreement | Accuracy: Jev / system |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sports article? | 0.5 | 18,000 | **98.2%** | **99.70%** | 0.3% | request 3,450 | 77.9% | 99.6% (n = 273) | 98.7% / 98.6% |
| Lost or stolen card? | 0.5 | 11,083 | **97.5%** | **99.75%** | 0.3% | request 3,550 | 65.2% | 100% (n = 129) | 99.1% / 99.3% |
| Negative tweet? | 0.5 | 17,998 | **35.9%** | **98.75%** | 3.5% | request 3,450 | 26.0% | 100% (n = 144) | 81.2% / 81.7% |
| Offensive tweet? | 0.5 | 12,047 | **22.0%** | **99.45%** | 2.5% | request 3,550 | 14.5% | 99.3% (n = 277) | 73.2% / 73.3% |
| Negative tweet? | 0.4, 0.6 (unsure band) | 17,998 | **25.5%** | **99.00%** | 3.9% | request 3,450 | 16.6% | 100% (n = 77) | – |

Every run met the 98% target on the held-out rows. Yes is rare in the card question: 33 of the 2,550 answers its first student trained and calibrated on. That is enough for the [per-class minimum](#the-per-class-minimum) of 5. At 50, until 0.6.3, that student had to leave yes to Jev, and the run ended about the same (98.0% at 99.40%). "Local share of the stream" includes the cold start, about 3,500 requests with the default thresholds.

**Against live Jev** (2026-10-05, this code as `jevstiller serve`, the unmodified SDK, 8 threads): 6,000 Banking77 messages with one `noul` question ("Is the customer asking about a card?"). The task was admitted after 50 requests, its first student was promoted near request 3,900, and 1,540 of the last 3,000 requests were answered locally (71% of the last 500) as `{"type": "noul", "noul": 0.9463}`. Audit: 48 of 48 on Jev's side of 0.5. No errors; $0.056 of Jev calls.

**What a two-class head can promise** (`experiments/noul_curve.py`): ten random train / calibration / test splits per question, bge-small, target 98%. The head is trained on Jev's probability; the threshold is picked on the calibration split by the loop's rule, with "agrees" defined by the contract in the column, and judged on 2,000 test rows. Each cell is the share of test requests answered locally.

| Question | Head vs Jev (mean abs. difference) | Same side of 0.5 | Same side of 0.8 | Unsure band 0.4–0.6 | Within ±0.1 | Within ±0.05 |
|---|---:|---:|---:|---:|---:|---:|
| Sports article? | 0.019 | 98.7% | 98.6% | 98.6% | 96.4% | 92.8% |
| Lost or stolen card? | 0.019 | 99.1% | 99.1% | 99.1% | 95.6% | 85.7% |
| Negative tweet? | 0.149 | 41.5% | 58.7% | 34.0% | 18.2% | 11.3% |
| Offensive tweet? | 0.166 | 30.6% | 43.9% | 22.7% | 11.6% | 5.8% |

- **The bound holds as it does for `choice`:** over the 320 runs behind this table (four questions, eight contracts, ten splits) the 2% budget was exceeded 4 times, by at most 0.2 points, inside the 5% the bound allows.
- **Coverage follows Jev's decisiveness.** Where Jev's probability is almost always near 0 or 1, the head reproduces it to within 0.02 and nearly everything is answered locally under every contract, the tolerance ones included. On the tweet questions Jev itself is unsure (its yes/no matches the dataset's labels 73–82% of the time), the head is off by about 0.15, and only the confident third is answered.
- **Accuracy against the datasets' labels is Jev's:** 98.6% / 98.4% (Jev / head, sports), 99.3% / 99.4% (card), 81.5% / 81.9% (negative), 72.9% / 71.8% (offensive), at a cut-off of 0.5 and before any routing.
- **The cut-off and band columns are what 0.5 ships** (`noul_cutoffs`). The tolerance columns are measured for the planned extension, not a setting yet.

## Measurements behind the design decisions

The sections below are the engineering log: one measurement per decision, with the command that produced it.

## Live Jev (2026-09-24)

`python experiments/jev_profile.py` → `experiments/results/jev-profile.json`, `tests/fixtures/jev/*.json`

| Concurrency | Requests | p50 | p90 | p99 | Throughput | Errors |
|---|---|---|---|---|---|---|
| 1 | 30 | 299 ms | 353 ms | 764 ms | 3.2 req/s | none |
| 8 | 120 | 288 ms | 330 ms | 793 ms | 24 req/s | none |
| 16 | 240 | 286 ms | 330 ms | 756 ms | 50 req/s | none |

A 5-class question with a one-sentence message used 400 input tokens (instructions and criteria included). The first request of a session took 830 ms.

### How far away is Jev (December 2026)

**From our test machine, Jev answers a short question in ~190 ms at the median, and ~155 ms of that is the network.**
A request to the same API that runs no model takes that long by itself ("No model" below), so Jev itself adds only
~35 ms. The median is 184–192 ms in every cell below: 1.14 and 1.16 take the same time, and so do 1, 8 and 16 concurrent
callers. In September the same question took ~290 ms (the table above). That run didn't time the network on its own, so we
can't say which part got faster. A longer question takes little more: with Banking77's 77 options (1,700 tokens) the
median was 198–199 ms (`repeat_answers.py`, [below](#jev-116)).

`python experiments/jev_profile.py --model jev-1.16.0 --no-fixtures --per-level 100`, and the same for `jev-1.14.0`:
1,300 questions of 400 input tokens per row, on connections that were already open. All were answered, none with a 429.
The last three columns are p50/mean/p99, in ms.

| Run (UTC) | Version | No model | 1 caller | 8 callers | 16 callers |
|---|---|---:|---:|---:|---:|
| 24 Dec 22:44 | 1.14 | 153 | 186/190/391 | 187/190/239 | 184/186/286 |
| 24 Dec 22:44 | 1.16 | 153 | 188/191/227 | 188/191/270 | 187/191/261 |
| 25 Dec 04:58 | 1.14 | 155 | 189/194/460 | 190/192/255 | 190/195/274 |
| 25 Dec 04:58 | 1.16 | 156 | 189/190/250 | 186/186/241 | 188/190/236 |
| 25 Dec 11:09 | 1.14 | 154 | 192/196/288 | 185/187/259 | 186/187/232 |
| 25 Dec 11:10 | 1.16 | 154 | 189/193/396 | 190/194/252 | 189/193/252 |

The p99 says less: with 1 caller it is the slowest of 100 requests, and our machine was busy with other work in the first
two runs.

**From anywhere else, the distance to TypeSafe decides.** `python experiments/region_latency.py` times a request that runs
no model from 18 data-centre machines per region, through [Globalping](https://globalping.io): three passes, 24 and
25 December 2026. The last column adds the 35 ms of Jev itself. **It is an estimate, not a measured answer.** It
assumes that Jev runs where that request was answered, and TypeSafe
[picks the region](https://docs.typesafe.ai/api/regional-endpoints) from the caller's location and its current load.

| Calling from | Network, median (middle 80% of probes) | Estimated Jev answer |
|---|---:|---:|
| US east | 23 ms (13–51) | ~60 ms |
| US central | 59 ms (35–89) | ~95 ms |
| US west | 24 ms (16–44) | ~60 ms |
| Germany | 106 ms (101–113) | ~140 ms |
| United Kingdom | 96 ms (89–111) | ~130 ms |
| India | 240 ms (224–280) | ~275 ms |
| Singapore | 188 ms (173–213) | ~225 ms |
| Japan | 105 ms (102–115) | ~140 ms |
| Australia | 158 ms (155–173) | ~195 ms |
| Brazil | 136 ms (129–160) | ~170 ms |

To time the network from where you are (no key needed):

```bash
curl -s -o /dev/null -o /dev/null -w '%{time_total} s\n' https://api.typesafe.ai/v1/models https://api.typesafe.ai/v1/models
```

The second time is the one that counts; the first includes opening the connection. For a short question, Jev itself adds
~35 ms to it.

### Banking77 against live Jev

`python experiments/run.py --dataset banking77 --teacher jev --encoder small --backend onnx --device cpu --early --rare-classes wait --tag live-bound`

Jev answers recorded 2026-09-24 (`jev-latest` → `jev-1.13.0`). Replayed 2026-09-25 with the corrected calibration (joint-loss bound, fixed-sequence testing; DESIGN §7.6). The first run, with the flawed rule, got 70.6% coverage at 99.40% agreement, so the correction cost nothing here. bge-small (ONNX, CPU), target agreement 98%, audit rate 2%, `rare_classes = "wait"` (the default then), and [early thresholds](#early-thresholds-results-before-2026-12-22), so it starts sooner than a live service does. 11,083 replayed messages, with 2,000 held out and labelled by Jev for evaluation. All Jev answers are cached in `experiments/cache/banking77.jsonl`, so re-runs are free; the cache ships with the repository (gzipped, completed for all 13,083 messages with `experiments/record_answers.py` on 2026-09-26), and `bash experiments/reproduce.sh` replays it without an API key.

| Measure | Result |
|---|---|
| Held-out: share answered by the student (coverage) | **70.7%** |
| Held-out: system agreement with Jev | **99.45%** (target 98%); selective disagreement 0.78% |
| Live stream: audit-channel agreement | 99.51%, 95% interval [98.48%, 99.91%] (n = 412) → OK |
| Live stream: student share | 0% for the first 1,000 messages, 45% at 3,000, 60% at 5,000, ~67% from 10,000 on (50.8% cumulative) |
| Jev calls | 5,454 for 11,083 messages (5,629 avoided) |
| Cost | $0.38 for the stream; Jev billed ~1,700 input tokens per call (77 class descriptions) |
| Accuracy against the dataset's true labels | Jev 78.5%; the Jevstiller system 78.5% |
| Jev's own confidence | median 0.98; 11.8% of messages below 0.6 |
| Jev latency | 291 ms mean |
| Student path throughput (held-out, CPU) | 129 rows/s, encoder-bound at 7 ms/text on this machine (Jev's published limit: 20 rows/s; measured 190/s, see below) |
| Wall-clock for the whole replay | 11 min |

**Reproduction (2026-12-22).** `bash experiments/reproduce.sh` replays the shipped answers with `--teacher cached` and the defaults, as the benchmark's seed 0 does, and gives the same: held-out coverage **62.9%**, system agreement **99.65%**, accuracy against the dataset's labels 78.8% (Jev: 78.5%), 8,729 cache hits and no misses. The replay is deterministic since the train/calibration split is seeded from the config (before, from the store's file path). With `--early` it gives 61.7% at 99.40%, the numbers published from 2026-10-18 to 2026-12-22 (then, a fresh environment built from `uv.lock` gave the same). On 2026-09-26 it gave 71.9% at 99.50%, with `rare_classes = "wait"`, the default until 0.3.4 (see "Rare classes: defer or wait"). Four earlier replays of the same stream with different splits, also with `wait`, gave 66.8–70.7% coverage at 99.45–99.65% agreement: the split moves coverage by a few points, and agreement stays inside the contract every time.

With a live teacher, coverage came out higher than with the "oracle" labels and the same encoder (65.7%). A plausible explanation, not tested: a model's labels are more consistent with the surface of the text than human labels, so they're easier to reproduce.

### Jev alone, under load (2026-09-26)

`examples/race.py` lanes straight to `api.typesafe.ai`, one key, the 6-class routing question, real Banking77 messages. The published limit was 1,200 requests/minute at the time (TypeSafe's models page said 80 requests/s and 100,000 tokens/s in early October 2026; since mid-October it publishes no figures and points to the per-organization developer console); none of these runs saw a 429.

| Callers | Duration | Answered | Rate | p50 | p99 |
|---|---|---|---|---|---|
| 16 | 60 s | 3,169 | 53/s | 296 ms | 421 ms |
| 64 | 20 s | 3,894 | 195/s | 303 ms | 1,187 ms |
| 64 | 60 s | 11,372 | 190/s | 300–336 ms | 430–607 ms (1,833 ms in the first 10 s) |

Jev's latency is flat in concurrency: the argument for a local model is the ~300 ms per answer and the dependency, not the request rate. TypeSafe says its limits adjust dynamically, so another key or another day may see the published limit enforced.

### The sequential race (2026-09-26)

![200 decisions one at a time: Jev direct finishes in 60.2 s, through Jevstiller in 24.7 s](media/race.gif)

`python examples/race.py run --steps 200` then `replay`. A chain of dependent decisions (an agent loop, a game, classify-then-act) waits for each answer before the next request, so per-answer latency is the whole story, and Jev's does not change with load. The same 200 Banking77 messages and the same 6-class routing question go once to Jev directly and once through a `jevstiller serve` container whose student was trained by the 5,000-message pass of `examples/proxy_demo.py`; the two lanes run one after the other (they share one key and one machine) and the replay draws their recorded timelines on one clock, sped up 3×.

| Lane | 200 decisions | p50 per answer | Answered locally |
|---|---:|---:|---:|
| Jev direct | 60.2 s | 296 ms | – |
| via Jevstiller | **24.7 s** | 16 ms (local answers 14.5 ms, forwarded 313 ms) | 133 of 200 |

2.4× end to end. The 67 forwarded decisions cost 21 of the 24.7 seconds: with a 33% forwarded share the chain cannot get much past 3× no matter how fast the local path is, so the number to push is coverage, not encoder speed. The 20× only shows per local answer. One local answer took 1.8 s (a training pass on the CPU encoder); the rest were under 60 ms.

Re-run on 2026-09-28 against the published 0.4.0 image, same script, same machine: Jev direct 65.7 s (p50 321 ms that day), via Jevstiller **16.9 s** with 157 of 200 answered locally at a 10.7 ms median, 0 errors; the warm-up pass ended at 70% local over its last 500 requests, p50 16 ms.

The task's audit at the end of the session, after 15,000 requests and four student versions: agreement with Jev 97.5% on 161 audited requests, 95% interval [94.4%, 99.1%], against a 98% target. Inconclusive, not broken: the interval straddles the target, so the proxy keeps forwarding what the student is unsure about and keeps auditing. The race above was served by the first two versions, whose audits stood at 100% on 100 and 22 samples.

### Through the proxy, cold start (P6.7)

`python experiments/live_proxy.py --requests 4000 --concurrency 8` → `experiments/results/live-proxy.json`

2026-09-24. A real `jevstiller serve` process (bge-small, `admit_after = 50`, defaults otherwise) in front of the real Jev. The unmodified `typesafe-sdk` sends 4,000 Banking77 messages with one 6-class routing question (cards / transfers / cash / account / fees / other), from 8 threads.

| Measure | Result |
|---|---|
| Errors seen by the SDK | none |
| First local answer | request 3,697: admission (50), then 2,098 train + 503 calibration rows, then 1,010 shadow rows |
| Local share, last 500 requests | 50.4% (the run ended just after the promotion) |
| Promotion | `student:v1`: pooled coverage 83.4%, disagreement upper bound 2.01% against a 2% budget |
| Latency, local answers | p50 15.1 ms, p90 21.5 ms, p99 28.1 ms (n = 252; bge-small on CPU) |
| Latency, forwarded | p50 292 ms, p90 324 ms, p99 393 ms (Jev's own latency plus ~3 ms) |
| Jev cost | $0.067 for 3,698 calls; the task's lineage is `jev:jev-1.13.0` |
| Wall-clock | 140 s |

The engine recorded one teacher answer it could not use (`teacher_errors: 1`), which the SDK still received from Jev unchanged.

## Jev 1.14

Measured on 2026-10-17 against `jev-1.14.0`, released on 2026-10-14 as `jev-preview`. `jev-latest` moved to it later
that month. "Jev 1.16" below has the same measurements on every message, and replays with the default settings.

- **Wire format: unchanged.** A choice answer, and a request mixing choice, yes/no and score questions, come back
  with the same fields, types and headers as 1.13's (`tests/fixtures/jev/*_jev-1.14.0.json`, replayed through the
  proxy by every test run).
- **Same answers? On 95.0% of messages.** On Banking77's 2,000 held-out messages, 1.14 gave the same label as 1.13's
  recorded answers for 95.0%. The two are about as accurate against the dataset's labels (78.8% and 78.5%), and as
  often unsure (below 0.6 on 12.2% and 11.8%). The changes are where Jev is unsure: where either answer was below 0.6
  (16% of messages), they agreed on 69%. Where both were at least 0.9 sure (62% of messages), they agreed on every one.
- **A 1.13 student would usually still have met the target on 1.14.** The student forwards most of the messages Jev is unsure
  about, and those are where the versions differ. `python experiments/version_change.py` (2026-12-22) trains 10
  students on 1.13's answers with the default settings (4,000 rows to train, 1,000 to calibrate), leaves them as they
  are, and compares them with both versions on the 2,000 held-out messages. They answered 68.3% of messages, and gave
  another answer than 1.14 on **1.0%** of all of them (at most 1.85%; the budget is 2%), against 0.8% for 1.13 itself.
  On what they answered, the two versions agree on 99.0%. On the larger test under "Jev 1.16", one of the ten was over
  the budget, by a single message. Until 0.6.3 this page said such a student would miss on about 5% of requests; that
  is how often the two versions of Jev differ, not the student.
- **The default still starts over.** One task and one release don't say what the next one changes, and nothing has
  checked the student against the new version when it arrives. `teacher_change = "fallback"` sends everything to Jev
  until a student of the new version passes shadow: at least about 3,500 requests per task with the default settings
  ([compatibility](compatibility.md)). `"audit"` keeps the old student answering, with more audits, meanwhile.
- **A 1.14 student.** A Banking77 replay live against 1.14 (`run.py --teacher jev --jev-model jev-1.14.0 --encoder
  small --backend onnx --early`), next to the same replay of 1.13's recorded answers, both with
  [early thresholds](#early-thresholds-results-before-2026-12-22):

| Answers from | First student after | Coverage (held out) | Agreement (held out) | Jev latency (mean) |
|---|---|---|---|---|
| `jev-1.13.0` (recorded 2026-09-26) | 2,000 requests | 61.7% | 99.40% | – |
| `jev-1.14.0` (live, 2026-10-17) | 2,000 requests | 54.9% | 99.75% | 262 ms |

One run each. The 1.14 student covered 60.9% at 5,000 messages and 54.9% at the end of the stream, after retrains;
coverage moves by several points between retrains and splits (see "Banking77 against live Jev"). 8,085 Jev answers,
13.7M tokens (1,697 per request, as with 1.13), $0.58. The answers are a release asset
([answers-2026-10-17](https://github.com/tomerglick57/Jevstiller/releases/tag/answers-2026-10-17)): unpacked into
`experiments/cache/`, the same command with `--teacher cached` reproduces the 1.14 row exactly, without a key.

## Jev 1.16

Measured on 2026-12-24 against `jev-1.16.0`, released on 2026-12-16 behind `jev-preview`. `jev-latest` was `jev-1.14.0`.

- **Wire format: unchanged.** The two requests recorded for 1.13 and 1.14 get a response with the same status, fields,
  types and header names from 1.16. Every test run compares the recorded responses
  (`tests/fixtures/jev/*_jev-1.16.0.json`) and replays them through the proxy. Live, through `jevstiller serve` and the
  unmodified SDK, 1.16 also answered a compressed long text, a question about an image and a `box` question.
- **Same answers? On about 91% of messages,** against 1.14 and against 1.13 alike. That is about twice the change from
  1.13 to 1.14, and it isn't only where Jev was unsure: of the messages 1.14 was at least 0.6 sure about, 1.16 answers
  3.6% differently. From 1.13 to 1.14 that was 1.0%.
- **Slightly closer to the dataset's labels.** 1.16 gives the dataset's label to 79.2% of the 13,083 messages, 1.14 to
  78.3% and 1.13 to 78.0%. Of the 1,114 answers that changed from 1.14, 416 have it now and 301 had it before. It is also
  less often unsure: below 0.6 on 10.1% of messages, against 13.0% for 1.14 and 11.6% for 1.13.
- **An old student can miss the target on 1.16.** Ten students of 1.14, trained with the default settings (4,000 rows to
  train, 1,000 to calibrate) and left as they are, gave another answer than 1.16 on 1.55% of the 8,083 messages they
  hadn't learned from, against 1.00% for 1.14 itself. That is inside the 2% budget on average, but two of the ten were
  over it, at 2.34% and 2.42%. From 1.13 to 1.14 the change cost less: 1.13%, against 0.98% for 1.13 itself, and one
  student of ten was over, by a single message. (On the 2,000 held-out messages alone, as under "Jev 1.14": 1.0% from
  1.13 to 1.14, none over, and 1.6% from 1.14 to 1.16, one over, at 2.40%.)
- **That is what the default is for.** `teacher_change = "fallback"` sends everything to Jev when the version changes, until
  a student of the new version has passed shadow. `"audit"` keeps the old student answering meanwhile, even one that
  misses the target. Callers who ask for a version by name see neither
  ([pin a Jev version](compatibility.md#pin-a-jev-version)).

`python experiments/version_change.py --old <older> --new <newer>`:

| Older → newer version | 1.13 → 1.14 | 1.14 → 1.16 | 1.13 → 1.16 |
|---|---:|---:|---:|
| Same label, on the 2,000 held-out messages | 95.0% | 91.0% | 91.0% |
| Same label, on all 13,083 messages | 95.4% | 91.5% | 90.8% |
| … where either version is below 0.6 sure | 72.3% | 59.7% | 54.9% |
| … where the older version is at least 0.6 sure | 99.0% | 96.4% | 95.9% |
| … where both are at least 0.9 sure (61–63% of messages) | all | all | all but one |
| Ten students of the older version, on 8,083 messages: answered locally | 68.0% | 67.7% | 68.0% |
| … another answer than the older version, mean (highest) | 0.98% (1.56%) | 1.00% (1.67%) | 0.98% (1.56%) |
| … another answer than the newer version, mean (highest) | 1.13% (2.00%) | 1.55% (2.42%) | 1.50% (2.34%) |
| … over the 2% budget on the newer version | 1 of 10, by one message | 2 of 10 | 2 of 10 |

**A 1.16 student** does as well as one of 1.13 or 1.14. Six replays each with the default settings, on the seeds of the
[benchmark](#benchmark) (`run.py --dataset banking77 --teacher cached --jev-model jev-1.16.0 --encoder small --seed 0
--tag jev-1.16.0-s0` and so on to 5, then `bench.py --tag jev-1.16.0`):

| Answers from | Held-out coverage | Agreement with Jev | Local answers that differ | Accuracy: Jev / system | First local answer | Local share |
|---|---:|---:|---:|---:|---:|---:|
| `jev-1.13.0` (the benchmark) | 66.4% (61%–72%) | 99.23% (98.65%) | 1.2% | 77.8% / 77.9% | 3,500 | 42% |
| `jev-1.14.0` | 66.4% (63%–72%) | 99.21% (98.60%) | 1.2% | 78.1% / 78.3% | 3,500 | 42% |
| `jev-1.16.0` | 68.7% (60%–73%) | 99.22% (98.95%) | 1.1% | 78.8% / 79.0% | 3,500 | 43% |

The two points between 1.16 and the others are within what separates one seed from another: from 1.14 to 1.16, the same
seed moved by −5 to +7 points.

**The answers.** `python experiments/record_answers.py --dataset banking77 --jev-model jev-1.16.0` asked 1.16 about every
message: 13,083 requests, 22.2M input tokens (1,696 each, as with 1.13 and 1.14), $0.47 at December 2026's half price and
$0.93 at the list price. With `--jev-model jev-1.14.0` it completed the 1.14 answers of 2026-10-17, which covered only
the 8,085 messages that replay had asked about. Each version was asked once per message, so an answer that Jev would
change from one call to the next counts as a change of version here. That part is small: asked 300 of the messages again,
twice, 1.16 gave another label on 2 to 6 of them (1–2%) from one round to another, and on none where both answers were at
least 0.6 sure (`python experiments/repeat_answers.py --jev-model jev-1.16.0`, 2026-12-24 and 25).

Both sets are a release asset
([answers-2026-12-24](https://github.com/tomerglick57/Jevstiller/releases/tag/answers-2026-12-24)). Unpacked into
`experiments/cache/`, next to 1.13's, which ship with the repository, they reproduce this section without a key.

**Latency:** 205 ms per answer on average with 1.16 and 196 ms with 1.14, on the same evening with 8 requests at a time,
so 1.16 isn't faster. In October 1.14 took 262 ms. [How far away is Jev](#how-far-away-is-jev-december-2026) times both
versions at three moments, and shows how much of it is the network.

## Replays with a perfect ("oracle") teacher

Upper bounds on distillation (the hidden labels play the teacher). `python experiments/run.py --dataset <d> --teacher oracle --encoder <tier> --early` ([early thresholds](#early-thresholds-results-before-2026-12-22)). Measured before the 2026-09-25 calibration correction. On the live Banking77 replay the correction changed coverage by +0.1 points, so these should be close, but they have not been re-run.

| Dataset | Encoder | Held-out coverage | System agreement | Notes |
|---|---|---|---|---|
| Banking77 (77 classes) | base (GPU) | 70.9% | 99.55% | 2026-09-21, RTX 3090 |
| Banking77 | small | 56.2% | 99.50% | 2026-09-21 |
| Banking77 | large | 59.8% | 99.45% | 2026-09-21 |
| Banking77 | small, CPU ONNX, `ood_max_ref` 50,000 / 5,000 / 1,000 | 65.7% / 65.7% / 65.5% | 98.95% (all) | 2026-09-24; the 50k run keeps every row |
| CLINC150 (151 classes) | small, CPU ONNX, `ood_max_ref` 50,000 / 5,000 | 82.8% / 83.7% | 99.35% / 99.30% | 2026-09-24 |

The small-encoder Banking77 numbers differ between the two dates (56.2% vs 65.7%) because the 2026-09-24 runs use the later loop, with the OOD gate and policy changes of Phase 1–2. The `ood_max_ref` comparison holds everything else fixed.

## Engine concurrency (P1.1)

`python benchmarks/concurrency.py` — 32 callers, one task, a fake teacher that sleeps 50 ms per call.

| | Throughput | p50 | p99 |
|---|---|---|---|
| 0.1.0 (one lock around everything) | 19 req/s | 1,712 ms | 1,730 ms |
| after P1.1 + write-behind store | ~500 req/s | 53 ms | 89–113 ms |

With an instant teacher and 8 callers (Python-bound path): 216 → ~1,900 req/s after the write-behind store, and ~1,750 with background maintenance paced at 1 s (it was 431 unpaced).

## Training vs serving (P1.3)

`python benchmarks/concurrency.py --during-training --rows 15000 --repeats 3` — serving p99 on one task (8 callers) while 5 other tasks train. Median of 3 interleaved runs, 2026-09-24.

| Where the fit runs | p99 slowdown (runs) | 5 fits took |
|---|---|---|
| `train_pool(2)`: 2 low-priority workers, 2 BLAS threads each | ×1.12 (1.01 / 1.34 / 1.12) | ~28 s |
| threads in the serving process, 2 BLAS threads | ×1.11 | ~71 s |
| 5 low-priority workers, 2 BLAS threads | ×2.79 | ~26 s |
| 5 workers, 2 BLAS threads | ×2.93 | ~26 s |
| 5 workers, BLAS uncapped | ×12.1 | ~44 s |

Single runs on this machine varied by 2–4× (other load), hence the medians.

## Training on one CPU (January 2027)

`python benchmarks/training.py` trains in a low-priority worker process, as the server does, and then once more while one request is answered every 20 ms. Medians of 3 runs, before and after alternating (1 run with 10,000 rows), on GitHub's 4-CPU runners on 2027-01-02: x86-64 (AMD EPYC or Intel Xeon) and ARM64 (Neoverse N2 or V3), Python 3.12. Before and after always ran on the same machine; other rows and columns may come from another one. Before is 0.9.2, where a training got two BLAS threads (`train_threads`) on any machine. Now it gets at most one per CPU.

Seconds per training, before → after:

| Training | One CPU, x86-64 | One CPU, ARM64 | Container with `--cpus 1`, x86-64 | The same, ARM64 |
|---|---|---|---|---|
| 650 rows × 512, 5 classes (`--rows 650 --dim 512`) | 24.1 → 1.2 | 23.5 → 1.2 | 1.25 → 0.93 | 1.58 → 1.24 |
| 2,500 rows × 384, 5 classes (the default: a first training) | 7.7 → 0.9 | 7.8 → 1.0 | 0.88 → 0.66 | 1.43 → 1.15 |
| 2,500 rows × 384, 77 classes (`--classes 77`) | 12.9 → 3.4 | 14.5 → 12.3 | 5.2 → 3.9 | 14.5 → 12.8 |
| 10,000 rows × 384, 77 classes (`--rows 10000 --classes 77`) | 18.5 → 13.2 | 38.3 → 32.2 | | |

- **One CPU** (`taskset -c 0 python benchmarks/training.py`): two OpenBLAS threads wait for each other in busy loops, and on one CPU each wait lasts until the scheduler switches them. That usually adds about 10 ms to each pass over the data, whatever its size, so small trainings lose most.
- **A container limited to one CPU** (`docker run --cpus 1`, as in the script, or a Kubernetes CPU limit of 1): the two threads run on two CPUs, so they don't wait like that. But together they use up the container's CPU time early in each 100 ms period, and then everything in it stops until the next one, answers included. While a training ran, the p90 of the answers was 18–36 ms (1.6 ms in one of the six cases), and now it is 1–3 ms. Single answers can still take 20 ms or more, because one thread and the answers together can also reach the limit.
- **A limit is rounded down.** With `--cpus 1.5` on x86-64, one thread is as fast as two, and the p99 of the answers falls from 15–42 ms to ~1 ms. On ARM64 a training takes 1.3× as long, and answers hardly waited before either.
- **With more CPUs**, 0.9.3 changed nothing for one training at a time. Two at once: see the next section.

## Two trainings at once on two CPUs (January 2027)

The server trains two questions at once by default (`train_workers = 2`). That is common: when each request asks two questions, both have enough answers at the same moment. Up to 0.9.3, a training took two BLAS threads even then. On two CPUs, these four threads waited for each other in the same busy loops as above. Now the training processes share the CPUs, so each uses one thread there.

`taskset -c 0,1 python benchmarks/training.py`, with and without `--at-once 2`, in a pool of two workers like the server's. Measured as above on 2027-01-02; before is 0.9.3. Seconds per training, before → after:

| Training | Two at once, x86-64 | Two at once, ARM64 | Alone, x86-64 | Alone, ARM64 |
|---|---|---|---|---|
| 650 rows × 512, 5 classes | 118 → 2.4 | 121 → 1.3 | 1.4 → 1.2 | 0.8 → 1.2 |
| 2,500 rows × 384, 5 classes (a first training) | 37 → 1.8 | 9.2 → 1.2 | 1.2 → 1.2 | 0.8 → 1.2 |
| 2,500 rows × 384, 77 classes | 30 → 5.3 | 78 → 12 | 3.7 → 5.2 | 7.2 → 12 |
| 10,000 rows × 384, 77 classes | 155 → 30 | 117 → 34 | 18 → 18 | 19 → 34 |

Before, the times of two at once varied a lot: 9 to 122 s for the smallest training on ARM64, for example. Now they hardly vary.

- **A training on its own gets one thread too**, because another one may start at any moment. Where the two CPUs are halves of one core, as on many x86-64 cloud machines, it takes no longer than before. Where they are whole cores (ARM64, and the x86-64 machine that ran the third row), it takes 1.4–1.75× as long. With `train_workers = 1`, trainings take turns, and each can use both CPUs.
- **Answers** wait less: while two trainings ran, their p90 was 3.1–4.2 ms, and now it is 0.6–1.5 ms.
- **A container with `--cpus 2`** on a larger machine: the four threads had a CPU each, so they didn't wait like that. But they used up the container's CPU time early in each 100 ms period, so the p90 of the answers was 36–47 ms. Now it is 1 ms or less, and two trainings at once are 1.2–2.1× as fast. One on its own takes 1.3–1.7× as long.
- **Three CPUs:** a training gets one thread there as well. With `taskset -c 0-2`, two at once are 1.2–1.5× as fast, and one on its own takes 1.4–1.75× as long. With `--cpus 3`, two at once are 1.2–1.5× as fast on x86-64 and take 1.2–1.3× as long on ARM64, and the p90 of the answers meanwhile falls from 10–21 ms to 0.5–1.2 ms.
- **Four CPUs or more:** nothing changes with the default settings.

## Many tasks (P2.1)

`python benchmarks/manager.py [--requests 60000]` — 1,000 tasks (clones of one trained task, 384-dim hash encoder), 50 hot tasks get 90% of traffic, `max_loaded=50`, 8 threads, one text per request.

| Stage | Throughput | Hit p50 / p99 | Reload p50 | Peak / end RSS |
|---|---|---|---|---|
| first version | 125 req/s | 16.4 / 77.5 ms | 392 ms | 714 / 594 MB |
| + BLAS capped at 1 thread for serving, maintenance only when something changed | 464 req/s | 2.3 / 7.0 ms | 95 ms | 980 / 766 MB |
| + glibc told to return freed memory (60k requests, 5,600 loads/unloads) | ~550 req/s | 2.8 / 7.5 ms | 100 ms | 1,067 / 441 MB |
| + the cap held on the load path, 2 glibc arenas (2026-09-25, 30k requests, 7,365 loads/unloads) | 207 req/s | 2.4 / 9.0 ms | 113 ms | 313 / 300 MB |

The last row is not directly comparable: before it, `max_loaded` wasn't really held. With the janitor as the only enforcer, loads outran it, and up to 505–666 tasks were loaded at once (peak RSS 2.7 GB when measured with the P6 changes in). The earlier rows' lower reload counts partly reflect that: hot tasks simply stayed loaded. With the cap held, cold traffic evicts hot tasks, so 25% of requests are reloads and throughput is set by reload cost. Size `max_loaded` above the working set.

Hits only, 50 tasks loaded: 340 → 1,210 req/s and p99 80 → 13 ms from the BLAS cap and the maintenance gating. One task alone: 840 → 2,050 req/s. Reopening a task on its own takes ~4 ms (0.4 ms store, ~3 ms model files); first opens, which create the store, ~15 ms alone and ~210 ms under this load. The churn peak (the P2.1 open item) is explained and fixed: see the last row.

## Proxy (P3)

Local stub upstream, SDK over HTTP, sequential, 400 requests:

| Path | p50 | p99 |
|---|---|---|
| SDK → stub directly | 0.94 ms | 1.20 ms |
| SDK → proxy → stub (forwarded) | 4.02 ms | 5.09 ms |

`jevstiller serve` end to end (real CLI, process-pool training, hash encoder, fake Jev): 1,631 of 6,000 sequential requests answered locally within 21 s, no errors.

## Load (P6.4)

`python benchmarks/load.py --encoder small --concurrency 16 64 256 --seconds 30` → `experiments/results/load.json`

A real `jevstiller serve` process (bge-small, ONNX on CPU) in front of a fake Jev in its own process, which answers after ~290 ms (lognormal), like the real one. The load comes from closed-loop async clients: each connection sends its next request as soon as the last returns, with at most 64 connections per client process. Three scenarios, each on a fresh server that is warmed up (trained) first:

- **forward:** nothing admitted, so everything goes to Jev.
- **local:** one trained question.
- **mixed:** 20 questions, Zipf-distributed.

Latency is the server's own measurement (its access log). The clients share the 16-vCPU machine with the server and with ONNX Runtime, which takes every core when the encoder is saturated, so from 64 callers on their own measurements are inflated (at 64 callers, local answers: client p99 2.2 s against server p99 0.2 s).

| Scenario | Callers | Throughput | Local share | Local answers p50 / p99 | Forwarded p50 / p99 |
|---|---|---|---|---|---|
| forward | 16 | 54 req/s | — | — | 294 / 415 ms |
| forward | 64 | 215 req/s | — | — | 294 / 417 ms |
| forward | 256 | 585 req/s | — | — | 406 / 562 ms |
| local | 16 | 126 req/s | 64% | 16 / 50 ms | 311 / 435 ms |
| local | 64 | 130 req/s | 63% | 25 / 201 ms | 341 / 562 ms |
| local | 256 | 424 req/s | 23% | 348 / 436 ms | 519 / 994 ms |
| mixed | 16 | 73 req/s | 31% | 11 / 37 ms | 307 / 423 ms |
| mixed | 64 | 209 req/s | 29% | 84 / 172 ms | 381 / 525 ms |
| mixed | 256 | 367 req/s | 11% | 346 / 438 ms | 560 / 1,037 ms |

What it shows:

- **Forwarding adds ~1–4 ms** up to 64 callers. At 256 callers one process forwards ~585 req/s, which is 30 keys' worth of the 1,200 requests/minute limit Jev published at the time (and three times what one key actually sustained on 2026-09-26, below).
- **The local path is bounded by the encoder:** bge-small on this CPU embedded ~150 of these synthetic texts a second at the time (~340/s for short English sentences; the encoder's capacity under load before and after length-sorted batches is in the next section). Below that, local answers take 11–25 ms p50. Above it, backpressure (`max_encoder_wait_ms`) sends the excess to Jev, so throughput keeps rising with load (424 req/s at 256 callers) instead of collapsing. At 256 callers the machine is CPU-bound, and local answers slow to ~350 ms, still no slower than Jev.
- **The local shares here are not meaningful:** a language-model encoder can't make sense of the synthetic `w123` vocabulary, so fewer answers pass the confidence gate than with real text (compare the live Banking77 run).
- **Found and fixed on the way:**
  - Forwarding collapsed to ~70 req/s at 256 callers (a single httpx pool of 256 connections; now pools of 16).
  - Past the encoder's capacity, latency grew to 15 s p99 and throughput halved (now backpressure).
  - Requests that were only forwarded were still being encoded (now lazily, only for tasks).
  - The load generator itself hit the same httpx limit, so it now spreads its connections over processes.

## The encoder under concurrent callers (2026-10-29)

`python benchmarks/encoders.py` → `experiments/results/encoders.json`. Before and after: the same command from outside both checkouts, with `PYTHONPATH` set to each, one after the other. Unrelated work shared the machine during this pair (load average 7–9). An earlier pair on a quieter machine, with batches of 16 (`--batch-sizes 16` on the new code), gave 1.9–3.1× on real text at 64–256 callers.

The local path's ceiling is the encoder: `jevstiller serve` merges concurrent requests into one call of up to 256 texts (`BatchingEncoder`), and the encoder splits that call into batches, each padded to its longest text. Until 2026-10-29 the ONNX encoder cut batches of 64 in arrival order, so a short text was padded to the longest of the 64 around it, and throughput *fell* as load rose. The encoders now sort each call's texts by length, and the ONNX encoder on CPU uses batches of 8 (64 on CUDA). The embeddings are the same: `--embeddings old.npz` on the old code and `--same-as old.npz` on the new give a largest difference of 0.0 on 2,048 texts of each set.

The script runs the encoder in its `BatchingEncoder` as the server does, with N threads each encoding one text at a time in a closed loop for 20 s. bge-small, ONNX on CPU, texts per second and latency per call:

| Text | Callers | Texts/s, before → after | | p50 | p99 |
|---|---|---|---|---|---|
| TweetEval offensive | 16 | 73 → 100 | 1.4× | 207 → 152 ms | 410 → 264 ms |
| | 64 | 50 → 124 | 2.5× | 1,072 → 502 ms | 2,096 → 834 ms |
| | 256 | 48 → 129 | 2.7× | 5,554 → 1,863 ms | 6,191 → 3,380 ms |
| Banking77 | 16 | 166 → 189 | 1.1× | 90 → 81 ms | 222 → 143 ms |
| | 64 | 101 → 196 | 1.9× | 590 → 309 ms | 2,018 → 984 ms |
| | 256 | 97 → 236 | 2.4× | 2,487 → 1,042 ms | 3,813 → 1,742 ms |
| AG News | 16 | 52 → 74 | 1.4× | 265 → 196 ms | 979 → 565 ms |
| | 64 | 38 → 73 | 1.9× | 1,536 → 776 ms | 2,364 → 1,689 ms |
| | 256 | 30 → 90 | 3.0× | 8,472 → 2,744 ms | 12,116 → 4,070 ms |
| Synthetic (`load.py`'s) | 16 | 154 → 146 | 1.0× | 102 → 104 ms | 142 → 202 ms |
| | 64 | 150 → 186 | 1.2× | 417 → 327 ms | 519 → 781 ms |
| | 256 | 114 → 189 | 1.7× | 2,123 → 1,316 ms | 4,226 → 1,742 ms |

- **Under load, real text gains 1.9–3.0×**, and throughput now rises with load instead of falling. Synthetic text gains least (a plausible explanation, not tested: its lengths vary least), and its p99 at 16 and 64 callers came out higher in this pair.
- **`load.py` can't show this:** in a before/after pair of its `local` and `mixed` runs on 2026-10-29, results differed by up to 12% in throughput and 2× in local p50 at 16 callers, where (with batches of 16 then) both versions ran the same batches. The fake teacher's latency and the clients sharing the CPU dominate there.

**The batch size**, compared within one run (`python benchmarks/encoders.py --batch-sizes 8 16 64 --repeats 2 --seconds 15`, mean of 2, texts/s). Batches of 8 are fastest on all real text, by up to 1.6× over 16 at 16 callers, and lose 9% on the synthetic text at 64–256 callers. Smaller than 8 was not tried. Separate runs on this machine disagreed with each other by more than the differences between 8 and 16, so only the interleaved comparison counts.

| Text | Callers | 8 | 16 | 64 |
|---|---|---|---|---|
| TweetEval offensive | 16 / 64 / 256 | 136 / 141 / 143 | 96 / 113 / 135 | 98 / 49 / 94 |
| Banking77 | 16 / 64 / 256 | 202 / 254 / 269 | 173 / 229 / 267 | 163 / 152 / 224 |
| AG News | 16 / 64 / 256 | 69 / 84 / 81 | 42 / 73 / 67 | 48 / 31 / 49 |
| Synthetic | 16 / 64 / 256 | 157 / 179 / 171 | 152 / 195 / 189 | 144 / 149 / 177 |

## The encoder on few CPUs (January 2027)

`python benchmarks/encoders.py --sets banking77 --callers 1 16 64 --seconds 10`, in the Docker image of 0.9.2 with its CPUs limited by `docker run` (the whole command is in the script), on GitHub's 4-CPU runners on 2027-01-02. Before is 0.9.2, where ONNX Runtime chose the number of threads. Now the encoder gets at most one per CPU the process may use. Means of two runs of 8 to 10 seconds, before and after in turns on the same machine; other rows may come from another one (x86-64: AMD EPYC or Intel Xeon; ARM64: Neoverse N2).

At low load, one caller sends a text every 20 ms, or as soon as the last one is done. 16 and 64 callers each send the next text as soon as the last one is done. Before → after:

| Container | Processor | Low load, p50 / p90 | CPU time per text | 16 callers | 64 callers |
|---|---|---|---|---|---|
| `--cpus 1` | x86-64 | 10.8 / 80 → 8.4 / 13 ms | 47 → 9 ms | 34 → 87 texts/s | 41 → 109 texts/s |
| | ARM64 | 29 / 83 → 16 / 27 ms | 51 → 18 ms | 28 → 37 | 37 → 49 |
| `--cpuset-cpus 0` | x86-64 | 15 / 22 → 6.6 / 9.7 ms | 20 → 7 ms | 68 → 146 | 86 → 161 |
| | ARM64 | 75 / 124 → 18 / 30 ms | 84 → 20 ms | 12 → 38 | 16 → 48 |
| `--cpus 2` | x86-64 | 7.2 / 48 → 6.8 / 10 ms | 55 → 27 ms | 62 → 126 | 71 → 164 |
| | ARM64 | 8.1 / 51 → 10.8 / 16 ms | 56 → 32 ms | 60 → 75 | 79 → 91 |
| no limit (4 CPUs) | x86-64 | 5.3 / 9.0 → 5.4 / 8.8 ms | 66 → 66 ms | 152 → 160 | 188 → 181 |
| | ARM64 | 6.2 / 10 → 6.2 / 10 ms | 65 → 66 ms | 141 → 135 | 167 → 166 |

- **Why:** ONNX Runtime starts a thread per core of the machine (on some AMD processors two), whatever the process may use. After each text, they keep waiting for the next one in a busy loop. In a container with a CPU limit they use up its CPU time early in each 100 ms period, and then everything in it stops until the next one. On a single CPU they wait for each other.
- **With `--cpus 2`** the encoder gets two threads. One (`-e ORT_INTRA_OP_NUM_THREADS=1`) was slower: on an AMD EPYC 7763 10 / 14 instead of 6.1 / 9.1 ms at low load and 77 instead of 127 texts/s with 16 callers, on ARM64 19 / 29 instead of 11 / 16 ms and 36 instead of 74 texts/s. GitHub's x86-64 runners have two cores, so on most of them ONNX Runtime chose two threads before too, and nothing changes there. The row above is the AMD EPYC 7763, where it was four.
- **Machines with more CPUs were hit harder**, because more threads shared the same limit. On a 16-CPU machine with other work on it, where ONNX Runtime starts 8 threads, `--cpus 2` went from 95 / 101 to 28 / 47 ms at low load, and from 20 to 45 texts/s with 16 callers.
- **The price: a text that comes alone takes a little longer.** With five texts a second (`--callers 1 --every-ms 200`) the old threads rarely used up the CPU time. There, `--cpus 1` went from 7.5 / 10 to 10 / 14 ms on x86-64, and from 12 / 20 to 18 / 31 ms on ARM64.
- **A limit is rounded down**, so `--cpus 1.5` gives one thread. At low load that costs less CPU time than two (11 instead of 27 ms per text on x86-64, 20 instead of 31 on ARM64), which leaves more for trainings and the rest of the server. But two embed more under load, and one can embed less than before. With 16 callers, before, with one and with two threads: 39, 74 and 97 texts/s on an AMD EPYC 7763; 99, 91 and 107 on an Intel Xeon 8370C; 46, 37 and 54 on ARM64 (Neoverse V3). `ORT_INTRA_OP_NUM_THREADS=2` gives you two.
- **The embeddings are the same**, and so are the encoder ids: with `--embeddings` and `--same-as`, the largest difference is 0.0 on 2,048 texts of each of the four sets, with `--cpus 1`, `2`, `3` and no limit, on x86-64 and ARM64.
- **PyTorch on a CPU** (`--backend torch`) takes the CPUs of `--cpuset-cpus` into account by itself, but not a container's limit. With `--cpus 1`, low load went from 15 / 60 to 19 / 24 ms on x86-64 and from 92 / 97 to 32 / 41 ms on ARM64 (one run each). Its embeddings are the same too.

## Soak (P6.6)

`python benchmarks/soak.py --minutes 40` → `experiments/results/soak.json`

A real `jevstiller serve` process (hash encoder) in front of a fake Jev (50 ms). Traffic runs at 100 requests/s over 20 questions with Zipf-distributed popularity, from 3 API keys. `max_loaded = 12` is deliberately below the 20 active questions, so tasks load and unload ~18 times a second. At the midpoint, the fake Jev silently rotates its labels (same model name, same difficulty, every answer different).

**Drift and recovery.** The final run (2026-09-25, all fixes in): 40 minutes, 240,246 requests, no errors, no 5xx, ~1,050 task reloads a minute.

| Time | Local share |
|---|---|
| 2 / 4 / 8 / 14 min | 41% / 55% / 70% / 84% |
| drift at 20:00 | students keep answering for ~50 s, now against the new teacher |
| +50 s → +81 s | tasks fall back as their audits confirm the break (19 `fallback` events, 18 `suspicious`); low 19% |
| +2.7 / +12 min after the drift | 50% / 80% again, from students trained only on post-drift answers |
| end | 85% (85% before the drift) |

The detection lag is the price of catching a *silent* change through a 2% audit: until the audit window confirms the break, the students serve answers the new teacher would not give. Here that lasted about a minute. An earlier run, before the load-path fixes, took ~3.5 minutes for the last task (the tail tasks see few audits). A change Jev *announces* (a new resolved model name) needs no audit: 20 answers from the new model switch the lineage (§7.12).

**Memory.**
- **The leak (found and fixed):** reference cycles kept every unloaded task's arrays alive, reaching 555 MB after 4 minutes and still accelerating.
- **After the fix:**
  - **The final 40-minute run:** 90 MB at the start, 182 MB at the end, with one momentary peak of 304 MB. The models themselves held 33–50 MB. RSS minus model memory grew +3 MB/h in the first half and +40 MB/h in the second.
  - **A 20-minute run without drift:** 159 MB at the end, with −10 MB/h in its second half.
  - **One earlier 40-minute run** (after the leak fix, but before the upstream-pool and load-path changes) reached 506 MB with ±100 MB swings. That did not reproduce.
- **A 30-minute confirmation run after the last fixes** (the `max_loaded` cap held on the load path, 2 glibc arenas): peak 222 MB, end 191 MB. The drift was recovered by itself (low 30% at +71 s, 50% again at +3 min). From minute 21 on, a backup of the WSL disk was running. The harness and the server stalled together for seconds at a time. Linux's pressure stats showed every task blocked on disk I/O ~21% of the time over five minutes, with CPU pressure at zero. With ~1,000 task reloads a minute, each reading files, disk stalls became request stalls. That stretch is inconclusive, and the earlier 40-minute runs had no such stalls. (Another reason to size `max_loaded` above the working set: a loaded task serves from memory, and the sample store's writes are queued, so slow disks then matter much less.)
- **Two forwarded requests in 180k got 502** (`ReadError`). This is a keep-alive race: the fake Jev closes idle connections after 5 s, which is also httpx's reuse limit. The SDK retries 502s. Whether real Jev's longer keep-alive avoids it is open.

**The 24-hour run** (`--minutes 1440 --rate 100`, started 2026-09-25 14:25). The server under test predates commit 3fd81da (the security-audit-run-2 fixes) and every release since 0.2.0. Numbers are from the monitor's log; the driver hung in its teardown after the 24 hours and never wrote `soak.json`.

- **Requests:** 3,629,095 over 8,425 ten-second windows; 785,823 task loads (~9 a second).
- **Errors: 436 (0.012%)**: 383 client read timeouts, 37 × 504, 14 connect timeouts, 1 × 502, 1 read error. None in the first 12 hours. They sit in windows between hours 12 and 24 that coincide with other work on the same 16-core box (replays and 64-caller Jev load tests for the benchmarks); the worst window had 64 timeouts in ten seconds. The driver itself, one Python process that also hosts the fake Jev, could not hold 100 requests/s whenever the machine was busy: 38% of the windows ran below 80 requests/s.
- **Memory is bounded, not flat.** Server RSS: ~300 MB through hour 5, a hump to a peak of 654 MB at hour 11 (training workers at 570–690 MB in the same hours), back under 410 MB from hour 18 and **308 MB at the end**, with no restart. The models held 100–170 MB throughout. The hump coincides with the busiest training hours and the external load; that is a correlation, not a cause found.
- **Drift at hour 12:** local share 90% before. Students kept answering for ~3 minutes, then the audits confirmed the break: **9% local at +3.5 min**, 50% again at +8.6 min, 80% at +32 min, 90% at +49 min, and 92–94% for the remaining 11 hours. Slower than the 40-minute run above (50% at +2.7 min): each task had twelve hours of pre-drift data to age out, and the box was busy.
- **Disk was not bounded.** The data directory grew to **53 GB** in the 24 hours:
  - **31.7 GB of stored requests.** Every request was a row of ~4 KB (2 KB of it the 512-dim embedding), and no row was ever deleted: text retention only blanks the text. Fits read only the newest 50,000 rows.
  - **23 GB of model versions**: 2,515 of them, up to 10 MB each (the OOD reference set). Every superseded version stayed on disk.
  - **Why so many versions:** the retrain trigger counted every new row, not every new Jev answer. In the busiest task's last 20,000 rows, 97% were answered locally, so each retrain had ~60 new answers to learn from, and the task stored a new version every ~2 minutes (645 in the day).
  - **Since fixed:**
    - the trigger counts teacher answers;
    - only the newest `keep_versions` (3) versions of each finished state keep their files;
    - the store deletes the rows nothing reads any more (docs/configuration.md, `keep_local_rows`).

    Run over the soak's data, the fixes take it from **53 GB to 4.3 GB**: 20 stores of 23k–73k rows each (294 MB for the busiest, down from 8.4 GB) and 0.9 GB of versions. Clearing the backlog deleted 6.8 million rows in 18 minutes of 20,000-row steps, then rebuilt each store once, in 3–16 s. The status totals were unchanged.

**12 hours on 0.4.0** (`--minutes 720 --rate 100`, 2026-09-28 16:55 to 04:55, the released code at 96144e3; a light unrelated service shared the box). **4,320,438 requests, 0 errors** of any kind, 703,944 task loads. Server RSS 300–445 MB from hour 2 on, **357 MB at the end**, no hump. Training workers peaked at 1.5 GB in hour 11 while several tasks retrained at once. Drift at hour 6: local share 88–92% before; **25% at +92 s**, 50% at +3.4 min, 80% at +44 min, and 85–89% through hours 7–10 before 90% again at hour 10. Slower to the last few points than the 40-minute run: with a 2% audit, the tail tasks (the rarely-asked questions in the Zipf mix) see few audits an hour and re-earn their students slowly. The driver hung in its teardown again, so these numbers are from its log.

- **Open:** attribute the earlier run's memory hump (not reproduced here), and the harness's teardown hang.

## Drift fallback: keep the training data? (2026-10-09, not adopted)

A confirmed drift (DESIGN.md §7.9) restarts training, calibration, shadow and audit from rows after the fallback. The question: since the bound only needs the *calibration* rows to be current, could training keep every answer of the teacher lineage, so a task recovers faster when only the inputs shifted? The change was 20 lines (a `Config.drift_training = "recent" | "all"` switch, training reading from the lineage's first row with `"all"`); it was measured on a branch and not merged.

**When the teacher really changes** (synthetic tasks, the hash encoder, inline training, 5 seeds; the teacher's answers rotated among the labels, as in the soak): with the old answers kept, the share answered locally over the 12,000 requests after the drift fell from **76.0% to 28.7%**. The students keep learning the outdated labels, and the calibration on new rows correctly refuses most of what they would answer. The guarantee held in both; only coverage differed.

**When the inputs shift** (honest_sub_name's 239,347 recorded titles, 19 subreddits in production order, confidence floor 0.8, target 98%; 1 fallback on bge-small, 2 on bge-base):

| | bge-small, current | bge-small, keep | bge-base, current | bge-base, keep |
|---|---:|---:|---:|---:|
| Answered locally | 42.2% | 44.6% | 47.5% | 46.6% |
| Titles per Jev credit | 1.73× | 1.80× | 1.90× | 1.87× |
| Caller outcome at the 0.8 gate, agreement with Jev | 98.91% | 98.78% | 98.74% | 98.82% |
| Published labels changed | 172 | 214 | 236 | 209 |

Keeping the data helped the small encoder by 2.4 points and cost the base encoder 0.9: after a fallback the larger, older training set gave stronger students on some subreddits and weaker ones on others. An upper bound computed first, from the local share before each fallback, suggested 13–18% of Jev calls were at stake; the replay shows most of that gap was the subreddits that are hard to answer locally anyway (7–33% local), not the discarded data.

**Decision:** keep the current rule. It costs little where the inputs shift and is much better where the teacher changes, and the proxy cannot tell the two apart without its own key to re-ask Jev about old inputs. A variant that trains both candidates after a drift and keeps the one that agrees better with the teacher on post-drift training rows (which leaves the calibration rows, and so the bound, untouched) is the way to get both; at a gain of a couple of points on the one real workload, it isn't worth the extra training yet.

## Chaos (P6.5)

`pytest tests/test_chaos.py`. The expected behaviour is written in docs/operations.md, "Common situations".

| Failure | Observed |
|---|---|
| Jev unreachable, after training | Local answers continue; forwarded requests get 502 (Jev-style body); nothing recorded as a teacher answer; recovers when Jev returns |
| Jev slow (3 s, 1 s timeout), 16 callers stuck on it | Forwarded requests get 504; local answers p95 < 250 ms meanwhile |
| 429 storm on one key (100 requests, 8 at a time) | Jev saw ≤ 8 of them; the proxy answered the rest with 429 + `retry-after`; another key unaffected; local answers for the limited key continue |
| Disk full (every write fails) | Every request answered; 200 records dropped and counted in `jevstiller_store_dropped_records_total`; one log line a minute; recording resumes with space |
| `kill -9` three times during training, restart | Comes up each time; `integrity_check` ok; no staging directories left; still learns to answer locally; no orphaned training workers (fixed: they used to outlive the server) |

## Concurrency (P6.3)

`pytest tests/test_concurrency_many.py`: 16 threads over 12 tasks with `max_loaded = 3`, so tasks reload under load while training. Every item is recorded exactly once per task, nothing stays checked out, and at most 3 stay loaded. Through the proxy: 300 concurrent async clients on 3 questions and 2 keys (neither verified at the start), all answered with well-formed 200s, and the rows per task equal the requests.

## Test harness note

Pre-binding a listening socket for uvicorn without `TCP_NODELAY` adds a ~40 ms Nagle/delayed-ACK stall to every request. uvicorn's own sockets (what `jevstiller serve` uses) are not affected. The test helper sets the option.
