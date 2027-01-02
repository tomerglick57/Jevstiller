# Changelog

## Unreleased

- **Fixed: on a server with two CPUs, two questions that trained at once took 3 to 97 times as long as they needed to.** That is common: when each request asks two questions, both start training at the same moment. The server trains two questions at once (`train_workers`), each with two threads (`train_threads`), and on two CPUs those four threads kept waiting for each other. Two first trainings with the default settings took 37 s each on x86-64 and 9 s on ARM64. Now the training processes share the CPUs, and the same trainings take 1.8 s and 1.2 s ([benchmarks](docs/benchmarks.md#two-trainings-at-once-on-two-cpus-january-2027)).
  - With two or three CPUs, a training on its own now uses one thread as well, because another one may start at any moment. Where the CPUs are whole cores, as on ARM64, it takes 1.4 to 1.75 times as long as before, in the background: a first training on two ARM64 CPUs takes 1.2 s instead of 0.8 s, one on 10,000 answers with 77 classes 34 s instead of 19 s. With `train_workers = 1`, trainings take turns, and each can use two CPUs.
  - A container's CPU limit counts as CPUs, rounded down. With one CPU, or with four or more, nothing changes with the default settings. Every release since 0.2.0 has this problem. Tests in `tests/test_concurrency.py`.
- Docs: the README, the website and a few other pages still counted three or four security audits. There have been five, with 51 findings. All are fixed but one, which is documented instead: in shared tenancy, callers must trust each other ([security](docs/security.md)).

## 0.9.3 — 2027-01-02

Jevstiller no longer sends usage reports to Microsoft. ONNX Runtime, the library that runs the text encoder, sent them by default from every Docker image up to 0.9.2, and from `pip` installs with ONNX Runtime 1.29 or later. No text, question, label or API key was in them. If you can't upgrade yet, start the server with `ORT_DISABLE_TELEMETRY=1` to turn them off. Also, on servers and containers with few CPUs, trainings and local answers no longer take several times as long as they need to. And our Kubernetes file works now: with it, the server stopped at start in every release so far. If you upgrade from 0.8.x, [the upgrading notes of 0.9.0](https://github.com/tomerglick57/Jevstiller/releases/tag/v0.9.0) apply too.

- **Fixed: the server sent usage reports to Microsoft.** ONNX Runtime, the library that runs the text encoder, has sent them by default since its version 1.29 (August 2026), on Linux and on Macs with Apple silicon. The docs wrongly said that the Docker image needs no network except to Jev. **No text, question, label or API key was in the reports.** They described the machine, named the path of the server's Python program, and carried two random ids. Releases up to 0.8.1 in Docker also sent the model's file name, and how often and how fast it ran ([what was sent, and how we checked](docs/security.md#onnx-runtimes-telemetry)). Jevstiller now turns this off, in the image and in `pip` installs.
  - **If you can't upgrade yet, turn it off:** remove the container and start it again with `docker run -e ORT_DISABLE_TELEMETRY=1 ...`, or run `export ORT_DISABLE_TELEMETRY=1` and start `jevstiller serve` again. In Compose or Kubernetes, add the variable to the container's environment. This affects every Docker image from 0.2.0 to 0.9.2, and every `pip` install of those versions with ONNX Runtime 1.29 or later on those systems. With `--encoder hash` or the PyTorch encoders nothing is sent.
  - To allow the reports, set `ORT_DISABLE_TELEMETRY=0`.
  - If your own Python program uses Jevstiller, this goes for all its use of ONNX Runtime, unless it imports `onnxruntime` before Jevstiller loads an encoder. Then Jevstiller changes nothing.
  - On Windows, ONNX Runtime connects to nothing itself, but hands such events to Windows. Jevstiller turns those off too, except for three that come while ONNX Runtime is being imported.
  - Tests in `tests/test_telemetry.py`, and a check in the image's smoke test.
- **Fixed: on a server with one CPU, training took up to 20 times as long as it needed to.** Every training used two threads (`train_threads`), even with a single CPU, where each thread kept the CPU busy while it waited for the other. A question's first training with the default settings (2,500 requests) took 7.7 s instead of 0.9 s, and a smaller one 24 s instead of 1.2 s ([benchmarks](docs/benchmarks.md#training-on-one-cpu-january-2027)). Now a training never uses more threads than there are CPUs.
  - A container's CPU limit counts too, rounded down (`docker run --cpus 1`, a Kubernetes CPU limit of 1). There, two threads used up the container's CPU time, so trainings took 1.1 to 1.3 times as long, and the answers given meanwhile had to wait: one in ten usually took 18 ms or more. Now nine in ten take 3 ms or less.
  - With two or more CPUs nothing changes, and the trained models are the same. This affects every release since 0.2.0. If you set `train_threads = 1` because of it, you can remove that. Tests in `tests/test_concurrency.py`.
- **Fixed: with few CPUs, local answers took several times as long as they needed to.** ONNX Runtime, which runs the text encoder, starts a thread per core of the machine, even in a container limited to one CPU (`docker run --cpus 1`, a Kubernetes CPU limit of 1). Those threads used up the container's CPU time, and then every text had to wait for more. With a text every 20 ms, one in ten took 80 ms or longer. Now nine in ten take 13 ms or less on x86-64 and 28 ms or less on ARM64. Under load, one CPU embeds 1.3 to 3 times as many texts per second, so fewer requests go to Jev because the encoder is busy ([benchmarks](docs/benchmarks.md#the-encoder-on-few-cpus-january-2027)).
  - Now the encoders start at most one thread per CPU the process may use, and at most one per core. This goes for image encoders too, and for PyTorch on a CPU. Without a limit nothing changes.
  - A container's CPU limit counts, rounded down. With 1.5 CPUs that is one thread, which leaves CPU time for trainings, but under load it can embed up to a fifth fewer texts than before. Two embed more while no training runs: set `ORT_INTRA_OP_NUM_THREADS=2`, ONNX Runtime's own setting, which still decides ([configuration](docs/configuration.md)).
  - Trainings that run while texts come in are faster too, because the encoder no longer takes their CPU time.
  - The embeddings and the encoders' ids are the same, so trained questions carry on. In a container with one CPU, a text that comes alone usually takes 3 to 6 ms longer than before.
  - This affects every earlier release. Tests in `tests/test_encoders.py`.
- **Fixed: with our Kubernetes file, the server didn't start.** It stopped at once with `ValueError: invalid literal for int() with base 10: 'tcp://10.96...:8080'`, in every release since 0.2.0. Kubernetes tells each pod the address of every Service through environment variables. For our Service, `jevstiller`, one of them is `JEVSTILLER_PORT`, and the server took it for its own port setting. `deploy/kubernetes/jevstiller.yaml` now switches these variables off with `enableServiceLinks: false`. If you have a manifest of your own with a Service called `jevstiller`, add that line to the pod's `spec`.
- **The Docker image moves Starlette from 1.10.0 to 1.11.2.** The minimum version for `pip` installs is unchanged.
- **ARM64 is tested.** The Docker image has always been published for arm64 too, but CI only checked its amd64 build. It now also builds the arm64 image on an ARM machine and runs the same smoke test on it, and a release publishes that tested build instead of one made under emulation. The test suite runs on ARM64 as well, with Python 3.12. Jevstiller itself needed no change ([compatibility](docs/compatibility.md)).
- **The TypeSafe JavaScript SDK is tested.** CI runs the unmodified `@typesafe-ai/sdk` (0.7.0) against the proxy over real HTTP, on Node.js 22: `choice` and `noul` requests, a locally answered response, its zstd-compressed bodies, and the 401, 429 (with `Retry-After`) and 502 errors, which it raises as it does straight from Jev. Nothing needed changing. The compatibility page said it was untested ([compatibility](docs/compatibility.md)). Tests in `tests/test_js_sdk.py`; run them with `npm ci` in `tests/js_sdk/` first.
- Docs: the [sizing guide](docs/deploy.md#sizing) promised too much for small servers ("2–4 cores cover hundreds of requests per second"). It now says how many messages one and two CPUs can handle on x86-64 and ARM64.

## 0.9.2 — 2026-12-25

The Docker image gets a version of `filelock` without known advisories. Jevstiller's own code is the same as in 0.9.1, so a `pip` install gains nothing from upgrading. If you upgrade from 0.8.x, [the upgrading notes of 0.9.0](https://github.com/tomerglick57/Jevstiller/releases/tag/v0.9.0) apply too.

- **The Docker image moves `filelock` from 4.2.4 to 4.7.0.** The old version has 30 advisories (25 low, 5 moderate). They all need another user on the same machine. Jevstiller doesn't use filelock itself; huggingface_hub does. In a `pip` install, `pip install -U filelock` updates it.
- **0.2.0, 0.3.0 and 0.3.1 are withdrawn on PyPI (yanked).** Where ONNX Runtime has no build (Python 3.15, Alpine, and Intel Macs with Python 3.14), `pip install jevstiller` silently installed 0.3.1 from September 2026, without any of the fixes since. Now it stops with an error that names `onnxruntime`, and the docs say what to do instead ([common situations](docs/operations.md#common-situations)). Asking for exactly `jevstiller==0.3.1` still works, with a warning.
- Docs: the compatibility page wrongly said that `--encoder hash` helps on Alpine. Use the container image there.
- Docs: the [Python API reference](https://jevstiller.pages.dev/reference/python-api/) covers what came after 0.4.0: yes/no tasks, the encoder for images, and running the proxy in your own app. It also mentions the `name` attribute a teacher needs.

## 0.9.1 — 2026-12-25

A change of Jev version, such as the one 0.9.0 makes for `JevTeacher()`, is now logged once. Before, every start repeated the warning until the new model had taken over, which looked as if the question had started over each time. It hadn't: what is answered locally, and how models train, is the same as in 0.9.0. If you upgrade from 0.8.x, [the upgrading notes of 0.9.0](https://github.com/tomerglick57/Jevstiller/releases/tag/v0.9.0) apply too.

- **Fixed: a change of Jev version was logged again at every start.** Until a model of the new version had taken over, each start of a script or the proxy repeated the warning (`teacher model changed …`) and added another `teacher_changed` event, as if the question had started over again. It hadn't: since 0.8.1 the warm-up carries on. The proxy also did this each time it loaded a question again after unloading it. A change is now logged once.
  - A start logs it again only if it acts on it differently: it brings back a fallback you had ended yourself (`set_mode`, `promote`), follows a changed `teacher_change`, or drops a model that was being checked in shadow.
  - This affects every earlier release. Events already stored stay. Tests in `tests/test_task_identity.py`.
- Docs: **how long Jev takes depends mostly on where you call from.** These pages said ~300 ms per answer, as measured in September 2026. In December an answer takes ~190 ms from our test machine, ~155 ms of it the network. By our estimate it is ~60 ms from the US coasts, ~135 ms from western Europe and ~275 ms from India ([benchmarks](docs/benchmarks.md#how-far-away-is-jev-december-2026)). The README, the docs and the website now say so, and no longer call a local answer 20× faster than Jev.
- Docs: `max_encoder_wait_ms` (200 by default) was chosen when Jev took ~290 ms. Where Jev answers faster, a lower value keeps a waiting request from taking longer than Jev would ([configuration](docs/configuration.md)).
- Docs: the README no longer quotes Jev rate limits that TypeSafe has stopped publishing. They are set per organization and shown in its console, as [the rate-limit guide](docs/guides/jev-rate-limits.md) already said.
- Website: the savings calculator lets you enter how long Jev takes from where you call it. It assumed 300 ms.
- `experiments/jev_profile.py` measures the latency of any Jev version (`--model`), `experiments/region_latency.py` how far TypeSafe is from other regions, and `experiments/repeat_answers.py` how often one version changes its own answer: asked again, Jev 1.16 gave another label on 2 to 6 of 300 messages.

## 0.9.0 — 2026-12-25

`JevTeacher()` without a `model` now asks Jev 1.16, which TypeSafe supports until at least December 2028. If your Python code calls it that way, its questions start over once: each sends at least about 3,500 requests to Jev before it is answered locally again. Naming `jev-1.13.0` avoids that. The proxy isn't affected.

**Upgrading from 0.8.x, if you use the Python API:**
- **`JevTeacher()` without a `model` now asks Jev 1.16** (`jev-1.16.0`; until now `jev-1.13.0`). A local model learns the answers of one Jev version, so every question asked this way starts over, once. After at most 20 answers from 1.16, all its requests go to Jev until a model trained on 1.16 has passed its checks (`teacher_change = "fallback"`, the default). With the default settings that takes at least about 3,500 requests per question. A question still warming up on 1.13 starts again from zero.
- **To keep things as they are, name the version: `JevTeacher(model="jev-1.13.0")`.** Your models keep answering, and nothing starts over. Do it before the first run on this release: once a question has switched, going back can take another 1,000 requests or more.
- **What you will see:** a warning in the log (`teacher model changed jev:jev-1.13.0 -> jev:jev-1.16.0`), a `teacher_changed` event in `js.status()`, and its `mode` at `teacher_only` until the new model takes over. Until then every request is a Jev call, with Jev's latency and rate limits. For example, 3,500 requests of Banking77's 1,700 tokens cost $0.25 at the list price.
- **Not affected:** the proxy, which asks for the version each caller names, and code that passes `model=` itself. An answer cache (`CachedTeacher`) keeps the 1.13 answers it has: use a new file to ask 1.16 about the same texts.

- **The Python API's default Jev version is 1.16.** TypeSafe supports `jev-1.16.0` until at least 2028-12-16, and announces its end 12 months ahead. It promises neither for 1.13 and 1.14. On Banking77, 1.16 gives another answer than 1.13 on about 9% of messages, and two of ten models of 1.13 left in place would have missed the 98% target on it, which is why questions start over. Models trained on 1.16 do as well as before (docs/benchmarks.md, "Jev 1.16").
  - Public API: the default of `JevTeacher(model=...)`. Test in `tests/test_jev_adapter.py`.
- **The Docker image has newer packages,** among them ONNX Runtime 1.32, Starlette 1.10, uvicorn 0.58 and certifi 2026.11.20. The minimum versions for `pip` installs are unchanged.

## 0.8.1 — 2026-12-25

Two fixes for questions that lost their local answers. After a change of Jev version, a question could stay on Jev for good when the script or proxy that asks it restarts often. On a GPU, an update of `transformers` made every trained question start over. Upgrading is enough to recover; only questions trained with a PyTorch model of your own start over once more.

- **Fixed: after a change of Jev version, a question could stay on Jev for good.** Each time a question was opened again before its new model had taken over, the model being checked in shadow was dropped and another one trained. A script that handles fewer than about 1,000 requests per run (the length of shadow) never got one through, so every request went to Jev. A proxy restart, or a question unloaded because more than `max_loaded` were active, also began the check again. The model now stays in shadow and is judged on all of its requests. Upgrading is enough: a question stuck this way then finishes the change by itself. This affects every earlier release; a first warm-up was not affected. Tests in `tests/test_task_identity.py`.
- **Fixed: on a GPU, an update of `transformers` made every trained question start over.** The PyTorch encoder's id depended on the version of `transformers`, so after an update the encoder counted as a different one. Each question's local model was dropped, and its requests went to Jev until a new one had trained (about 3,500 requests). The id now depends only on the model's own files. This affects 0.6.0 to 0.8.0 with PyTorch: `jevstiller[gpu]`, or an image built with `EXTRAS=gpu`. The published Docker image and the default install aren't affected, because they use ONNX.
  - Questions trained with a model Jevstiller ships carry over, whichever `transformers` they were trained with. One that an earlier update had reset gets its local model back, unless it has trained a new one since.
  - Questions trained with a PyTorch model of your own (`torch:<model>`) start over once more, after this upgrade. Later updates of `transformers` don't reset them.
  - `transformers` 4.37, 5.17 and 5.27 give the same embeddings, to within 3e-7. Tests in `tests/test_encoder_id.py`.

## 0.8.0 — 2026-12-25

Jevstiller now needs Python 3.11 or later. Questions about images need Pillow 13 or later, which stops a caller's image from using up the proxy's memory. Jev 1.16 is tested, and the docs now advise pinning a Jev version.

- **Python 3.11 or later.** Python 3.10 reached its end of life on 2026-10-01, and the current Pillow, typesafe-sdk and transformers no longer support it. On 3.10, pip keeps installing 0.7.0.
- **Security: questions about images need Pillow 13 or later.** Pillow reads a JPEG's EXIF data when it opens the file. Before Pillow 13, a crafted JPEG could take about 380 MiB of memory for a 222 KiB file, or CPU time that grows with the square of its EXIF's length (GHSA-wqgw-9xfh-qf2g, GHSA-g4qv-2jxx-769h). This affects 0.6.0 to 0.7.0 with an older Pillow and images turned on (they are off by default), and the caller needs a key Jev accepts. The Docker image isn't affected, nor is one you build with `EXTRAS=images` on its default Python.
  - **If you use images,** upgrade with `pip install -U "jevstiller[images]"` (`"jevstiller[gpu,images]"` on a GPU). `pip install -U jevstiller` alone keeps the Pillow you have; if it is too old, `jevstiller serve` now stops and says so.
  - On Python 3.10 there is no fixed Pillow: move to 3.11 or later, or turn images off.
  - A JPEG with more than 4 EXIF segments is forwarded to Jev, not learned from. Reading 65,535 EXIF tags took 0.5 s of CPU, on Pillow 13 too.
  - Tests in `tests/test_audit_run5.py` and `tests/test_install.py`.
- Docs: **Jev 1.16 tested** (docs/compatibility.md; docs/benchmarks.md, "Jev 1.16").
  - The wire format is unchanged. Recorded 1.16 responses are part of the test fixtures, and the live tests run against `jev-1.16.0` too.
  - 1.16 changes more answers than 1.14 did. On Banking77 it gives another answer than 1.14 on 9% of messages (1.14 against 1.13: 5%). Of ten models trained on 1.14's answers, two would have missed the 98% target on 1.16. The default, `teacher_change = "fallback"`, avoids that: a question goes back to Jev until a model trained on the new version has passed its checks.
  - Models trained on 1.16's own answers do as well as before: 68.7% answered locally by the end at 99.22% agreement (means of six replays; 1.13: 66.4% at 99.23%).
- Docs: **pin a Jev version** (docs/compatibility.md, "Pin a Jev version"). When an alias such as `jev-latest` moves to a new version, each question asked through it goes back to Jev for at least about 3,500 requests. Set `TYPESAFE_DEFAULT_MODEL=jev-1.16.0` in the calling services to stay on one version. TypeSafe supports that one until at least 2028-12-16. Switching to a version by name starts each question over once, and settings made for a single task have to be made again.
- Docs: current prices and aliases (`jev-latest` is 1.14, `jev-preview` is 1.16).
- `experiments/version_change.py` compares any two Jev versions (`--old`, `--new`), and `experiments/record_answers.py --jev-model` records another version's answers. The answers of 1.14 and 1.16 to all of Banking77 are a [release asset](https://github.com/tomerglick57/Jevstiller/releases/tag/answers-2026-12-24).
- Experiments started at the same time in a fresh clone no longer read a dataset while another one is still writing it.

## 0.7.0 — 2026-12-23

New installs start again: tokenizers 1.0 had stopped the proxy at startup after a fresh `pip install` on Python 3.11 or newer. A changed target now applies at once, questions with many labels are answered locally much sooner, and the status shows how often local answers differ from Jev.

**Upgrading from 0.6.x:**
- **A target you raised on an earlier release now counts.** Until now it was shown but not followed. It is applied when its question is next used, so that question may answer less locally than before.
- **Rare labels are answered locally sooner.** Models already in production keep the labels they have; the next retrain uses the new minimum of 5 training examples. To keep the old one, set `min_samples_per_class = 50` under `[engine]`. A value already set in your own configuration stays.
- **`mode` can say `teacher_only` where it said `cascade`,** so check any alert that reads it.

- **Fixed: after a fresh `pip install` on Python 3.11 or newer, the proxy stopped at startup** with `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'`. tokenizers 1.0.0, released on 2026-12-15, replaced the calls the text encoder made. It now works with both the old and the new versions. They give the same token ids on every benchmark message (only some rare punctuation, mostly of historic scripts, is read differently), so models already trained stay valid.
  - On 0.6.3 and earlier: `pip install "tokenizers<1"`.
  - Not affected: the Docker image, `jevstiller[gpu]` and Python 3.10, which install an older tokenizers.
- **A new target takes effect at once.** Changing a question's target (`jevstiller admin target`, the admin API, `TaskManager.set_target`) changed what the status reported and what the next model was trained for, but the model in production kept answering at the threshold picked for the old target. A raised target could stay ignored for good: a model checked against a stricter target answers fewer requests, and a new model that answers fewer than the one in production was rejected. This affects every earlier release.
  - The production model's threshold is now picked again for the new target, on the same calibration rows, with no retraining. After a raise, nothing is answered locally until that is done, usually a second or two. If no threshold meets the new target, every request goes to Jev until a model that meets it has trained and passed shadow; the status and the status page say so.
  - A model still training or in shadow for the old target is dropped, and another trains.
  - Python API: `Jevstiller.set_target`. Tests in `tests/test_target.py`.
- **Questions with many labels are answered locally much sooner.** `min_samples_per_class`, the training examples a label needs before the local model may answer with it, is now 5 (was 50). Over six replays of CLINC150 (150 intents and "other"), 41% of the 10,000 messages were answered locally rather than 3%, and 72% rather than 21% could be by the end; of Banking77's 11,083 (77 intents), 42% rather than 26%. Agreement with Jev averaged 98.8% and 99.2%, against a 98% target. Labels with 5 to 9 training examples were answered as reliably as the others (docs/benchmarks.md, "The per-class minimum"; `experiments/rare_labels.py`).
  - The agreement bound holds at any minimum, because it counts every request, whatever its label. It doesn't hold for each label on its own: raise the minimum if a wrong answer on a rare label costs you more.
- **The status shows how often local answers differ from Jev.** The target counts differing answers among all requests, the forwarded ones included, so among the local answers alone the share can be higher: at a 98% target with a tenth of requests answered locally, up to a fifth of them could differ. `jevstiller admin status`, the admin API and the status page now show that share too, with its interval, measured on the audited requests.
  - Python API: `Status` has `audit_local_n`, `local_disagreement`, `local_disagreement_lb` and `local_disagreement_ub`. Tests in `tests/test_local_disagreement.py`.
  - `mode` is now `teacher_only` whenever the production model may not answer: also while no threshold meets the target, and after a yes/no question's cut-off changed, until a model is calibrated for the new one. It said `cascade`, and the status page "answering locally". Both now say why.
  - Targets are shown with their decimals: 99.5% was shown as "100%".
- **Benchmarks: measured with the default settings, six replays per task.** The README and docs/benchmarks.md said "default settings", but `experiments/run.py` trained with lower thresholds of its own (500 training rows, not 1,000; 5 per label, not 50; 200 calibration rows, not 500; 300 requests in shadow, not 1,000), and each number was a single run. Answered locally by the end, as means of six replays with the defaults: 66.4% (Banking77), 71.9% (CLINC150), 79.3% (AG News), 20.0% and 25.5% (TweetEval), at 98.8% to 99.3% agreement. The single runs published before gave 61.7%, 65.1%, 74.2%, 19.3% and 21.3%, with the first local answer after about 1,400 requests; with the defaults it comes after about 3,500.
  - `run.py` now uses the product's defaults; `--early` brings the old thresholds back, for the older measurements on that page that used them.
  - `experiments/bench.sh` runs six seeds per task (`SEEDS`), several at a time with `JOBS`. The results chart is drawn from the same replays. `experiments/noul_replay.py` takes `--embeddings` too.
- **Docs: corrected claims.**
  - A Jev version change: docs/compatibility.md said a model trained on Jev 1.13 would differ from 1.14 on about 5% of requests, over the 2% budget. That is how often the two versions differ from each other. Ten such models differed from 1.14 on 1.0% of requests, at most 1.9% (`experiments/version_change.py`). The default still starts over, as before, because nothing has checked a model against the new version when it arrives.
  - TypeSafe's terms: the clause on training is §3.3(b) in the agreement of December 17, 2026 (was §2.3(b)), and suspension is §7(a) (was §6(a)). The wording quoted is unchanged.
  - Warm-up: a question's first local answer comes after about 3,500 requests with the default settings. The calculator said 2,500 and the cost guide "about a thousand".
  - The cost guide put a Banking77 request at $56 per million. It is about 1,700 tokens, $71 per million.
- Docs: **shared tenancy is for callers that trust each other.** Security audit run 5's finding 9 is not fixed, by decision, and the docs now say what it means: in the default shared tenancy, a caller who is alone on a new question while it warms up can make its local answers wrong for the callers after it, and the audit doesn't always catch it. Measured with `experiments/shared_warmup.py` (a stand-in encoder and teacher, every setting at its default): 15–16% wrong answers for the next 5,000 honest requests against a 2% budget, falling to about 1% after the drift check's fallback if the attacker stops, and staying at 3–8% while it sends 80% of the question's traffic. Use `per_key` or a tenants map for callers that don't trust each other (docs/security.md, run 5; docs/proxy.md, "Tenancy").

## 0.6.3 — 2026-12-14

The models jevstiller ships are now downloaded at a pinned commit, the one the benchmarks measured, so a change to a model's repo on the Hugging Face Hub can't change what runs. A new setting, `audit_calib_fraction`, sends more audited requests to calibration; at `1.0`, benchmark replays answered more locally, but the default is unchanged. Also: Dependabot proposes updates to the Python packages.

- **New setting: `audit_calib_fraction`.** The share of audited requests that goes to calibration rather than training (`Config.audit_calib_fraction`, `[engine] audit_calib_fraction`). By default it follows `calib_fraction` (20%), as before, so nothing changes unless it's set. After a task's first student is promoted, audits are its only new calibration rows. At `1.0`, replays of the five benchmark tasks gained 2.2 ± 0.7 points of held-out coverage on average and made fewer Jev calls on four of them; CLINC150 made about 4% more (docs/benchmarks.md, "Audited rows in calibration"). Agreement stayed within the bound. Values outside 0 to 1 are refused. Issue 61.
  - Public API: `Config` has the new field, after `calib_fraction`.
  - Counting deferred rows in calibration too, weighted by their chance of reaching Jev (issue 61's first proposal), was measured and not adopted: it covered less than today's rule until about 50,000 requests after promotion (`experiments/ipw_calibration.py`).
  - `experiments/run.py --audit-calib-fraction` sets it; `--embeddings DIR` replays from text embeddings computed once by `experiments/embed_cache.py`, with the same results.
- **Dependabot for the Python packages.** Once a month, after a week's wait, Dependabot proposes updates to `uv.lock` (the packages the Docker image installs) and to the hash-pinned build tools, as it already did for the website and the workflows. The minimum versions in `pyproject.toml` stay as they are. A change to the build tools alone now rebuilds and tests the image in CI too. Security audit run 4 open item; issue 58.
- **Models are downloaded at a pinned commit.** Each model jevstiller ships (the `small`, `base` and `large` text encoders, ONNX and PyTorch, and the image models) is fetched from the Hugging Face Hub at a fixed commit, the one the benchmarks measured, rather than from its repo's main branch, which its owner can change at any time. The pins are today's main branches (one image model, `clip`, has had a README-only commit since), so the files and encoder ids are the same and trained models carry on. A model named with `onnx:<repo>` or `torch:<model>` still follows main. Security audit runs 4 and 5 open item.
  - With `HF_HUB_OFFLINE` set, the cache must hold the pinned commit. One filled by jevstiller or the Docker build does; one filled with `hf download` from a main branch that has moved since doesn't, and the server stops at start naming the model, as it does for a missing one.

## 0.6.2 — 2026-12-13

Installs that held onnxruntime back could fail to start the default encoder: 1.16 doesn't load on current Linux (glibc 2.41 and later), and 1.17 to 1.18.0 don't load next to numpy 2. Jevstiller now requires onnxruntime 1.19 or later; a plain install and the Docker image already had a newer one. Also: settings refuse `nan` and `inf`.

- **onnxruntime 1.19 or later.** onnxruntime 1.16's x86-64 Linux wheels need an executable stack, which glibc 2.41 and later refuse (Debian 13 and the official `python` images built on it, Fedora 42, Ubuntu 25.04 and later, GitHub's `ubuntu-latest`). There `import onnxruntime` failed ("cannot enable executable stack as shared object requires"), so the default encoder couldn't start. 1.17 is the first release without it, but 1.17 to 1.18.0 were built for numpy 1 and still accept numpy 2, which a resolver picks unless something holds numpy back, and then fail at import too ("_ARRAY_API not found"). 1.19 is the first built for numpy 2.
  - A plain install already got a newer onnxruntime (1.23.2 on Python 3.10, the newest on 3.11 and later), and so do `uv.lock` and the image. This affected installs that held onnxruntime back on Python 3.10 to 3.12, and CI's `lowest` job, which installed 1.16.0: no test loads ONNX Runtime for real, so it still passed.
  - 1.17 and later need glibc 2.27 or later, and macOS 11 or later. On older systems (CentOS and RHEL 7, Amazon Linux 2, macOS 10.15) pip fell back to 1.16.3 with numpy 2, a pair that doesn't work either (on Amazon Linux 2, Python crashed loading it). There `pip install jevstiller` now finds no onnxruntime and fails. The Docker image doesn't depend on the host's glibc.
  - The other compiled floors don't need an executable stack: numpy 1.24, tokenizers 0.15, Pillow 10 and backports-zstd 1.0, on x86-64 and ARM64.
- **Settings refuse `nan` and `inf`.** `validate()` now refuses `nan`, `inf` and `-inf` in every numeric (float) setting, naming the setting, whether it comes from the config file, the environment or a flag. `nan` passed the `< 0` checks, so `max_encoder_wait_ms`, `admit_window_s`, `max_body_mb` and `upstream_timeout_s` accepted it (security audit run 4 open hardening item).

## 0.6.1 — 2026-11-30

Requests that `typesafe-sdk` 0.7.5 and later compress (bodies of 1 KiB or more) are now learned: the proxy forwarded them unread, so their tasks never answered locally. Also the two items the fifth security audit left open: tasks about images after a restart without images, and one rule for models and the network in the Docker image.

- **Compressed requests are learned.** `typesafe-sdk` 0.7.5 and later send request bodies of 1 KiB or more with `Content-Encoding: zstd` (always on Python 3.14, and with the SDK's `zstd` extra before). The proxy read every body as JSON, so these requests were forwarded as `not_understood`: Jev answered them, but their tasks never learned and nothing was answered locally. Callers with short requests, an older SDK, or Python 3.13 and earlier without the extra were not affected. This affects every earlier release.
  - The proxy now decodes a zstd body and reads that. Jev still gets the caller's bytes, compressed as they were sent. Image requests (multipart bodies) are read the same way.
  - A body is decoded only up to the size it could have had uncompressed: `max_body_mb`, or `max_image_body_mb` for an image request whose compressed body is itself above `max_body_mb`. So a small body can't expand into a large one.
  - Anything else compressed goes to Jev unread, counted as `jevstiller_unrouted_total{reason="content_encoding"}`: another coding, more than one frame, bytes after the frame, a frame that needs a window above 8 MiB (zstd's levels 20 to 22), or a body that decodes to more than the limit.
  - New dependency on Python 3.13 and earlier: `backports-zstd` (zstd is in the standard library from 3.14).
  - `uv.lock` and the image move to `typesafe-sdk` 0.7.5, so the tests run the SDK that compresses. Tests in `tests/test_request_encoding.py`.
- **Admin API: tasks about images after a restart without images.** The calls that load a task (`status`, `versions`, `train`, `promote`, `rollback`) answered 500 for a task about images once the server had restarted with images off, or without `jevstiller[images]`. They now answer 409 with the reason. `admin tasks` lists each task's `modality`, and why it can't load (`unavailable`); the status page shows "images off". The task's settings can still be changed, and it can be deleted. Open item of security audit run 5; tests in `tests/test_audit_run5.py`.
- **Docker: one rule for models and the network.** An image with a model baked in never contacts the Hugging Face Hub, so every model it runs with must be baked in (docs/deploy.md, "Models and the network", which also covers hosts that can reach only Jev). `HF_HUB_OFFLINE` followed `PRELOAD_ENCODER` alone (open item of security audit run 5):
  - A model the server is set to use but can't have (not in the cache, with `HF_HUB_OFFLINE` set or the Hub out of reach) now stops it at start with a message that names the model and the build argument that bakes it in, instead of the hub library's "check your connection" traceback: another text encoder, or images with an image encoder that isn't baked in. This applies to pip installs too. So does an image encoder that can't run on the host (no ONNX export, no CUDA), which raised a traceback. Images on an image without Pillow already stopped with what to install; that message now names the build arguments too.
  - `PRELOAD_IMAGES` without `PRELOAD_ENCODER` stops the build. Such an image couldn't start: it ran online, and the runtime user couldn't write the text encoder it downloaded into `/models` (a `PermissionError` traceback).
  - `deploy/smoke_test.py` reads what an image has baked in and checks each case: ready with no network with each model it has, and a clear stop for one it lacks. CI also builds and checks the image with the image encoder baked in. The mock Jev is passed as source rather than mounted, so the test runs against any Docker daemon.

## 0.6.0 — 2026-10-31

Questions about images can now be learned and answered locally (experimental, off by default). Also fixes from the fifth security audit, several of which affect earlier releases, and text encoders that handle 1.9–3× as many texts a second under load.

- **Security audit run 5** (docs/security.md): 5 medium and 4 low findings, all fixed except one low (see the open item). Regression tests in `tests/test_audit_run5.py`. These affect released versions:
  - **The audit kept running only while a task stayed loaded.** Every engine load restarted the audit and calibration draws from public values, so a task reloaded before each request (more active tasks than `max_loaded`, or another tenant cycling 64 questions) was never audited, never fell back on drift and never had a new student judged. The draws now continue across reloads, and in the server they are keyed with the deployment salt, so callers can't compute them. Replays (no hash key) draw as before.
  - **One bad text no longer fails its whole encoder batch.** A lone surrogate (`"\udc80"`) in one request's state made the tokenizer raise, and every concurrent request in the batch, from any caller, lost its local answer and training row. A failed batch is now encoded call by call, and lone surrogates are replaced.
  - **A student trained with another encoder isn't served.** After an encoder change (`small` → `base`, or `images = "auto"` on a host that gained or lost its GPU) trained tasks silently stopped answering locally and learning. Such a student is now dropped at load and the task learns again (an `encoder_changed` event); promote and rollback refuse it.
  - **`Connection: authorization`** no longer drops the bearer the proxy takes the caller's identity from.
  - **Large-body slots** are taken once more than `max_body_mb` has arrived, not on the declared length, and every request body must arrive within the new `[proxy] body_timeout_s` (120 s; 408 otherwise). 16 connections that sent only headers held every slot.
  - Image support, new in this release, was hardened before it shipped: requests the proxy and Jev could read differently are forwarded (an ambiguous boundary, an asset with both `part` and `data_base64`, bytes after an image's end); image bodies are read only for keys Jev has accepted, two at a time; JSON with more than 50,000 items, and PNGs with too many chunks before their pixels, are refused before any work; Pillow tries PNG and JPEG only; malformed image requests are forwarded instead of a 500.
  - Python API: `ProxySettings` gains `max_image_reads` and `body_timeout_s`.
- **Questions about images can be learned (experimental, off by default).** Jev 1.14 accepts images; until now the proxy only forwarded them.
  - With `[encoder] images = "auto"` (or `--images auto`, `JEVSTILLER_IMAGES`) and `pip install "jevstiller[images]"` (plus `jevstiller[gpu]` on a GPU), a question about one image becomes an image task and is answered locally once trained, under the same guarantee.
  - In scope: one image per request, as the whole state or one top-level field of it, referenced nowhere else, with `choice` and yes/no questions. Everything else goes to Jev unchanged (`jevstiller_unrouted_total{reason="image_scope"}`, and `image_invalid` for requests Jev would refuse).
  - `auto` picks the best overall of eleven encoders compared on Jev's answers, SigLIP so400m, on a GPU (PyTorch, ~33 ms an image on an RTX 3090), and SigLIP B/16 on CPU (ONNX, ~130 ms on 4 cores), where so400m would be slower than Jev. Any of `siglip-so400m`, `siglip-384`, `siglip-large`, `siglip`, `clip` or `onnx:<repo>` can be named instead. The image encoder has its own queue, so image traffic doesn't slow text tasks.
  - The proxy checks each image against Jev's rules before answering locally, decodes nothing before checking its header against Jev's limits, and never stores image bytes: a row keeps the image's SHA-256 and its embedding.
  - Docker: `--build-arg EXTRAS=images --build-arg PRELOAD_IMAGES=siglip`.
  - `jevstiller[gpu]` now needs transformers 4.37 or later (the first with SigLIP). Images are preprocessed in Pillow, so torchvision isn't needed.
  - Python API: `TaskManager(image_encoder=...)`, `route(..., modality="image")`, `TaskInfo.modality`, `Routing.modality`, `jevstiller.encoders.load_image_encoder`, `image_choice` and `IMAGE_MODELS`.
- **More local answers per second under load.** The text encoders cut each call into batches in arrival order, each padded to its longest text, so short texts were padded to the long ones beside them, and throughput fell as load rose. They now sort each call's texts by length, and the ONNX encoder on CPU uses batches of 8 instead of 64 (64 still on CUDA). With bge-small on CPU, the encoder handles 1.9–3.0× as many texts a second on real text at 64–256 concurrent callers (Banking77: 97 → 236 at 256 callers), 1.1–1.4× at 16, and 1.0–1.7× on `load.py`'s synthetic text. Embeddings are the same. New `benchmarks/encoders.py` measures it (docs/benchmarks.md, "The encoder under concurrent callers").
- Docs: the README's "TypeSafe's terms" section adds a fourth reason the clause doesn't fit: the proxy never sends Jev a request the caller's code didn't make, so every answer it learns from was asked for, paid for and used by the caller. There is no training traffic.

## 0.5.3 — 2026-10-22

Security: the proxy no longer trusts the root of eMudhra's compromised intermediate CA keys when it connects to Jev (certifi 2026.10.19). The image is rebuilt on Debian's fixes and no longer contains pip. Also a metric for image traffic, and new docs: comparison pages, a savings calculator and re-measured benchmarks.

- **Security: certifi 2026.10.19 or later.** The proxy checks Jev's TLS certificate against certifi's CA bundle. Before 2026.10.19, that bundle trusts "emSign ECC Root CA - G3".
  - The private keys of eight eMudhra intermediate CAs under that root turned out to be public (2026-10-17; GHSA-6q48-6c7w-9gw2).
  - Anyone on the network path between the proxy and api.typesafe.ai could have posed as Jev. They would have seen callers' keys and request text, and could have returned answers that the students learn and keep serving. No attack is known.
  - `pyproject.toml` now requires `certifi>=2026.10.19`, and the lock and the image have it. A test checks what the proxy's upstream client trusts.
  - **Until you upgrade:** mount certifi 2026.10.19's `cacert.pem` into the container and set `SSL_CERT_FILE` to its path.
- **Image:** rebuilt on Debian's fixes for ca-certificates (DSA-6572-1, the same eMudhra roots) and xz-utils (DSA-6549-1).
  - **It no longer contains pip.** The server never ran it, and pip 25.0.1 brings its own CA bundle and has advisories of its own. To add packages, build your own image from `python:3.12-slim` with `pip install jevstiller`.
  - `deploy/smoke_test.py` checks that neither CA bundle in the image (certifi's, the system's) trusts the compromised roots, and that there is no pip.
- Release pipeline: pypi-publish 1.14.3 and BuildKit 0.34.1, which no longer trust the eMudhra keys, and the newest Node 22 (22.23.4, 2026-10-21 security release) for the website.
- `truststore>=0.10.5`, which the Python API's `JevTeacher` uses through typesafe-sdk. Before 0.10.5, concurrent TLS handshakes could turn certificate checks off on macOS and Windows (GHSA-pmqj-r2x2-vx88). Linux and the image weren't affected.
- The lock and the image move filelock to 4.2.4. It had 18 advisories on 2026-10-17, all needing another local user who can write to the lock directory. Jevstiller doesn't use filelock itself; huggingface_hub does.
- Docs: the GPU build now suggests a current CUDA image and an `apt-get upgrade`. The image it suggested was last updated in April 2024.

- Docs: **benchmark numbers re-measured with the default settings.**
  - The published numbers were measured with `rare_classes = "wait"`, the default until 0.3.4. Since 0.3.4 the default `defer` lets a task's first student train sooner, and it ends lower.
  - Held-out coverage: Banking77 71.9% → 61.7%, CLINC150 69.0% → 65.1%, AG News 80.2% → 74.2%, TweetEval sentiment 22.2% → 19.3%, TweetEval offensive 24.1% → 21.3%. Agreement stays at 98.8–99.75%.
  - Over the whole stream Banking77 answers more locally than before (50% against 40%), because its first student comes at 2,000 messages instead of 5,000.
  - The README, `docs/benchmarks.md` (with a new "Rare classes: defer or wait" section), the guides, the savings calculator, `AGENTS.md` and `llms.txt` now use these numbers, and `bash experiments/reproduce.sh` gives them.
- Docs: **Jev 1.14 tested** (docs/compatibility.md, docs/benchmarks.md).
  - The wire format is unchanged, and recorded 1.14 answers are part of the test fixtures.
  - On Banking77, 1.14 gives the same answer as 1.13 on 95% of messages, so a 1.13 student can't serve 1.14. The default `teacher_change = "fallback"` handles this: after `jev-latest` moves, each task answers from Jev for at least about 3,500 requests.
- `CITATION.cff` and `.zenodo.json`: citation metadata for GitHub's "Cite this repository" and for archiving releases on Zenodo. A test keeps the cited version equal to `pyproject.toml`'s.
- Website: a [savings calculator](https://jevstiller.pages.dev/calculator/). Requests a day, tokens per request and the closest benchmark task give the monthly Jev bill with and without the proxy, the calls that never reach Jev, the time spent waiting, the warm-up and the agreement bound. Every constant has its source.
- Website: schema.org structured data. A `SoftwareApplication` block on the landing page, a `TechArticle` block on every docs page (title, description, canonical URL, last-updated date), and `FAQPage` on the guides.
- **Metric:** `jevstiller_unrouted_total{reason}` counts `/v1/systemone` requests forwarded without routing or recording. `reason="images"` shows how much image traffic (Jev 1.14) passes through the proxy. The other reasons were only in the access log.
- Docs: three comparison pages, [Jevstiller vs stuntd](docs/compare/stuntd.md), [vs TRACER](docs/compare/tracer.md) and [vs Distil Labs and cloud distillation](docs/compare/distil-labs.md), each with a side-by-side table, where the other project goes further, and sources pinned to a commit. The README's "How it compares" now covers TRACER and links to them.
- Docs: the two guides lead with TypeSafe's published facts (price, context limits, what a 429 and a 529 mean, the SDK's retry defaults) and end with a FAQ, which the website also emits as FAQPage structured data.
- Docs: TypeSafe's models page no longer publishes rate-limit figures (limits are per organization, in the developer console). The guide, the "when to use it" page and the landing page said otherwise; the earlier figures are kept as dated history.

## 0.5.2 — 2026-10-17

Jev 1.14 compatibility: requests with images, up to Jev's own 32 MiB limit, are forwarded instead of refused above 4 MiB. Also new docs: TypeSafe's terms, two guides, and `AGENTS.md`.

- **Image requests (Jev 1.14) are no longer refused above 4 MiB.**
  - Jev 1.14 (2026-10-14) accepts images, experimentally, behind the `TypeSafe-Danger-Zone-Images: true` header, in bodies up to 32 MiB.
  - The proxy forwarded image requests, but answered any body over `max_body_mb` (4 MiB) with a 413 that Jev would have answered: one large PNG was enough.
  - `POST /v1/systemone` with that header may now send up to `max_image_body_mb` (32 MiB, `[proxy]`). These requests are forwarded unchanged and never parsed or learned from.
  - At most `max_large_bodies` (16, `[proxy]`) bodies above 4 MiB are held at once. More get a 503 with `retry-after: 1`, which the SDK retries (`jevstiller_rejected_total{reason="large_bodies"}`).
- The access log gives image requests `reason: "images"` (they were `not_understood`).
- Python API: `ProxySettings.max_image_body_bytes` and `ProxySettings.max_large_bodies`.
- Docs: what Jev 1.14 changes ([compatibility](docs/compatibility.md), [coverage](docs/coverage.md)).
  - Image and `box` requests are forwarded.
  - `jev-latest` is announced to move to `jev-1.14.0` about a week after 2026-10-14. Expect the local share of `jev-latest` tasks to drop until their new students pass shadow.
- Docs: **TypeSafe's terms**. A README section (and a page on the website) quotes the clause of TypeSafe's Master Customer Agreement that restricts training on Jev's output, gives the project's reading, and asks users to decide for themselves.
- Docs: two guides, [Cut your Jev API bill](docs/guides/cut-jev-cost.md) and [Jev rate limits and 429s](docs/guides/jev-rate-limits.md).
- For AI assistants: `AGENTS.md` (when to suggest Jevstiller, how to set it up, what to ask the user; plus notes for working on this repo), and `llms.txt` / `llms-full.txt` on the website.

## 0.5.1 — 2026-10-10

Fixes for the fourth security audit (docs/security.md, "run 4"). No finding exposed keys, other tenants' data or the admin API.

**Upgrading:**
- **An `upstream` URL with credentials (`https://user:pass@host`) now stops startup.** httpx sent them as Basic auth in place of every caller's key. Callers bring their own keys; put a gateway's credentials in a header it adds itself.
- **A `[tasks."<key>"]` override that the task can't take now stops startup** (a `confidence_floor` for a yes/no task), instead of being saved and leaving the task unable to load.
- The admin CLI uses the local server's admin token only when no `--url` / `JEVSTILLER_ADMIN_URL` is given. Pass `--token` (or `--token-file`) with `--url`.

**Fixes:**
- **Disk (Medium).** Stored text was cut at 32,768 characters, about 128 KiB per row in 4-byte characters, and a caller with an accepted key could fill the volume with requests the student answered locally, at no cost at Jev. Stored text is now cut at 8 KiB of UTF-8, still past what any encoder reads. With less than `min_free_disk_mb` (1 GiB) free on the store's volume, new rows keep no text, so a volume can't fill with it.
- **A confidence floor on a yes/no task** was saved before it was rejected: the task stopped answering locally, and after a restart it dropped out of the index, so text retention and tenant deletion skipped its stored text. Changes are now checked before they are saved, and a task file that can't be loaded is still covered by text retention and `delete-tenant`.
- **Admin changes and loads, deletes:** a cut-off, floor, target or mode change made while the task's engine was loading was saved but never applied (a yes/no task's student kept answering at the old cut-off); one racing a delete, or the janitor's own write, could bring the deleted task back after a restart. Task changes, loads and deletes now take the same per-task lock. A change to a task deleted meanwhile is a 404.
- **Admission:** one caller sending new questions could flush every tenant's admission counts, so nobody's new questions became tasks. A caller now holds at most a tenth of the table.
- **Forwarding:** a caller's `Accept-Encoding: br` or `zstd` could come back as a still-compressed body without its `Content-Encoding`. The proxy now asks Jev for gzip or deflate, which it always decodes. Headers named in `Connection` are no longer forwarded either way, and repeated response headers (`Set-Cookie`) are no longer merged.
- **Yes/no criteria spelled differently** (`{}`, `{"true": null}`, none) are one group per request, not one each: they were counted, stored and drawn once per spelling.
- A teacher confidence that isn't a number counts as below a confidence floor in the audit, as it already did in calibration.
- **Python API:** `Config.min_free_disk_mb` (1024); `Admission(max_per_caller=...)` (default a tenth of `max_tracked`) and `Admission.observe(..., caller=...)`.
- **Website deploy:** the job holding the Cloudflare token no longer runs the site's npm dependencies. The site is built in a job without secrets, and the deploy job installs only wrangler, from its own lockfile, with install scripts off. Dependabot waits 7 days before proposing a new npm release.

## 0.5.0 — 2026-10-08

Yes/no (`noul`) questions are now answered locally too, not just `choice` questions.

**Upgrading: yes/no questions are now answered locally, by default.** Until now the proxy forwarded every `noul` question to Jev. From this release a repeated `noul` question becomes a task like a `choice` question does, and once its student has trained and passed its checks, the proxy answers it. Read this before upgrading if your services ask `noul` questions:

- **The default assumes your code compares the probability with 0.5.** "The same answer as Jev" for a number means the same side of a cut-off, and the proxy can't see which cut-off your code uses. If it is not 0.5, set it: `[manager] noul_cutoffs = [0.8]` (or `JEVSTILLER_NOUL_CUTOFFS=0.8`), or per task with `jevstiller admin cutoffs <key> 0.8`. With the wrong cut-off, local answers are only guaranteed to be on Jev's side of 0.5, not of yours.
- **If your code has three outcomes** (no / send to review / yes), give the two edges: `noul_cutoffs = [0.4, 0.6]`. Requests Jev would put in the band go to Jev.
- **If your code uses the probability as a number** (a score, a ranking, several cut-offs), turn it off: `noul_cutoffs = []` (or `JEVSTILLER_NOUL_CUTOFFS=none`). A local answer returns the student's own probability; only its side of the cut-off is covered. A tolerance on the value itself is planned.
- **Nothing changes for `choice` questions,** and a request that mixes question types is still answered locally only when every question in it can be.
- **Going back:** this release writes `kind` and `cutoffs` into each task's `task.json`, which 0.4.x can't read. Take a backup (`jevstiller backup`) before upgrading if you may need to return.

- **Yes/no (`noul`) questions.** A `noul` question is a two-class task trained on Jev's probability; the student answers with its own probability in Jev's shape, `{"type": "noul", "noul": 0.93}`.
  - **The contract:** you set the cut-off your code uses (`noul_cutoffs`, default `[0.5]`; at or above it is yes). `target_agreement` then bounds how often a local answer falls on the other side of it than Jev's, with the same calibration, shadow test and audit as for `choice`. Two numbers make an unsure band with three outcomes.
  - **Measured** on Jev's recorded answers to four yes/no questions (docs/benchmarks.md): replayed through the loop, 98% of held-out requests answered locally where Jev is decisive (a news topic, a rare intent) and 22–36% on noisy tweet questions, at 98.75–99.70% agreement with Jev's side of the cut-off. Offline over ten splits per question and eight contracts, the 2% budget held in 316 of 320 runs. Against live Jev, 71% of the last 500 of 6,000 requests were answered locally.
  - **Settings:** `[manager] noul_cutoffs`, `[tasks."<key>"] cutoffs`, `jevstiller admin cutoffs <key> 0.8` or `0.4,0.6`, `POST /jevstiller/v1/tasks/{key}/cutoffs`. Changing a task's cut-offs stops its local answers until a student calibrated for the new ones has passed shadow.
  - **Python API:** `Task.noul(name, instructions, criteria=None, cutoffs=0.5)`; `TaskManager(noul_cutoffs=...)`, and `kind="noul"` on `classify` / `route` / `resolve`; `Jevstiller.set_cutoffs`; `Status.kind` and `.cutoffs`; a teacher answers a noul task with `probs={"false": 1 - p, "true": p}`. `JevTeacher` asks Jev a `Noul` question for such a task.
  - A first student for a yes/no task can train while one side is still rare (`rare_classes = "defer"`): answers on that side go to Jev until it has enough examples.
  - `experiments/record_noul.py`, `noul_curve.py` and `noul_replay.py` record and reproduce the measurements.
- Docs: **[Coverage of Jev's API](docs/coverage.md)**, item by item: what is answered locally (repeated `choice` questions on short text), what is forwarded (`noul`, `score`, mixed requests, long states past 256 tokens) and what this design cannot answer (questions that change per request). The README and benchmarks quote TypeSafe's current rate limits (80 requests/s); the JavaScript SDK is listed as untested.
- **The status report no longer suggests a setting you already have.** While a first student waits because fewer than two classes have enough samples, the report says so. It used to suggest `rare_classes='defer'`, the default since 0.3.4.
- Docs: a 12-hour soak of 0.4.0 (4.3 M requests, 0 errors, RSS 300–445 MB, drift at hour 6 recovered by itself) in docs/benchmarks.md; the README's memory line quotes it.
- **Docs brought up to date with 0.4.0:**
  - DESIGN.md §5 and §7.5 still described the threshold and out-of-distribution rules from before 0.2.0's correction.
  - DESIGN.md §3 and the website's "When to use it" led with Jev's rate limit, although one key sustained 190 requests/s against a published 20/s (docs/benchmarks.md).
  - Also corrected: `/readyz`'s checks, the metrics list, the environment variable for `[encoder] spec`, the Docker `EXTRAS` argument, the development setup, and a heading lost from docs/benchmarks.md.
  - DEPLOYMENT_PLAN.md now lists what came after the plan and what is next.

## 0.4.0 — 2026-09-27

The agreement guarantee can now cover a caller's confidence check, not just the label.

**Upgrading from 0.3.x:**
- **Nothing changes until you set a floor.** Existing tasks have none after the upgrade, and `[manager] confidence_floor` applies to new tasks. Set an existing task's floor with `jevstiller admin floor <key> 0.6` or `[tasks."<key>"] confidence_floor`; it retrains once for it.
- **Python API:** a local answer's `Result.confidence` is now Jev's definition. If your code compares it with a threshold tuned on the old values, retune it. With K classes, the new value is `(K·top − 1)/(K − 1)` for the old value `top` (2 classes: 0.8 becomes 0.6). The proxy's responses are unchanged.
- **Data directories** from 0.3.x work as they are. 0.4.0 writes a `confidence_floor` field into each task's `task.json` and into new routing policies, and 0.3.x can't read those. To go back, restore a backup taken before the upgrade (docs/compatibility.md).
- **License:** Apache 2.0 from this release on. 0.3.4 and earlier stay under MIT.

- **The guarantee can cover your confidence check too: `confidence_floor`.** Jev's docs suggest treating a low-confidence answer as unsure, for example sending it to review. Until now only the label was covered.
  - **The problem:** the local model answers only when it's confident, so a local answer never reports a low confidence. Its confidence is its own number, and on the same request it runs lower than Jev's 80–90% of the time. With a check at 0.6, 8–37% of the requests Jev would have flagged came back confident, depending on the task. Counting a different label or a lost flag, the caller's outcome changed on more than 2% of requests in 20 of 25 benchmark splits, while the label bound held in all 25.
  - **With a floor** (per task: `Task.confidence_floor`, `[manager] confidence_floor` for new tasks, `[tasks."<key>"]`, `jevstiller admin floor <key> 0.6`, `POST /jevstiller/v1/tasks/{key}/floor`):
    - A local answer also counts as disagreeing when Jev would have answered with less confidence than the floor, in calibration, the shadow test and the audit. So `target_agreement` covers the caller's unsure decision.
    - Local answers report at least the floor, so your check keeps them.
    - Requests Jev would be unsure about go to Jev, and its own confidence comes back.
  - **The cost** is coverage. On the five benchmark tasks it was 4–12 points at a floor of 0.6 and 10–19 at 0.8 (`experiments/confidence_floor.py`, docs/benchmarks.md).
  - **Changing a task's floor** trains a student calibrated for it at once. Production keeps serving as it was calibrated until the new one passes shadow; the status report says so.
  - `Jevstiller.evaluate(..., teacher_confidences=...)` counts the same way offline.
  - Tasks without a floor behave as before.
- **A local answer's `Result.confidence` in the Python API is now Jev's definition** (the peakedness of the distribution), as the proxy already returned. It used to be the student's top probability, so the same number meant different things depending on who answered: with 2 classes, 0.8 there is 0.6 in Jev's terms. Routing is unchanged: its threshold and the stored `student_confidence` are still the top probability.
- **The license is now Apache 2.0** (was MIT). It is just as permissive, and adds an explicit patent grant from contributors and a `NOTICE` file that redistributions keep. Releases up to 0.3.4 stay available under MIT.

## 0.3.4 — 2026-09-26

- **Disk use no longer grows with every retrain.** The 24-hour soak's data directory reached 53 GB, 23 GB of it old model versions: every superseded version was kept (~8–10 MB each, 645 in the busiest task). Now only the newest `keep_versions` (default 3) versions of each finished state (superseded, rejected, rolled back) keep their files. Production, the shadow and candidates always stay. Older ones stay listed as `deleted`, and rollback goes back at most that far. Versions an earlier release kept are deleted on each task's first maintenance pass after the upgrade.
- **A retrain waits for 2,000 new Jev answers, not 2,000 new requests** (`min_new_samples`). Requests the student answered counted too, so at 97% answered locally a busy task retrained every ~2 minutes on ~60 new answers, each time storing a new version. Drift and teacher changes still retrain at once. The count is an index seek, so it costs the number of new answers.
- **Stored requests are bounded too.** Each maintenance pass deletes the rows nothing reads any more:
  - **With a Jev answer:** all but the newest `max_train_samples` (50,000) training and `max_calib_samples` (20,000) calibration rows per teacher lineage. Training and calibration never read more than those.
  - **Answered by the student alone:** all but the newest `keep_local_rows` (new setting, 10,000).
  - **Kept anyway:** a shadow's rows, until it's judged.

  Status totals (requests, who answered, teacher calls and cost) still count deleted rows. A new store hands the space back as it goes. A store from an earlier release is rebuilt once its backlog is gone. A busy task's store now levels off at ~300 MB. On the 24-hour soak's data, everything together goes from 53 GB to 4.3 GB. **After upgrading,** a busy task's backlog is deleted over its first maintenance passes, 20,000 rows at a time. Expect disk I/O for a while: the soak's 6.8 million rows took 18 minutes.
- Docs: `calib_fraction` is a draw per request (since 0.3.0), not per text; the disk sizing in docs/deploy.md was low (~2 KB per request, no version growth).
- **`rare_classes` defaults to `"defer"`.** A task whose teacher never uses one of its labels used to wait for that label forever before training its first student (the benchmark's CLINC150 run: Jev never answered `reminder_update` in 12,000 messages). Now the loop trains once the other thresholds are met and keeps forwarding any request the student would label with a class that is still below `min_samples_per_class`. Set `rare_classes = "wait"` for the old behaviour.
- **Reproduce the headline result without an API key.** `bash experiments/reproduce.sh` replays Banking77 against Jev's recorded answers, which now ship with the repository (`experiments/cache/banking77.jsonl.gz`), and prints the numbers next to the published ones. `experiments/run.py` has a `--teacher cached` mode for it, and `experiments/record_answers.py` records a complete cache for a dataset.
- **Replays are reproducible.** The per-request train/calibration split is now seeded from `Config.seed` and the task version instead of the store's file path, so the same replay gives the same result on any machine. Production behaviour is unchanged: the split is still a uniform draw per request.
- `Status.report(events=False)` leaves out the loop events; floats in event lines are rounded to four decimals.
- **The 24-hour soak is written up** (docs/benchmarks.md §Soak): 3.6 million requests, 0.012% errors, memory bounded (peak 654 MB, 308 MB at the end), silent drift at hour 12 recovered without intervention. The README's memory claim now says "bounded" rather than "flat".
- **A benchmark, runnable by anyone**, with results (docs/benchmarks.md §Benchmark): on five public tasks the loop reaches 22–80% coverage at 98.7–99.7% agreement with Jev and matches Jev's accuracy on every task; over 100 random splits the calibrated threshold broke the 2% budget once while the point-estimate rule broke it on 6–12 of 20 splits per task. `bash experiments/bench.sh` records Jev's answers for five public tasks (Banking77, CLINC150, a 20k AG News sample, TweetEval sentiment and offensive), replays each through the loop, runs `experiments/baselines.py` (four threshold rules on identical splits: soft or hard labels × Clopper-Pearson bound or point estimate) and rebuilds the tables at the top of docs/benchmarks.md with `experiments/bench.py`. `experiments/target_curve.py` adds the coverage-vs-target table (what `admin target` buys on each task). `run.py --rare-classes defer` trains when Jev never uses one of a task's labels (CLINC150 needed it). AG News is now read from CSV (the `datasets` import shadowed the local module).
- `examples/race.py`: 200 decisions one at a time, straight to Jev and through the proxy, recorded separately and replayed on one clock: 60.2 s vs 24.7 s (docs/benchmarks.md, `docs/media/race.gif`). The website now links images in docs as the files themselves.
- **The pitch no longer leans on Jev's rate limit.** On 2026-09-26 one key sustained 190 requests/s to Jev for a minute with no 429 (published limit: 1,200/min); TypeSafe says limits adjust dynamically. The README's "Why" now argues from latency (~300 ms per answer at every load, ~15 ms locally), sequential decisions, egress and vendor dependence; the measurements are in docs/benchmarks.md.
- **The README opens with the proxy in front of live Jev.** `examples/proxy_demo.py` is a service that classifies 5,000 real customer messages with the unmodified SDK; recorded through `docker run ... jevstiller` it shows answers moving from Jev (~350 ms) to the local model (~40 ms at 8 concurrent callers) after about 4,000 requests, with no errors (`docs/media/proxy.gif`).
- `examples/quickstart_synthetic.py` starts from a fresh temporary directory on every run.
- Repository: GitHub Discussions for questions and results, a pull request template, links from the issue chooser.

## 0.3.3 — 2026-09-26

- **`jevstiller admin` works next to the server without flags.** When no token or URL is given, it uses the server's own settings: the config file (`JEVSTILLER_CONFIG`), `JEVSTILLER_ADMIN_TOKEN_FILE` and the port. So `docker exec jevstiller jevstiller admin tasks` (or `docker compose exec`, or `kubectl exec`) just works.
- The Kubernetes manifest passes its config file as `JEVSTILLER_CONFIG` instead of `--config`, so `kubectl exec ... jevstiller admin` finds the same settings.
- Website: the getting-started page has install tabs (Docker, Compose, Kubernetes, pip), a "check it works" step with the expected output, and a screenshot of the status page.

## 0.3.2 — 2026-09-26

- **One install command.** `pip install jevstiller` now includes everything most people need: the proxy, the default encoder (ONNX Runtime, CPU) and the Jev adapter. On a GPU machine, `pip install "jevstiller[gpu]"` adds PyTorch, which is used automatically when CUDA is available. ONNX Runtime is required only on platforms it ships for (x86-64 and ARM64); elsewhere `jevstiller serve` says what to do.
  - The `[server]`, `[onnx]`, `[jev]`, `[torch]` and `[all]` extras still work (the first three are now empty, the others mean `[gpu]`).
  - `[gpu]` used to mean ONNX Runtime for CUDA, which can't be installed next to the CPU ONNX Runtime; it now means PyTorch.
  - The Docker image's `EXTRAS` build argument defaults to nothing; a GPU image uses `EXTRAS=gpu`.

## 0.3.1 — 2026-09-25

- **`pip install jevstiller` now includes the proxy.** Its dependencies (Starlette, uvicorn, httpx, anyio, h11) are part of the plain install. Before, `jevstiller serve` failed with `No module named 'uvicorn'` unless you had installed `jevstiller[server]`. The `server` extra still exists (empty), so existing install commands keep working.
- **For the default encoder, install `jevstiller[onnx]`.** Without it, `jevstiller serve` and `load_encoder` now say so (`pip install "jevstiller[onnx]"`, or use `--encoder hash`) instead of failing with a traceback.

## 0.3.0 — 2026-09-25

A status page, a defined public Python API, and the fixes from a third security audit, including two in the checks behind the agreement guarantee.

**Upgrading from 0.2.0:**
- **Settings:** a blank `JEVSTILLER_*` value, an empty `JEVSTILLER_CONFIG` or `--config ""`, and a list of only commas now stop startup. Use `none` to clear a value.
- **New-task quota:** each API key may create at most `max_new_tasks_per_key` (100) new tasks per `admit_window_s` (24 h). Raise it, or set `none`, if one service legitimately starts more.
- **Readiness:** `/readyz` no longer includes `data_dir_writable`; watch `jevstiller_data_dir_writable` instead.
- **Python API:**
  - code that imported internal modules must import from `jevstiller` (or use the `_`-prefixed module);
  - `Jevstiller`'s options after `data_dir` are keyword-only;
  - `train_pool` is exported from `jevstiller`.
- **Data directories** from 0.2.0 work as they are. Existing rows keep their calibration split; new rows are split per request.

- **Security audit run 3** (2026-09-25; [docs/security.md](docs/security.md)): fixes with regression tests in `tests/test_audit_run3.py`.
  - **The audit now scores what was served.** The drift monitor, the status report and the status page measured agreement by re-scoring the audit window with the current production student, which had since been trained on most of those rows. That overstated agreement (about 1.6x less disagreement with default settings) and could miss a broken budget. The audit now uses each audit row's recorded answer from the version in production.
  - **Calibration is split per request, not per text.** A text that is a large share of a task's traffic could dominate the calibration set and break the bound on the real mix. Existing rows keep their split; new rows are split by an independent draw.
  - **Stored request text is cut to 32,768 characters,** like the encoder's input. It used to be stored whole (up to the body limit), once per task in the request, including locally answered ones. The text hash still covers the whole state.
  - **A per-key quota on new tasks:** `max_new_tasks_per_key` (default 100 per `admit_window_s`), so one caller can't fill a shared tenant's task cap. Beyond it, new questions pass through (`caller_task_limit`). `TaskManager` has `max_new_tasks_per_caller` and `route(..., caller=...)`.
  - **Blank settings stop startup:** an empty `JEVSTILLER_CONFIG` or `--config ""` (it used to skip the file, access controls and all), any empty `JEVSTILLER_*` value, and a list of only commas. `none` still clears a value.
  - **Malformed requests get a 4xx, not a 500 and a traceback:** a non-ASCII Basic credential on the status page is a 401; a URL httpx can't build is a 400. Paths with a backslash, a leading `//`, or a dot, slash or backslash still percent-encoded after decoding (`%2e`, `%2f`, `%5c`) are rejected (400).
  - **A full data dir no longer fails `/readyz`.** Serving goes on when records can't be written, but failing readiness took the only replica out of the Service. The new gauge `jevstiller_data_dir_writable` reports it.
  - **Release builds are hash-pinned end to end.** The build tools come from `build-requirements.txt` (with hashes) and the project is built without build isolation. In the image, every package is installed with `--require-hashes`. `release.yml` builds and uploads in one job with nothing else in it, tests in another, and publishes only if the files' hashes match what the build produced. The 0.2.0 notes said "hash-checked"; that covered the dependencies but not the build tools.
  - **Settings errors never print a secret:** a tenants map written the wrong way round printed the raw key; a token given where its file's path belongs printed the token.
  - `docker build --build-arg PRELOAD_ENCODER=` works: `/models` is writable by the runtime user when nothing is preloaded.

- **A status page** (P5.7) at `GET /jevstiller/status`. Open it in a browser and log in with the admin token as the password (any user name). It shows the share answered locally, each task's state, local share and agreement with Jev against its target, and recent events. It is read-only and cached for 5 s, and it never loads a task. It is HTML-escaped with no scripts (the CSP forbids them), and it is off without an admin token. The JSON admin API still takes only the bearer token.
- **A defined public API** (P7.7). It is what `jevstiller`, `jevstiller.server`, `jevstiller.encoders`, `jevstiller.teachers` and `jevstiller.teachers.jev` export in `__all__`, recorded in `tests/public_api.txt` and checked by a test. Everything else is internal (docs/compatibility.md). For code that imported internals:
  - Internal modules have a leading underscore: `jevstiller.core` → `jevstiller._core`, and likewise `manager`, `store`, `task`, `training`, `scheduler`, `registry`, `calibrate`, `ood`, `student`, `settings`, `admin`, `backup`, `metrics`, `cli`, the encoder and teacher implementations, and the proxy's internals (`jevstiller.server` keeps `create_app`, `ProxySettings`, `KeyRegistry` and `load_salt`).
  - Import from `jevstiller` instead: `train_pool` (was `jevstiller.training`), `State`, `Routed`, `Routing` and `TaskInfo`.
  - `Jevstiller(task, teacher, data_dir, *, encoder=..., config=..., train_executor=..., hash_key=...)`: the options are keyword-only.
  - The engine's methods for the task manager are private: `carry`, `restore`, `training_priority`, `busy`, `footprint_bytes`.
  - The `jevstiller` command and the proxy's HTTP behaviour are unchanged.

## 0.2.0 — 2026-09-25

The drop-in Jev proxy. Point `TYPESAFE_BASE_URL` at `jevstiller serve`, keep your services' own Jev keys, and the proxy learns each repeated `choice` question from Jev's answers, then answers it locally within the agreement budget you set, with a permanent audit to Jev and automatic fallback. First release on PyPI (`pip install "jevstiller[server,onnx]"`) and as a container image (`ghcr.io/tomerglick57/jevstiller`).

**Upgrading from 0.1.0:** existing task directories and sample stores are migrated on open, and stored tasks are re-keyed automatically. `RoutingPolicy.disagreement_ub` now means the per-request bound (versions trained before keep their old numbers). Teacher failures are per item (`TeacherError`, or `errors="return"`).

- **Packaging:** published to PyPI by the release workflow (trusted publishing; the built wheel must pass the test suite first), with the README's links pointing to GitHub. The container image is published to `ghcr.io/tomerglick57/jevstiller` for linux/amd64 and linux/arm64, with build provenance and an SBOM. The image installs dependencies at the versions in `uv.lock`, hash-checked. `deploy/smoke_test.py` checks any image end to end (non-root, read-only, no capabilities, offline start, forwarding, admin API, clean stop), and CI runs it on every image build. Dependabot keeps the pinned actions current.
- **Security audit run 2** (2026-09-25; [docs/security.md](docs/security.md)): 15 findings, all fixed, with regression tests in `tests/test_audit_run2.py`. None exposed keys, other tenants' data or the admin API. Behaviour changes:
  - **Settings are stricter.** Values of the wrong type stop startup (`store_text = "false"` used to mean *true*). So do an empty secret, secret file or access-control variable (an empty `JEVSTILLER_ACCESS_TOKEN` used to switch the token off), `text_retention_days` / `idle_ttl_days` ≤ 0, a non-finite `key_ttl_s`, and `trust_forwarded_for` entries with host bits (`10.0.0.5/24`; uvicorn ignored them). `store_text = false` under `[engine]` now works (either one saying `false` wins). `JEVSTILLER_<LIST>=none` clears a list from the config file. The startup log names the access controls in effect and whether request text is stored. Credentials in `upstream` are redacted in logs and `jevstiller config`.
  - **Encoder backpressure can't latch.** One very large request (or one stalled encode) used to switch local answers off for every tenant until restart. The encoder now sees at most 32,768 characters of a text (model encoders read only 256 tokens anyway), and an idle encoder is never "overloaded". Embeddings of texts longer than that change once.
  - **Admission counts only questions Jev answered.** A caller could create tasks with questions Jev rejects. The request whose answer admits a task is recorded as its first row.
  - **Forwarding never fails with a 500 or leaks a routed task:** header bytes are forwarded raw (a UTF-8 `User-Agent` used to give a 500 and pin the task in memory until restart); any forwarding failure is a 502; `retry-after` is capped at 1 h.
  - **No more crash when a store closes under text retention** (SIGSEGV): retention and admin calls hold the task's engine; admin calls don't count as use of the task.
  - Paths with control characters or an encoded `?`/`#` are rejected (400). They could escape a path prefix in `upstream`.
  - `/readyz` no longer flaps under concurrent probes.
  - Training workers start with forkserver on every Python version (they were forked from the server before 3.14).
  - `jevstiller backup` / `restore` write owner-only files; `jevstiller admin` URL-escapes names and requires the key argument; class names are escaped in `admin status`.
  - Also: no duplicate `server`/`date` headers; `ci.yml` has read-only permissions; `--build-arg PRELOAD_ENCODER=` works; `uvicorn>=0.31`.
- **The agreement guarantee is now sound** (found by a prior-art review, 2026-09-25). The threshold rule used to bound `coverage × UB(disagreement | answered)`, treating the estimated coverage as exact. It kept the widest of ~200 thresholds that each passed at the full `δ`, which has no `δ`-level guarantee. And it chose the OOD cutoff on the same calibration rows. Now:
  - the rate of *answered and disagreeing* requests over all calibration rows is bounded directly (exact Clopper–Pearson);
  - thresholds from a fixed grid are tested strictest-first, stopping at the first failure (fixed-sequence testing, as in Learn Then Test);
  - the OOD cutoff comes from leave-one-out scores of the training reference;
  - shadow judging uses the same loss.
  - `tests/test_calibrate.py` simulates 300 calibration sets and checks that the chosen threshold breaks the budget in at most ~`δ` of them.
  - `RoutingPolicy.disagreement_ub` now means that per-request bound. Versions trained before this keep their old numbers.
- **Connection reuse:** `jevstiller serve` keeps idle connections for 75 s (it was uvicorn's 5 s, the same as httpx's reuse window, and requests in flight were dropped: 37 in 1.15M in the soak). A forwarded request whose pooled connection Jev had just closed is retried once (7 in 1.15M were 502s).
- README: **How it compares**, covering stuntd, Distil Labs, routers, caches, open Jev-compatible models and the research lineage.
- **Phase 6 testing found and fixed:**
  - **Silent drift never recovered.** When Jev changed its answers without changing its model name, a task fell back and then retrained forever on mixed old and new answers; every candidate failed shadow. A confirmed drift (`fallback`) now restarts the training data: training, calibration, shadow and audit read only rows after the event's `since_id`. A replayed silent drift is back to 81% local answers within 2,000 requests and to its old ~96% within ~20,000. The fallback survives a restart; `mode auto` ends it by hand (`fallback_cleared` event). After a teacher change or a drift, the next student waits for the full readiness thresholds on the new data.
  - **Memory grew without bound when tasks load and unload often** (more active tasks than `max_loaded`): 555 MB after 4 minutes and accelerating. A reference cycle (engine → training executor → the engine's priority method) kept every unloaded engine and its arrays until a full garbage collection. The scheduler and training callbacks now hold engines weakly; an unloaded engine is freed at once (tested with the collector off). In the final 40-minute soak (~18 reloads a second and a drift) memory ended at 182 MB.
  - **`max_loaded` didn't hold under a stream of loads.** Only the janitor enforced it, one unload at a time, and it skipped every engine with a maintenance pass merely *requested*, which under steady traffic is nearly all of them. `benchmarks/manager.py` ended up with 505–666 tasks loaded against `max_loaded = 50` (2.7 GB). Now a load that pushes past the cap unloads the least recently used idle engine itself, and only a *running* pass or a pending training job keeps an engine loaded.
  - **glibc heap fragmentation under task churn:** every load starts threads and SQLite connections, spread over up to 8 arenas per core. Resident memory grew ~47 KB per load/unload with Python's own allocations flat. The manager now limits glibc to 2 arenas (unless `MALLOC_ARENA_MAX` is set): 7,365 load/unload cycles held 234 → 300 MB, with serving latency unchanged.
  - **Progress was lost on every reload:** a shadow's sample count restarted (so an often-unloaded task never got its shadow judged), the "rows since last training" counter restarted (a retrain on every reload once a task had `min_new_samples` rows), and the drift-check counter restarted. Versions now record `trained_to_id` and `shadow_from_id`, and the manager carries the in-memory counters across unloads.
  - **Training workers outlived a `kill -9` of the server**, with the forkserver and resource tracker: they never see their job queue close. Each worker now exits within a second of the server's death.
  - A task without a student for its current data (new, or after a teacher change or drift) whose candidate failed retrained every 100 rows. It now waits for 25% more data (at most `min_new_samples`).
  - **Beyond the encoder's capacity, latency grew without bound** (the load test: 15 s p99 at 256 callers with bge-small on CPU, and throughput halved). Requests that would wait longer than `max_encoder_wait_ms` (200) for the shared encoder are now forwarded to Jev unrouted (`overloaded`); `jevstiller_encoder_wait_seconds` shows the backlog. Also, requests that are only forwarded (questions not admitted as tasks) are no longer encoded at all.
  - **Forwarding collapsed beyond ~100 concurrent requests** (~75 req/s at 256 callers). The cause was the single httpx client to Jev: its pool's cost grows with connections × waiting requests. Upstream connections are now split over clients of 16 (`UPSTREAM_POOL`), with each request going to the least busy one: 614 req/s at 256 callers. The same limit in the load generator is why `benchmarks/load.py` spreads its connections over processes.
  - A failure while routing a request from a not-yet-verified key could raise after Jev had already answered; it now forwards Jev's answer unrecorded.
  - At the default `info` level, httpx logged a line per forwarded request next to the access log; it now logs warnings only.
  - **A fit read a task's whole history.** Training time and the training worker's memory grew without bound with a busy task's age (a task with 100k teacher answers a day would hold ~4.6 GB after a month). Fits now use the most recent `max_train_samples` (50,000) and `max_calib_samples` (20,000) rows.
  - A graceful shutdown during a training job left an empty staging directory (removed at the next start anyway); it is now removed.
  - A full disk logged a stack trace per failed batch. Now one line per store per minute, and the new counter `jevstiller_store_dropped_records_total`. Serving continues either way.
- **Tests:** `tests/test_chaos.py` (Jev down, Jev slow, a 429 storm, a full disk, and `kill -9` three times during training with restarts), `tests/test_concurrency_many.py` (16 threads over 12 tasks that unload and reload under load; 300 concurrent async clients through the proxy; every row recorded exactly once), and the drift and reload regressions. **Benchmarks:** `benchmarks/soak.py` (steady traffic through a real server with a silent drift at the midpoint, RSS and local share over time), `benchmarks/load.py` (forward-only, local and mixed traffic at fixed concurrency), `experiments/live_proxy.py` (cold start to local answers through the proxy against live Jev).
- Concurrency: the engine no longer holds a lock across encoding, inference, the teacher call, or the store. 32 callers with a 50 ms teacher went from 19 to ~500 req/s (`benchmarks/concurrency.py`).
- Training moved off the request path: `Config.training` = `background` (default, a worker thread per task, paced by `maintenance_interval_s`), `inline` (old behaviour; used by tests and experiment replays), or `manual` (call `maintain()` / `train_now()`). New `drain()`; `close()` stops the worker.
- `train_executor=`: run training in any `concurrent.futures.Executor`, e.g. a shared `ProcessPoolExecutor`. The job (`training.run_fit_job`) reads the samples from a read-only store connection, fits, scores production, and writes the bundle itself; the registry `adopt()`s the finished directory. Only small objects cross the process boundary.
- `training.train_pool(workers=2, niceness=10)`: a shared, low-priority process pool for `train_executor`. With 5 tasks training at once, serving p99 rose ~12% (vs ~12x with an uncapped 5-worker pool), and the fits finished ~2.5x faster than in threads.
- `Config.train_threads` (default 2) caps BLAS threads per fit via `threadpoolctl` (new dependency). Uncapped, one fit takes every core and slows serving whichever process it runs in.
- Sample store: write-behind batching on one writer thread, per-thread SQLite connections; reads see every earlier insert. `flush()`.
- Registry: atomic, fsynced writes; crash leftovers are cleaned up; unknown versions/states raise `ValueError`.
- Teacher failures are per item: adapters may return an `Exception` per text; `classify_batch` raises `TeacherError` (with the partial results) or, with `errors="return"`, returns `Result(label=None, error=...)`. Failed items are not recorded. `Status.teacher_errors`.
- `JevTeacher`: `timeout=` (default 10 s), per-item errors, token usage from `response.usage`, tolerant of a missing request id.
- Tasks: `instructions` and class descriptions may be any JSON value (text, object, array, or `None` for a name-only class), as in Jev's `criteria`; 2–255 classes; labels validated. Task versions of text tasks are unchanged from 0.1.0.
- A trained student stores its label order and is reordered on load. The task version ignores class order, so a task declared with its classes in another order used to silently misread a saved model.
- States: `classify` / `classify_batch` / `evaluate` take text or a JSON object/array. Objects are encoded and stored as canonical JSON (`state_type` column, added to existing stores on open); the teacher receives the object unchanged.
- Teacher lineage: `TeacherOutput.model` names the model that answered (`JevTeacher`: `jev:<resolved model>`, e.g. `jev-latest` -> `jev:jev-1.13.0`). After `teacher_change_confirm` (20) answers in a row from a new model, the loop starts a new lineage: training, calibration, shadow and audit use only that model's answers; `teacher_change="fallback"` (default) sends everything to the teacher until a new student passes shadow, `"audit"` keeps serving with a raised audit rate. Bundles record `teacher_model`; `Status.teacher_model`; `teacher_changed` event.
- Rare classes: `status()` / the report say what the first student is waiting for (samples, and which classes are below `min_samples_per_class`). `Config.rare_classes="defer"` trains without waiting; the policy's `deferred_labels` are never answered by the student (`routing_reason="rare_class"`), and calibration accounts for that.
- **Security audit** (2026-09-24, run 1 against `65fe64b`; details in docs/security.md). Twelve findings fixed, each with a regression test in `tests/test_audit_fixes.py`:
  - A key is accepted only after a parsed `/v1/systemone` answer, and requests with an unaccepted key are forwarded first and recorded afterwards.
  - `/healthz`, `/readyz`, `/metrics` and `/jevstiller/*` are local and never forwarded.
  - The body limit is enforced while streaming; one `Authorization` header only; no dot segments; `X-Forwarded-For` only from `trust_forwarded_for`.
  - One routing per distinct question, at most `max_questions` (32) per request, and the state encoded once per request. Task caps (`max_tasks`, per-tenant default 1,000).
  - `secure_delete` plus a WAL truncate for retention, 0700/0600 files, and an HMAC text hash.
  - Task keys use the full SHA-256 of the question (`Task.fingerprint`); stored tasks are re-keyed automatically on start.
  - No cookie jar; strict configuration; `key-hash` never creates a salt.
- **Operations:**
  - `jevstiller serve --config` reads TOML + `JEVSTILLER_*` + flags (`jevstiller/settings.py`, validated).
  - Admin API `/jevstiller/v1/*` and `jevstiller admin` (tasks, status, mode, target, train, promote, rollback, delete, delete-tenant, stats; mode/target persisted per task).
  - Prometheus `/metrics`, `/readyz`, JSON access logs, `jevstiller backup` / `restore`, `jevstiller config`.
  - Dockerfile (non-root, encoder baked in, runs offline and read-only), docker-compose, Kubernetes manifest.
  - `docs/deploy.md`, `docs/operations.md`, `docs/security.md`.
- **Validated against live Jev** (2026-09-24, `jev-1.13.0`; re-run with the corrected calibration on 2026-09-25: 70.7% at 99.45%): Banking77 replay, 70.6% held-out coverage at 99.40% agreement (target 98%), accuracy preserved (78.7% vs Jev's 78.55%). `experiments/jev_profile.py` measures Jev latency and records wire fixtures (`tests/fixtures/jev/`); `tests/test_live.py` has opt-in live tests (`JEVSTILLER_LIVE=1 pytest -m live`) and replays the recorded responses through the proxy in every run.
- **Docs:** DESIGN.md v3 (what was built, what the live run changed, what is still roadmap), `docs/proxy.md`, `docs/configuration.md`, `docs/benchmarks.md`, `benchmarks/README.md`; CONTRIBUTING and SECURITY updated.
- **Drop-in Jev proxy** (`jevstiller serve`, `server.create_app`; extra `server`). Speaks `POST /v1/systemone` and passes everything else through. Each `choice` question is routed to its task (tenant, instructions, criteria, requested model). If every question can be answered locally and the caller's key has been accepted by Jev within `key_ttl_s`, the proxy answers in Jev's exact shape: resolved `model`, zero `usage`, a `jvs_` `x-typesafe-request-id`, and `x-jevstiller-source` / `x-jevstiller-detail` headers. Otherwise the whole request goes to Jev with the caller's key, the response is returned unchanged, and the choice answers are recorded as training rows. The proxy never stores keys: it keeps salted hashes (`key-salt`, created 0600), and a 401/403 revokes a key's local answers at once. It remembers per-key 429 `retry-after` and answers 429 itself meanwhile. Upstream timeout is 9 s, then 504; unreachable gives 502; over `max_upstream_inflight` gives 503. Tenancy is `shared` or `per_key`. Any internal error falls back to forwarding. Tested with the unmodified `typesafe-sdk` (sync and async) over real HTTP; adds ~3 ms to a forwarded request.
- `Jevstiller.route()` / `defer()` / `complete()`: `classify_batch` split so the caller can make the teacher call itself; `TaskManager.route()` / `complete()`. The requested teacher model is part of a task's key.
- `TaskManager`: many tasks in one process. A task is found by `hash(tenant, question type, Task.version)`, so services asking the same question share one student and any wording change is a new task. Engines load on demand (~4 ms from disk) and are unloaded least-recently-used when `max_loaded` / `max_memory_mb` is exceeded; engines with requests in flight or maintenance running are never unloaded. `Admission` (default: 50 requests within 24 h) keeps one-off questions from creating tasks; `max_tasks_per_tenant`; `idle_ttl_s` deletes unused tasks; `delete()`. One SQLite store per task under `<data_dir>/tasks/<key>/`.
- `TrainScheduler`: one executor for every task's training. Round-robin across tenants, highest rate of teacher calls first within a tenant, retries with backoff, broken process pools replaced, queued jobs cancellable. With it (or any executor), training is asynchronous: maintenance keeps judging shadows and checking drift while a job waits for a worker. `Jevstiller.training_priority()`, `busy()`, `footprint_bytes()`; `classify_batch(..., teacher=)` for a per-call teacher (the caller's own key).
- `BatchingEncoder`: one encoder shared by every task and thread; concurrent calls are merged into batches with no added latency when idle.
- OOD reference capped at `Config.ood_max_ref` (default 5,000, stratified by class; was 50,000 at random). Held-out coverage and agreement unchanged on Banking77 (even at 1,000) and CLINC150; memory and per-request cost drop up to 10x on large tasks.
- Sample stores record a schema version and skip setup when current (reopening a store: ~0.4 ms).
- `__version__` comes from package metadata; `Config` and `set_mode` validate with `ValueError`; CI on Python 3.10–3.14.

## 0.1.0 — 2026-09-22

First public release.

- Core loop: route → record → train → shadow → promote → monitor → fall back, with a teacher-parity contract (`target_agreement`) and a permanent audit channel.
- Teachers: Jev via `typesafe-sdk`, plus synthetic, replay, and cached adapters.
- Encoders: hashing (no download), PyTorch (HF checkpoints, CUDA), ONNX Runtime (CPU/CUDA); `small`/`base`/`large` tiers.
- Student: numpy soft-target logistic regression with early stopping; kNN out-of-distribution gate; Clopper–Pearson threshold selection with headroom.
- Experiment runner for Banking77, CLINC150, AG News, and synthetic data.
- `store_text=False` for hash-only storage; thread-safe `classify`; `versions()` and `export()`.

Known limits: training runs synchronously inside `classify_batch` when a trigger fires; single process per task directory; live-Jev benchmark pending.
