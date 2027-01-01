# Compatibility
<!-- title: Compatibility: Jev versions, the TypeSafe SDK, Python and platforms -->

What Jevstiller works with, what callers see, and what a version number promises.

## Jev and the TypeSafe SDK

| | Tested with |
|---|---|
| TypeSafe SDK | `typesafe-sdk` 0.7.5 and 0.7.6, with both sync and async clients. CI runs the unmodified SDK against the proxy over real HTTP: the newest release (0.7.6 on 2026-11-29) on Python 3.11 to 3.14, and 0.7.1, the version `pip install jevstiller` requires at least (for the Jev adapter). From 0.7.5 the SDK compresses request bodies of 1 KiB or more with zstd (always on Python 3.14, with its `zstd` extra before); the proxy reads them (below). 0.7.5's image requests (1, 6 and 20 MiB) were checked by hand on 2026-10-16, through the proxy to a stub Jev. |
| Jev | `jev-1.13.0`, `jev-1.14.0` and `jev-1.16.0`: each tested live, directly and through the proxy, and in replays of Banking77 ([benchmarks](benchmarks.md#jev-116)). Their answers have the same fields, types and headers, and every test run replays recorded responses of all three (`tests/fixtures/jev/`) through the proxy. On 2026-12-24 `jev-latest` was `jev-1.14.0`, and `jev-preview` was `jev-1.16.0`. |
| TypeSafe JavaScript SDK | `@typesafe-ai/sdk` 0.7.0 (2026-10-14), on Node.js 22. CI runs the unmodified SDK against the proxy over real HTTP, with its base URL from `TYPESAFE_BASE_URL` (`tests/test_js_sdk.py`): `choice`, `noul` and mixed requests, a locally answered response, the zstd-compressed bodies it sends for 1 KiB or more (from Node.js 22.15), and the errors (401, 429 with `Retry-After` from Jev and from the proxy's own back-off, 502 with Jev down), which raise the same error classes as straight from Jev. Its image requests are not tested. |
| Other clients | Anything that speaks Jev's HTTP API. The proxy doesn't depend on the SDK; the SDK only needs `TYPESAFE_BASE_URL` (or `base_url=`) pointed at it. |

**When Jev changes:**
- **A new model behind `jev-latest` or `jev-preview`:** the task starts a new teacher lineage. Answers come from Jev until a student trained on the new model's answers passes shadow (`teacher_change`, DESIGN.md §7.12).
  - With the default settings that takes each task at least about 3,500 requests after the switch: about 2,500 for its first calibration rows (500 at the 20% calibration share), then 1,000 in shadow. A quiet task stays on Jev for longer.
  - `jev-latest` moved from 1.13 to 1.14 in October 2026 (TypeSafe's model list dates it 2026-10-22). `jev-1.16.0` came out on 2026-12-16 behind `jev-preview`, and TypeSafe hasn't said when `jev-latest` moves to it. [Pin a version](#pin-a-jev-version) to pick the day yourself.
  - Measured on Banking77 ([benchmarks](benchmarks.md#jev-116)): 1.14 gives another answer than 1.13 on 5% of messages, and 1.16 another than 1.14 on 9%. Those are mostly messages Jev is unsure about, which a student forwards. So students of the older version, left as they are, still agreed with the newer one on more than 98% of requests on average. But of ten students of 1.14, two missed that target on 1.16. From 1.13 to 1.14 it was one of ten, by a single message.
  - Nothing has checked an old student against the new version's answers when they start to arrive. That is why the default sends everything to Jev until a new student passes shadow. `teacher_change = "audit"` keeps the old student answering instead, with more audits, while a new one trains ([configuration](configuration.md)).
- **Jev's experimental features** (the `TypeSafe-Danger-Zone-*` headers, which the proxy forwards unchanged):
  - images are forwarded, unless `[encoder] images` is set; then a question about one image can be learned (below);
  - `box` questions (Jev 1.14 and later) are forwarded, like `score`;
  - with the long-context header the student still reads only the first 256 tokens ([coverage](coverage.md)).
- **A response the proxy doesn't recognise:** it is returned to the caller unchanged and not recorded.
- **New request fields or question types:** the request is forwarded as is (below).

The proxy never fails a request that Jev would have answered.

### Pin a Jev version

Ask for `jev-1.16.0` by name rather than for `jev-latest`. An alias moves on a day TypeSafe picks, and every question asked through it then goes back to Jev for at least about 3,500 requests. A version asked for by name never moves. TypeSafe guarantees `jev-1.16.0` until at least 2028-12-16, with at least 12 months' notice before it is retired, and recommends a versioned model for production ([models page](https://docs.typesafe.ai/models), 2026-12-24). It gives no such guarantee for 1.13 or 1.14.

```bash
export TYPESAFE_DEFAULT_MODEL=jev-1.16.0     # in each calling service, next to TYPESAFE_BASE_URL
```

The Python SDK reads it, from 0.7.1 on, and so does the JavaScript SDK (0.7.0). A `model=` passed to the client or to a call wins over it. Over plain HTTP, send `"model": "jev-1.16.0"`.

- **A new deployment** starts from nothing anyway, so pin from the first day.
- **An existing one pays one warm-up,** the same as when the alias moves (with the default `teacher_change`), and no later release repeats it. The requested model is part of a task's identity, so each question asked for `jev-1.16.0` is a new task, even once `jev-latest` resolves to the same version. The old tasks keep answering the services that still ask for the alias, so you can move one service at a time. When none does, delete them (`jevstiller admin delete <key>`), or let `idle_ttl_days` do it.
- **Settings made for one task don't follow.** A target, confidence floor or cut-off set for a task (through the admin API or CLI, or under `[tasks."<key>"]`) has to be set again on the new one. `jevstiller admin tasks` lists every task with the model it was asked for.
- **Check it on your own data first** if your code has thresholds tuned on an older version, as TypeSafe advises. On Banking77, 1.16 gave the dataset's label to 79.2% of messages and 1.14 to 78.3%, and about as much was answered locally ([benchmarks](benchmarks.md#jev-116)).

## Which requests are answered locally

| Request | What Jevstiller does |
|---|---|
| `POST /v1/systemone` whose questions are all `choice` questions of trained tasks, from a key Jev has accepted | Answered locally when every question clears its task's routing policy. Otherwise the whole request goes to Jev, and its choice answers become training rows. |
| `POST /v1/systemone` whose questions are `choice` and yes/no (`noul`) questions of trained tasks | The same: answered locally when every question clears its task's policy. A `noul` answer is `{"type": "noul", "noul": p}` with the student's probability, on Jev's side of your cut-off (`noul_cutoffs`, default 0.5) on at least `target_agreement` of requests. |
| `POST /v1/systemone` with other question types (`score`, …), a `noul` question with fields beyond `instructions` and `criteria`, or any `noul` question when `noul_cutoffs` is empty | Forwarded. The request's choice and noul answers are still recorded. |
| `POST /v1/systemone` the proxy doesn't understand: invalid JSON, unknown top-level fields, no bearer key, more than `max_questions` distinct questions | Forwarded as is; nothing is recorded |
| `POST /v1/systemone` with images: a multipart body, or `assets` in the JSON | With `[encoder] images` set and a request in scope (one image, as the whole state or one top-level field of it, referenced nowhere else; `choice` and yes/no questions): routed like a text request, as an image task, answered locally once trained. Otherwise forwarded as is, and nothing is recorded. With the `TypeSafe-Danger-Zone-Images: true` header the body may be up to `max_image_body_mb` (32 MiB, Jev's own limit). Without the header the usual `max_body_mb` (4 MiB) applies; Jev refuses an image request without it anyway. |
| `POST /v1/systemone` with `Content-Encoding: zstd` (what `typesafe-sdk` 0.7.5 and later send for bodies of 1 KiB or more) | Decoded and handled like the same request uncompressed. Jev gets the body as the caller sent it. The body must be one zstd frame that decodes to at most `max_body_mb` (for an image request whose compressed body is above `max_body_mb`: `max_image_body_mb`); otherwise it is forwarded as is, and nothing is recorded. |
| `POST /v1/systemone` with any other `Content-Encoding` | Forwarded as is; nothing is recorded |
| Any other path or method (`GET /v1/models`, …) | Forwarded unchanged |
| `/healthz`, `/readyz`, `/metrics`, `/jevstiller/*` | Served by the proxy, never forwarded |

The details (admission, tenancy, keys, limits) are in [the proxy docs](proxy.md).

## What a local answer looks like

The same JSON as Jev's, so the SDK parses it into the same objects. The differences:

| Field | Local answer |
|---|---|
| `answers.<name>.choice` | The student's label. It matches Jev's on at least `target_agreement` of requests, as a statistical bound (DESIGN.md §7.6), not on every request. With a confidence floor, the bound also counts the requests Jev would have been less confident about than the floor. |
| `answers.<name>.probabilities` | The student's distribution over the question's classes |
| `answers.<name>.confidence` | Jev's definition (the peakedness of the distribution), computed on the student's probabilities, and at least the task's confidence floor if it has one. It is the student's own number, not a prediction of Jev's: without a floor, nothing bounds it. |
| `model` | The concrete Jev version the student learned from (e.g. `jev-1.16.0`, not `jev-latest`) |
| `usage` | Zero tokens |
| `x-typesafe-request-id` | `jvs_<uuid>` (Jev's own ids start with `req_`) |
| Extra headers | `x-jevstiller-source: local`, and `x-jevstiller-detail` naming the student version per question |
| Latency | Typically 11–25 ms at the median on CPU ([benchmarks](benchmarks.md)). Jev's depends on where you call from: [~190 ms from our test machine](benchmarks.md#how-far-away-is-jev-december-2026) |

Errors the proxy produces itself (a 429 while Jev's `retry-after` lasts, 502/503/504, 4xx from access checks) use Jev's error shape, so the SDK raises and retries as it does against Jev.

**If your code acts on `confidence`,** for example sending answers below 0.6 to review, set the task's confidence floor to that number (`confidence_floor`, [configuration](configuration.md)). Without it, only the label is covered. The student answers only when it is confident, so a local answer never reports a low confidence (none went below 0.70 in the benchmark), even where Jev would have. On Banking77 with a check at 0.6:
- **Messages sent to review:** 11.5% calling Jev directly, 9.7% through Jevstiller.
- **Flags lost:** 15.5% of the messages Jev would have flagged came back with a confident local answer ([benchmarks](benchmarks.md#a-callers-confidence-check-confidence_floor-2026-09-27)).
- **Higher cut-offs** also flag messages Jev was sure about, because the student's numbers run lower than Jev's.

With the floor set, a local answer stands for "Jev would have given this label with at least this confidence", and the target bounds how often that's wrong.

**Agreement is not accuracy.** Every number Jevstiller reports is agreement with Jev. Where Jev is wrong, the student is wrong the same way, and the audit reports full agreement. Measuring accuracy needs labels from outside Jev.

## Python, platforms, deployment

| | Supported |
|---|---|
| Python | 3.11 to 3.14. CI tests every version, plus the lowest allowed version of each dependency. 3.15 has to wait for ONNX Runtime, which had no build for it on 2026-12-25. |
| Linux | Tested on x86-64, and on ARM64 with Python 3.12 (CI, and the container image) |
| macOS | Expected to work; not tested in CI |
| Windows | Not tested. Run the container, or use WSL. |
| Install | `pip install jevstiller` includes the proxy, the default encoder (ONNX Runtime, CPU) and the Jev adapter. ONNX Runtime ships for x86-64 and ARM64 on Linux, macOS and Windows. It has no build for Alpine (musl): run the container image there. On an Intel Mac, use Python 3.13 or earlier: it has none for 3.14. On 32-bit ARM, use `--encoder hash`. On Linux, ONNX Runtime needs glibc 2.27 or later: on older systems (CentOS 7, Amazon Linux 2), run the container image. On a GPU: `pip install "jevstiller[gpu]"`. |
| Container image | `ghcr.io/tomerglick57/jevstiller`, linux/amd64 and linux/arm64, CPU (ONNX Runtime). For a GPU, build on a CUDA base image ([deploy](deploy.md)). |
| Replicas | One process per data directory, and one replica per deployment. Several processes on one data directory are not supported. |

## Versions and upgrades

Jevstiller follows semantic versioning, with the usual caveat before 1.0: a minor release (0.2 → 0.3) may change behaviour, and each such change is listed in the [changelog](../CHANGELOG.md) with upgrade notes. A patch release (0.2.0 → 0.2.1) only fixes bugs.

Within a minor version, these stay compatible:
- the proxy's HTTP behaviour towards callers;
- the settings: TOML keys, `JEVSTILLER_*` variables and flags;
- the data directory format.

**The Python API** (defined from 0.3.0; 0.2.0 had no declared boundary) is what these modules export in `__all__`:
- `jevstiller`: the engine (`Jevstiller`, `Task`, `Config`, `Result`, `Status`, …), `TaskManager`, `TrainScheduler`, `train_pool`, the teacher and encoder protocols and the built-in ones;
- `jevstiller.server`: `create_app`, `ProxySettings`, `KeyRegistry`, `load_salt`;
- `jevstiller.encoders`, `jevstiller.teachers`, `jevstiller.teachers.jev` (`JevTeacher`).

`tests/public_api.txt` records every public name, signature and dataclass field, and a test keeps it current. Modules and names starting with an underscore (`jevstiller._core`, …) are internal and can change in any release. Until 1.0 the Python API may still change in a minor release; each change is listed in the changelog.

**Upgrades:** a newer version upgrades a data directory in place on first start: sample stores are migrated, and tasks are re-keyed if the key scheme changed. Updating ONNX Runtime, PyTorch or `transformers` keeps trained questions too (up to 0.8.0, a new `transformers` made them start over on a GPU). Another encoder model, or a move between CPU and GPU, does make them start over. Back up first (`jevstiller backup`). Downgrading to an older version with an upgraded data directory isn't supported: restore the backup instead.

Jevstiller is an independent open-source project (Apache 2.0). It is not affiliated with, endorsed by, or supported by TypeSafe.
