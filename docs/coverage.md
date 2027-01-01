# Coverage of Jev's API

What Jevstiller does with each thing Jev offers: what it answers itself, what it passes to Jev, and what this design cannot answer. Checked against TypeSafe's documentation on 2026-12-24.

Two questions have very different answers.

## Passing requests through: complete

Everything Jev accepts, the proxy accepts. A request it does not answer itself goes to Jev unchanged, with the caller's key, and Jev's response comes back unchanged: other question types, unknown fields, other paths, every status code. The proxy never fails a request that Jev would have answered ([compatibility](compatibility.md)).

- **Tested:** the Python SDK, sync and async, in CI over real HTTP: the newest `typesafe-sdk` (0.7.6 on 2026-11-29) and 0.7.1, the oldest allowed. That includes the zstd-compressed bodies it sends from 0.7.5.
- **Tested:** the JavaScript SDK (`@typesafe-ai/sdk` 0.7.0), in CI over real HTTP, including its zstd-compressed bodies. Its image requests are not tested.

## Answering locally: choice and yes/no questions, fixed questions, short text

| Jev offers | Answered locally | Notes |
|---|---|---|
| `choice`, the same question asked repeatedly, short English text | **Yes**, under the agreement guarantee | The case the project is built for. Up to 255 options, as in Jev. |
| `noul` (yes/no, returns a probability) | **Yes** (since 0.5), for the outcome your code makes of the number | You state the cut-off your code uses (`noul_cutoffs`, default 0.5), or two for an unsure band; the guarantee covers landing on Jev's side of it. The probability value itself is not covered; a tolerance on it is planned ([roadmap](https://jevstiller.pages.dev/project/roadmap/)). |
| `score` (2–10 ordered levels) | No, forwarded | Planned. |
| Several questions in one request (fan-out) | All or nothing | If one question can't be answered locally, the whole request goes to Jev and the other local answers are discarded. Forwarding only the unanswered questions is planned. A request with a `score` question is therefore always forwarded today. |
| Long state: conversations, documents (Jev reads up to 32K tokens per question, 262K with its long-context header) | Only the first 256 tokens reach the student | The default encoders truncate there (about 1–2k characters of prose; the store keeps the first 8 KiB of the state). When the answer depends on later text, the student disagrees with Jev, calibration sees it, and little is answered locally. Safe, but low coverage. This assumes the calibration rows are like the traffic served later. In shared tenancy, a caller who is a new question's only one during its warm-up can make them unlike it. The callers after it then get wrong local answers until the drift check falls back, or for as long as it sends most of the question's traffic (security audit run 5, finding 9). Callers that share tasks must trust each other. |
| Structured state: JSON objects and arrays | Yes, as text | The state is serialised to canonical JSON and embedded like prose. A sentence encoder reads JSON less well than sentences; not benchmarked. |
| Text in other languages | With another encoder | The default encoders (bge) are English. Any Hugging Face embedding model can be selected (`--encoder onnx:<repo>` or `torch:<model>`); no multilingual default and no benchmark yet. |
| `probabilities` and `confidence` in the answer | The student's own numbers | The guarantee covers the label, and with `confidence_floor` one cut-off on the confidence ([configuration](configuration.md)). It does not cover the probability values themselves. |
| Structured `instructions` and `criteria` (objects, arrays) | Yes | A question is identified by its exact content, whatever its shape. |
| Model aliases (`jev-latest`, `jev-preview`) | Yes | The requested model is part of the task; a change in what an alias resolves to starts a new teacher lineage, and its questions go back to Jev until new students have trained. Pin a version to choose when that happens ([compatibility](compatibility.md#pin-a-jev-version)). |
| Images (experimental) | Opt-in (`[encoder] images`): one image per request, `choice` and yes/no questions | The image is the whole state or one top-level field of it, referenced nowhere else. Anything else, and every request when `images` is unset, goes to Jev unchanged, up to its 32 MiB. Against Jev 1.14's answers over 3,000 to 10,000 images, with [early thresholds](benchmarks.md#early-thresholds-results-before-2026-12-22): 91% (crack or not), 62% (101 dishes) and 40% (16 document types) answered locally at 98%+ agreement ([experiments](https://github.com/tomerglick57/Jevstiller/blob/main/experiments/README.md)). Of eleven encoders compared on Jev's answers, SigLIP so400m is the best overall, and `images = "auto"` uses it on a GPU; on CPU it takes SigLIP B/16. Documents gain most from the larger model, photos of things the least. With the default settings and so400m, on images an earlier student had mostly left to Jev, so harder than average: 27% over the last 1,000 of 5,444 requests for the 101 dishes, 39% of 7,559 for the document types (means of six replays). |
| `box` questions (Jev 1.14 and later, experimental) | No, forwarded | A bounding box has no class to agree on. |
| Audio, video | No | Jev does not accept them either. |

## What this design cannot answer

The local model is one small head per fixed question. That is a boundary, not a missing feature:

- **Questions or options that change with every request.** In re-ranking, semantic search and entity matching the candidates are the options, so each call asks a new question. There is nothing repeated to learn from; such questions never become tasks (a question must be asked `admit_after` times, 50 by default) and are forwarded.
- **One-off and exploratory questions.** The same.
- **A changing list of classes.** Adding or removing a class makes a new question, which starts from nothing.

Answering those locally would take a model that reads the question as well as the state: a small general decision model, not a distillation of one question's traffic. That is out of scope.

## Also not yet

Listed in [the proxy docs](proxy.md#not-yet): rate limiting before Jev's own 429, and queueing audit calls while Jev is unreachable.
