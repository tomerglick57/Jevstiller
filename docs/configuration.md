# Configuration reference
<!-- title: Configuration reference: every Jevstiller setting and its default -->
<!-- description: Every knob across the four layers (engine Config, TaskManager, ProxySettings, and jevstiller serve via TOML, JEVSTILLER_* variables and flags), including target_agreement, noul_cutoffs, confidence_floor and tenancy. -->

Every knob, where it lives, and its default. There are four layers:

| Layer | Object | Scope |
|---|---|---|
| Engine | `jevstiller.Config` | one task's loop: routing, training, calibration, drift |
| Task manager | `jevstiller.TaskManager(...)` | many tasks in one process: loading, admission, memory |
| Proxy | `jevstiller.server.ProxySettings` | the HTTP proxy: upstream, keys, tenancy |
| Server | `jevstiller serve`: TOML file, `JEVSTILLER_*` env vars, flags | builds the three above |

A task's target is `Task.target_agreement` (default 0.98). The disagreement budget is `β = 1 − target_agreement`. It can be changed while the task runs, and applies at once, without a retrain ([operations](operations.md#changing-the-target)).

**`Task.confidence_floor`** (default none) is for callers who treat a Jev answer below some confidence as unsure: they send it to review, or to another model. Without a floor, only the label counts, and a local answer can be confident where Jev would have been unsure ([compatibility](compatibility.md)). With a floor:
- A local answer counts as disagreeing when its label differs, **or when Jev would have answered with less confidence than the floor**. So the target covers the caller's unsure decision too.
- Local answers report a confidence of at least the floor, so the caller's check keeps them.
- Requests Jev would be unsure about go to Jev, and Jev's own confidence comes back.

The price is coverage. On the five benchmark datasets it was 4–12 points at a floor of 0.6, and 10–19 at 0.8. Changing a task's floor trains a student calibrated for the new one right away. Until it passes shadow, production keeps serving as it was calibrated: its answers report, and its audit counts, the floor it was calibrated for. `0` means no floor.

**`Task.kind = "noul"`** makes a yes/no task (Jev's `noul` question): `Task.noul(name, instructions, criteria=None, cutoffs=0.5)`. Its teacher answers with the probability of yes, and **`Task.cutoffs`** says what "the same answer" means for that number. One value is the cut-off your code compares the probability with (at or above it is yes; default 0.5). Two values are an unsure band: below the first is no, at or above the second is yes, in between is unsure. `target_agreement` then covers landing on the same outcome as the teacher. A local answer returns the student's own probability; the value itself is not covered, only its outcome. A yes/no task has no `confidence_floor`: the band is its unsure zone.

---

## Engine: `Config`

`Config(**overrides)`. Invalid enum values raise `ValueError`. With a `TaskManager`, the config is copied per task.

### Routing and the audit channel

| Field | Default | Meaning |
|---|---|---|
| `mode` | `"auto"` | `auto`: teacher only until a student is promoted, then cascade. `teacher_only`: everything to the teacher. `cascade`: student when confident (still needs a production version). |
| `audit_rate` | `0.02` | Share of all traffic always sent to the teacher: the unbiased view of production, and the price of the guarantee. |
| `audit_rate_shadow` | `0.10` | Audit rate while a candidate is in shadow, so it's judged on fresh traffic quickly. |
| `audit_rate_elevated` | `0.10` | Audit rate while the drift monitor is suspicious, or after a teacher change in `audit` mode. |
| `importance_weighting` | `True` | Audit rows weigh more in training, so the training set tracks traffic rather than the hard slice. |
| `weight_power` | `0.5` | Weight = `(1/audit_rate) ** power`. 1.0 is exact Horvitz–Thompson; 0.5 trades a little bias for much less variance. |
| `max_weight` | `20.0` | Cap on a row's weight. |

### Calibration and the guarantee

| Field | Default | Meaning |
|---|---|---|
| `confidence` | `0.95` | 1 − δ for every Clopper–Pearson bound. |
| `calib_fraction` | `0.20` | Share of IID rows (bootstrap, audit, fallback) drawn into the calibration split, at random per request. |
| `audit_calib_fraction` | `None` | Share of audit rows drawn into the calibration split; `None` uses `calib_fraction`. After the first promotion, audits are the only new calibration rows: a larger share tightens the bound sooner, and leaves fewer unbiased rows to train on. At `1.0`, replays of the five benchmark tasks gained 2.2 points of coverage on average and made fewer Jev calls on four of them; CLINC150 made about 4% more ([benchmarks](benchmarks.md#audited-rows-in-calibration)). |
| `fit_headroom` | `0.15` | Policies are fitted at `(1 − headroom) · β`, and the shadow judges them at the full `β`. |
| `min_calib_samples` | `500` | No policy is fitted on fewer calibration rows. |

### Training triggers and the lifecycle

| Field | Default | Meaning |
|---|---|---|
| `min_train_samples` | `1000` | Teacher-labelled training rows before the first student. |
| `min_samples_per_class` | `5` | Teacher-labelled training rows a class needs before the student may answer it (see `rare_classes`). About 80% of the teacher's answers go to training (`calib_fraction`), so a class needs about 6 of them. The agreement bound holds at any value, because it counts every request, whatever its class. It doesn't hold for each class on its own: raise this if a wrong answer on a rare class costs more than one on a common class. Until 0.6.3 the default was 50, which kept questions with many classes from being answered locally for thousands of requests, and what was answered differed from Jev more often, not less ([benchmarks](benchmarks.md#the-per-class-minimum)). |
| `rare_classes` | `"defer"` | `defer`: train as soon as the other thresholds are met; the policy never lets the student answer a class that is still below `min_samples_per_class` (`routing_reason="rare_class"`), so those requests keep going to the teacher. `wait`: no first student until every class has enough samples; a label the teacher never uses then blocks the task for good (CLINC150 in the benchmark). |
| `min_new_samples` | `2000` | New teacher answers since the last training before a retrain. Requests the student answered don't count: they give a retrain nothing new to learn. |
| `keep_versions` | `3` | Finished student versions (superseded, rejected, rolled back) that keep their files, per state. Older ones are deleted and stay listed as `deleted`. Production, shadow and candidates are always kept. Rollback goes back at most this many versions. |
| `shadow_min_samples` | `1000` | Requests a candidate runs alongside production before it's judged. |
| `training` | `"background"` | `background`: a worker thread per task runs maintenance off the request path. `inline`: maintenance runs inside `classify_batch` (deterministic; for replays and tests). `manual`: only when you call `maintain()` / `train_now()`. |
| `maintenance_interval_s` | `1.0` | Background mode: at most one maintenance pass per interval per task. |
| `train_threads` | `2` | BLAS threads per fit, and never more than its share of the CPUs the process may use. The training processes divide them (`train_workers`, 2 by default), so with fewer than four CPUs a fit gets one thread. A container's CPU limit counts too, rounded down (`docker run --cpus`, a Kubernetes CPU limit; read from cgroup v2). `0`: the library's default, i.e. every core. An uncapped fit takes the CPU away from serving. |

### Student and OOD gate

| Field | Default | Meaning |
|---|---|---|
| `label_target` | `"probs"` | Train on the teacher's distribution, or `hard` (argmax). |
| `student_epochs` | `2000` | Upper bound; early stopping on a 10% validation slice decides. |
| `student_patience` | `4` | Early-stopping patience (evaluations every 25 epochs). |
| `student_l2` | `1e-6` | L2 on the head (kept tiny; early stopping regularises). |
| `ood_k` | `10` | kNN size for the out-of-distribution score. |
| `ood_quantile` | `0.99` | OOD threshold = this quantile of the training reference's leave-one-out scores (never the calibration rows, which only test the policy). |
| `ood_max_ref` | `5000` | Reference embeddings kept per version, sampled stratified by class. Memory and per-request cost scale with it. |
| `max_train_samples` | `50000` | A fit reads at most this many of the most recent training rows (`0`: all). Bounds training time and the training worker's memory as a task's history grows. The store keeps no more than this many training rows with a teacher answer per teacher lineage; older ones are deleted. |
| `max_calib_samples` | `20000` | The same for calibration rows. At 20,000 rows the Clopper–Pearson bound is already within ~0.2 points of the observed rate. |
| `keep_local_rows` | `10000` | Rows the student answered alone (no teacher answer) kept in the store, newest first (`0`: all). Older ones are deleted: they teach nothing, and the status totals still count them. |

### Drift and teacher changes

| Field | Default | Meaning |
|---|---|---|
| `drift_window` | `500` | Most recent audit rows in the agreement check. |
| `drift_min_samples` | `200` | The monitor is silent below this. |
| `drift_margin` | `0.0` | Hard fallback when the upper bound on agreement < target − margin. |
| `drift_check_every` | `20` | Re-check drift after this many new audit answers. |
| `teacher_change` | `"fallback"` | When the teacher's resolved model changes (e.g. `jev-latest` moves). `fallback`: all traffic to the teacher until a student of the new model passes shadow. `audit`: keep serving, raise the audit rate, retrain, and let the drift monitor decide; the old student can miss the target on the new version (2 of 10 did from Jev 1.14 to 1.16, [benchmarks](benchmarks.md#jev-116)). |
| `teacher_change_confirm` | `20` | Consecutive answers from a new model before the lineage switches (so a gradual rollout doesn't flap). |

### Storage

| Field | Default | Meaning |
|---|---|---|
| `store_text` | `True` | `False` keeps only a hash and the embedding of each request, not its text. Stored text is cut at 8 KiB (UTF-8). |
| `min_free_disk_mb` | `1024` | With less free space than this on the store's volume, new rows keep no text (`0`: never). Rows are bounded per task; text is what can fill a volume. |
| `seed` | `0` | Seeds the audit draw, training, OOD sampling and, with the task version, the per-request train/calibration split (so a replay splits the same way on any machine). With a hash key (the server always has one: its salt), the audit and split draws are keyed with it too, so callers can't compute them; in a `TaskManager` they continue across unloads and reloads. |

---

## Task manager: `TaskManager(data_dir, teacher, encoder, config=None, *, ...)`

| Parameter | Default | Meaning |
|---|---|---|
| `data_dir` | — | Tasks live in `<data_dir>/tasks/<key>/`. |
| `teacher` | — | The default teacher; a per-call teacher can be passed to `classify`. The proxy makes its own teacher calls. |
| `encoder` | — | One encoder for all tasks. Wrap it in `BatchingEncoder` to merge concurrent calls. |
| `config` | `Config()` | Copied per task. |
| `target_agreement` | `0.98` | For new tasks. |
| `confidence_floor` | `None` | `Task.confidence_floor` for new tasks. |
| `noul_cutoffs` | `0.5` | `Task.cutoffs` for new yes/no tasks: a number, or two for an unsure band. `None`: yes/no questions are not tasks (`resolve` raises `ValueError`). |
| `max_loaded` | `64` | Loaded engines. Idle ones are unloaded least-recently-used. One with a request in flight, a maintenance pass running or training queued stays loaded until it is idle, so the count can briefly exceed this. |
| `max_memory_mb` | `None` | Also unload while the loaded students exceed this (heads + OOD references). |
| `admission` | `Admission()` | `Admission(min_requests=50, window_s=86400, max_tracked=100_000)`: a question becomes a task only after this many requests in the window. Earlier requests go to the teacher unrecorded (`not_admitted`). |
| `max_tasks` | `10000` | Beyond this many tasks, new questions stay pass-through (`task_limit`). |
| `max_tasks_per_tenant` | `None` | Beyond this, new tasks of that tenant stay pass-through (`tenant_task_limit`). (`jevstiller serve` defaults to 1,000.) |
| `max_new_tasks_per_caller` | `100` | Tasks one `caller` (the proxy: an API key's hash) may create per admission window (`caller_task_limit`). |
| `idle_ttl_s` | `None` | Delete tasks unused this long (off by default). |
| `text_retention_s` | `None` | Securely blank stored request text older than this, in every task, about hourly. |
| `hash_key` | `None` | Key for the per-row text hash (HMAC); `jevstiller serve` passes the deployment salt. |
| `task_overrides` | `None` | `{task key: {"target_agreement": x, "mode": m, "confidence_floor": f, "cutoffs": [c]}}` applied at startup; `set_target()` / `set_mode()` / `set_confidence_floor()` / `set_cutoffs()` change them at runtime (persisted in `task.json`). |
| `train_executor` | `None` | Shared executor for training jobs. `TrainScheduler(workers=2)` is fair across tenants and prioritises by teacher-call rate. `None` trains in each task's maintenance thread. |
| `janitor_interval_s` | `5.0` | How often the janitor unloads, persists last-seen times, and cleans up. |
| `blas_threads` | `1` | Caps BLAS threads process-wide for serving (2.4× throughput at 50 tasks). `None` leaves it alone. |

`TrainScheduler(workers=2, niceness=10, max_retries=2, retry_backoff_s=30.0, pool_factory=None)`: `workers` caps concurrent trainings, and workers run at lower OS priority. Budget about `workers × Config.train_threads` cores for training. Where there are fewer, the workers share them equally.

`BatchingEncoder(inner, max_batch=256, max_wait_ms=0.0, max_chars=32768)`: merges concurrent `encode` calls into one batch without waiting when idle. The encoder sees at most `max_chars` characters of a text.

---

## `jevstiller serve` settings

One source, three layers. Precedence, lowest to highest: built-in defaults < a TOML file (`--config`, or `JEVSTILLER_CONFIG`) < `JEVSTILLER_<NAME>` environment variables < command-line flags. Unknown keys and invalid values stop startup with an error. That includes a value of the wrong type (`store_text = "false"` is a string, not a boolean), an empty secret, secret file or access-control variable (an unset `JEVSTILLER_ACCESS_TOKEN=` in a compose file), and a retention period of 0 or less: a security or privacy setting either takes effect or stops startup. `jevstiller serve` logs the effective access controls and whether request text is stored. `jevstiller config` prints the effective settings (secrets and credentials in `upstream` redacted). A complete example is `deploy/jevstiller.toml`.

```toml
[server]
port = 8080
data_dir = "/data"
log_format = "json"
admin_token_file = "/run/secrets/admin-token"

[proxy]
tenancy = "per_key"
allow_networks = ["10.0.0.0/8"]

[manager]
target_agreement = 0.98
confidence_floor = 0.6   # callers treat Jev's answers below this confidence as unsure (default: none)
noul_cutoffs = [0.5]     # yes/no questions: callers' cut-off (default); [0.4, 0.6]: an unsure band; []: forward them
text_retention_days = 30

[encoder]
spec = "small"

[engine]                 # any `Config` field from the table above
audit_rate = 0.03

[tasks."<task key>"]     # per-task overrides (also settable at runtime via the admin API)
target_agreement = 0.99
mode = "teacher_only"
confidence_floor = 0.8   # 0: none
cutoffs = [0.8]          # a yes/no task's own cut-off, or two numbers for an unsure band
```

Environment variables use the setting's name in upper case: `JEVSTILLER_PORT`, `JEVSTILLER_ADMIN_TOKEN_FILE`, `JEVSTILLER_STORE_TEXT=false`, … (`[encoder] spec` is `JEVSTILLER_ENCODER`).
- Booleans accept `1/0/true/false/yes/no/on/off`.
- Lists are comma-separated.
- `none` unsets an optional value, or clears a list set in the file (`JEVSTILLER_ALLOW_NETWORKS=none`). An empty value (`JEVSTILLER_X=`, or a list of only commas) is an error for every variable, and so is an empty `JEVSTILLER_CONFIG` or `--config ""`: a blank variable from an unset template placeholder must not silently reset a setting.
- `[engine]`, `[tasks]` and `tenants` are file-only.

### [server]

| Key | Default | Flag | Meaning |
|---|---|---|---|
| `host` | `0.0.0.0` | `--host` | Listen address. |
| `port` | `8080` | `--port` | |
| `data_dir` | `./jevstiller-data` | `--data-dir` | Tasks, samples, models and `key-salt`. Created 0700; the server runs with umask 0077. |
| `log_level` | `info` | `--log-level` | |
| `log_format` | `text` | `--log-format` | `json`: one JSON object per line, including a per-request access log (`logger: jevstiller.access`) with source, reasons, status, latency, request id and task keys, and never keys or text. |
| `ssl_certfile`, `ssl_keyfile` | none | `--ssl-certfile`, `--ssl-keyfile` | Built-in TLS (both or neither). |
| `admin_token` / `admin_token_file` | none | `--admin-token-file` | Enables the admin API (`/jevstiller/v1/*`) and protects `/metrics`. Prefer the file or the env var: flags show in the process list. |
| `metrics_public` | `false` | | Serve `/metrics` without the admin token. |

### [proxy]

| Key | Default | Flag | Meaning |
|---|---|---|---|
| `upstream` | `https://api.typesafe.ai` | `--upstream` | Where forwarded requests go. An http(s) URL without credentials: `user:pass@` would replace every caller's key. |
| `upstream_timeout_s` | `9.0` | `--upstream-timeout` | Under the SDK's 10 s client timeout. Timeout → 504. |
| `max_upstream_inflight` | `256` | | Concurrent forwarded requests; beyond → 503 `retry-after: 1`. |
| `tenancy` | `shared` | `--tenancy` | `shared`: one tenant, every key shares tasks, for callers that trust each other. `per_key`: tasks separate per API key, for callers that don't ([proxy](proxy.md), "Tenancy"). |
| `tenants` / `tenants_file` | `{}` | `--tenants-file` | Key hash → tenant name (hashes from `jevstiller key-hash`; must be 32 lowercase hex). Unlisted keys follow `tenancy`. |
| `key_ttl_s` | `3600` | | How long a key stays accepted after Jev last answered a systemone request with it. Finite, ≥ 0. |
| `access_token` / `access_token_file` | none | `--access-token`, `--access-token-file` | Callers must send `x-jevstiller-token`. Never forwarded. |
| `allow_networks` | `[]` (all) | `--allow-network` (repeat) | Client CIDRs allowed to use the proxy. |
| `trust_forwarded_for` | `[]` | `--trust-forwarded-for` (repeat) | Proxies whose `X-Forwarded-For` is trusted for `allow_networks`: addresses or networks without host bits (`10.0.0.5`, `10.0.0.0/24`; `10.0.0.5/24` is an error, since uvicorn would silently ignore it). Empty: the TCP peer is used. |
| `max_body_mb` | `4.0` | `--max-body-mb` | Larger bodies get 413 (declared or streamed), except image requests (next). A zstd-compressed body that decodes to more is forwarded to Jev unread. |
| `max_image_body_mb` | `32.0` | | Body limit for `POST /v1/systemone` with Jev's `TypeSafe-Danger-Zone-Images: true` header: Jev's own limit. With `[encoder] images` unset these requests are forwarded and never parsed; with it set, they are read only for a key Jev has accepted, at most two at a time. Finite, > 0. |
| `max_large_bodies` | `16` | | Image requests with a body above `max_body_mb` held at once (each is in memory until its response is sent), counted once more than `max_body_mb` has arrived; more → 503 `retry-after: 1`. At least 1. |
| `body_timeout_s` | `120` | | A request body must arrive within this many seconds of the request; slower ones get 408 (a client that sends headers and then stalls can't hold a connection or a large-body slot). `0`: no limit. Finite, ≥ 0. |
| `max_questions` | `32` | `--max-questions` | Distinct choice questions routed per request; more → forwarded unrouted. |
| `max_encoder_wait_ms` | `200` | `--max-encoder-wait-ms` | If a local answer would wait longer than this for the shared encoder (traffic beyond its capacity), forward the request to Jev instead. `0` never forwards for this reason (requests queue). The default was chosen when Jev took ~290 ms from our machine. Where [Jev answers faster](benchmarks.md#how-far-away-is-jev-december-2026), a lower value keeps a waiting request from taking longer than Jev would, and forwards more of a burst. |
| `price_per_mtok` | `0.042` | | For cost accounting. |

### [manager]

| Key | Default | Flag | Meaning |
|---|---|---|---|
| `target_agreement` | `0.98` | `--target-agreement` | For new tasks. |
| `confidence_floor` | none | `--confidence-floor` | For new tasks: the Jev confidence below which your code treats an answer as unsure (top of this page). `none` or `0`: none. Change an existing task's with `jevstiller admin floor` or `[tasks]`. |
| `noul_cutoffs` | `[0.5]` | | For new yes/no (`noul`) tasks: the cut-off your code compares Jev's probability with, or two numbers for an unsure band (top of this page). `[]`, or `none` in the environment: forward yes/no questions as before 0.5. |
| `max_loaded` | `64` | `--max-loaded` | Tasks kept in memory (LRU). |
| `max_memory_mb` | none | | Also unload while loaded students exceed this. |
| `admit_after` / `admit_window_s` | `50` / `86400` | `--admit-after` | Requests (one per distinct question per request) within the window before a question becomes a task. |
| `max_tasks` | `10000` | `--max-tasks` | Global task cap (`task_limit`). |
| `max_tasks_per_tenant` | `1000` | `--max-tasks-per-tenant` | (`tenant_task_limit`) |
| `max_new_tasks_per_key` | `100` | `--max-new-tasks-per-key` | New tasks one API key may create per `admit_window_s` (24 h); beyond it, its new questions stay pass-through (`caller_task_limit`). Keeps one caller from filling a shared tenant's task cap. `none`: no limit. |
| `idle_ttl_days` | none | | Delete tasks unused this long (> 0). |
| `text_retention_days` | none | `--text-retention-days` | Securely blank stored request text older than this (hourly; > 0). |
| `store_text` | `true` | `--no-store-text` | `false`: keep only an HMAC and the embedding of each request. `store_text = false` under `[engine]` works too: either one saying `false` wins. |
| `train_workers` | `2` | `--train-workers` | Training processes (low priority): how many questions can train at once. Budget ≈ workers × `Config.train_threads` cores. Where there are fewer, they share them equally, with at least one thread each. |
| `blas_threads` | `1` | | BLAS threads for serving (process-wide). |

### [encoder]

| Key | Default | Flag | Meaning |
|---|---|---|---|
| `spec` | `small` | `--encoder` | `small` / `base` / `large` (bge, ONNX or torch), `hash`, `onnx:<repo>`, `torch:<model>`. The bge tiers are downloaded at a pinned commit; `onnx:<repo>` and `torch:<model>` follow the repo's main branch. The Docker image bakes in `small`; another needs `--build-arg PRELOAD_ENCODER` ([deploy](deploy.md)). |
| `backend` | `auto` | `--backend` | `onnx` / `torch` |
| `device` | `auto` | `--device` | `cpu` / `cuda` |
| `images` | none | `--images` | Learn questions about images (experimental, as Jev's images are). `auto`: SigLIP so400m on a GPU (PyTorch, ~33 ms an image on an RTX 3090), SigLIP B/16 elsewhere (ONNX, ~130 ms on 4 CPU cores), the way text picks PyTorch on a GPU. Or a name: `siglip-so400m` (the best overall), `siglip-384`, `siglip-large`, `siglip`, `clip`; or `onnx:<repo>`. `backend` and `device` apply to it as to text. Needs `pip install "jevstiller[images]"` (Pillow 13 or later), plus `jevstiller[gpu]` for PyTorch. The model downloads on first start (so400m: 3.5 GB; `siglip`'s ONNX: 372 MB); the Docker image needs it baked in (`--build-arg PRELOAD_IMAGES`, [deploy](deploy.md)). Unset: requests with images are forwarded, as before, and tasks about images are kept, unloaded. Which model does what: [coverage](coverage.md). |

**How many threads it uses.** On a CPU, one per core. Where the process may use fewer CPUs (a container's CPU limit, a cpuset, `taskset`), one per CPU it may use, and at most one per core. A limit is rounded down, so 1.5 CPUs give one thread, which leaves CPU time for trainings. While none runs, two embed more texts under load ([benchmarks](benchmarks.md#the-encoder-on-few-cpus-january-2027)). To choose the number for the ONNX encoders yourself, set ONNX Runtime's own variable, such as `ORT_INTRA_OP_NUM_THREADS=2` (ONNX Runtime 1.29 or later, as in the Docker image).

### [engine] and [tasks]

`[engine]` takes any `Config` field (first section of this page) and applies to every task. `[tasks."<key>"]` sets `target_agreement`, `mode`, `confidence_floor` and/or `cutoffs` (a yes/no task) for one task at startup. Changes made through the admin API are saved in the task's `task.json`, and survive restarts.

## Library: `ProxySettings` and `create_app`

For embedding the proxy in your own ASGI stack: `jevstiller.server.create_app(manager, ProxySettings(...), KeyRegistry(salt, ttl), admin_token=..., metrics_public=..., ready=..., closers=[...])`, with `manager` a `jevstiller.TaskManager`. `jevstiller.server` exports these four names (`create_app`, `ProxySettings`, `KeyRegistry`, `load_salt`); the rest of the proxy is internal. `ProxySettings` has the `[proxy]` fields above, with `tenant_map` in place of `tenants`, `max_body_bytes` in place of `max_body_mb` and `max_image_body_bytes` in place of `max_image_body_mb`, and without the `*_file` settings (pass the values) and `trust_forwarded_for` (a setting of the ASGI server in front).
