# Operating Jevstiller
<!-- title: Operating Jevstiller: health checks, status page, admin CLI and metrics -->
<!-- description: Health and readiness endpoints, the status page, the admin API and CLI, Prometheus metrics, logs, what is on disk, and what to do in common situations. -->

## Is it healthy?

| Check | Healthy |
|---|---|
| `GET /healthz` | `{"ok": true}` (the process answers) |
| `GET /readyz` | 200 `{"ready": true, "checks": {"manager", "encoder"}}`; 503 names the failing check |
| `jevstiller admin stats` | tasks, loaded, training queue, request counters |
| `/jevstiller/status` | the status page, in a browser (below) |
| `/metrics` | see below |

## The status page

Open `http://<proxy>:8080/jevstiller/status` in a browser. Log in with any user name and the admin token as the password. The page shows:
- how much is answered locally since start;
- each task (the 200 most recently used): its tenant and question, what it's doing (learning, answering locally, a candidate in shadow, fallback to Jev), its local share, its agreement with Jev on the audit channel with the interval and `OK` / `inconclusive` / `BROKEN`, and how often its own answers differ from Jev's ([below](#reading-a-status-report));
- recent events (promotions, drift, teacher changes).

Details:
- **Read-only.** Change things with `jevstiller admin`.
- **Cheap:** it refreshes every 30 s, is drawn at most every 5 s, and reads only tasks that are already loaded. Viewing it never loads a task or counts as using it.
- **Off (404) without an admin token.**
- **With `access_token` set,** every request needs `x-jevstiller-token`, and a browser can't add it. Open the page through a reverse proxy that adds the header, or from an allowed network without the access token.
- **Safe to show caller data:** the questions, tenant names and class names on it come from callers. They are HTML-escaped, and the page runs no scripts, with a Content-Security-Policy that forbids them.

## The admin API and CLI

Enable it with `admin_token_file` (or `JEVSTILLER_ADMIN_TOKEN`). The CLI reads the token from `--token-file`, `--token` or `JEVSTILLER_ADMIN_TOKEN`, and the URL from `--url` or `JEVSTILLER_ADMIN_URL`. Without them it uses the server's own settings (the same config file and `JEVSTILLER_*` variables), so next to the server no flags are needed: `docker exec jevstiller jevstiller admin tasks`. The server's own token is used only when no URL is given: with `--url` or `JEVSTILLER_ADMIN_URL`, pass that server's token too.

```bash
jevstiller admin tasks                       # every task: key, tenant, model, classes, modality, target, floor, mode, last seen
jevstiller admin tasks <tenant>              # one tenant's tasks
jevstiller admin status <key>                # the status report (below); --json for the raw data
jevstiller admin versions <key>              # student versions and their states
jevstiller admin target <key> 0.99           # change the target agreement (persisted): applies at once, no retrain
jevstiller admin floor <key> 0.6             # set the confidence floor (persisted; "none" removes it): retrains for it
jevstiller admin cutoffs <key> 0.8           # a yes/no task's cut-off (persisted), or 0.4,0.6 for an unsure band
jevstiller admin mode <key> teacher_only     # pin a mode: auto | teacher_only | cascade (persisted); "mode <key>" with no value unpins
jevstiller admin train <key>                 # train a candidate now (waits)
jevstiller admin promote <key> student:v3    # force a version into production
jevstiller admin rollback <key>              # back to the previous production version
jevstiller admin delete <key>                # delete the task and all its data
jevstiller admin delete-tenant <tenant>      # delete every task of a tenant
jevstiller admin stats
```

The same endpoints over HTTP are listed in `jevstiller/_admin.py` (`/jevstiller/v1/...`, `Authorization: Bearer <admin token>`).

A task about images can't load on a server with images off (after a restart without `images`, or without `jevstiller[images]`). `admin tasks` lists it with the reason in `unavailable`, `status`, `versions`, `train`, `promote` and `rollback` answer 409 with it, and the status page shows it as "images off". Its requests go to Jev meanwhile. Its settings can still be changed, and `delete` removes it.

### Reading a status report

An example, from the end of a benchmark replay (AG News):

```text
Task: ag_news   version c65d5be9ce9e   mode: cascade   audit rate 2%
Production: student:v2   Shadow: -
Requests: 18,000   student 64.9%   teacher 35.1%
Channels: audit 370   bootstrap 3,500   deferred 2,445   student 11,685
Teacher calls: 6,315   avoided: 11,685   spent $0.1141   avoided $0.2110
Agreement with teacher (audit, n=172): 98.26% [95.55%, 99.52%]   target 98%   inconclusive (need more audit samples)
  of the student's own answers (n=149), 2.0% differ from the teacher's [0.6%, 5.1%]
  note: agreement with the teacher is not accuracy.
Labelled: train 5,537   calib 778   teacher jev:jev-1.13.0
Policy: conf>=0.821 ood<=0.419  expected coverage 85.2%  disagreement bound 1.60% of requests
```

- **mode:** `cascade` when a student answers. `teacher_only` before the first student, after a fallback, or while the student isn't checked against the current target or cut-offs.
- **Agreement:** measured on the audit channel, with a 95% interval. `OK` means the lower bound is above the target. `inconclusive` means there aren't enough audit samples yet. `BROKEN` means the upper bound is below the target, and the task falls back to Jev by itself.
- **Of the student's own answers:** how often an answer the student gives differs from Jev's, measured on the audited requests it would have answered itself. The target doesn't limit this number. It limits differing answers per request, forwarded ones included: with a 98% target and a tenth of requests answered locally, up to a fifth of the local answers could differ. Look here if a local answer that differs costs you more than a forwarded request. In the JSON: `local_disagreement`, its bounds `local_disagreement_lb` and `local_disagreement_ub`, and `audit_local_n`.
- **Policy:** the confidence a local answer needs, and what the calibration rows say about it. "No confidence threshold meets the target" means everything goes to Jev until a student that meets it passes shadow.
- **teacher:** the Jev version the task learns from (its lineage). A change is logged once, as `teacher_changed`.
- **Waiting for a first student:** the samples still missing, and any rare classes that block training.

Agreement is with Jev, not accuracy.

### Changing the target

`jevstiller admin target <key> 0.99` applies at once and needs no retrain: the student stays, and the confidence it needs to answer is picked again on the task's calibration rows (event `recalibrated`).
- **After a raise**, nothing is answered locally until the new threshold is in place, usually a second or two.
- **If no threshold meets the new target**, everything goes to Jev until a newly trained student meets it. `status` says so.
- **Up to 0.6.3** a raised target was stored and shown, but the old threshold kept answering.

## Metrics (`GET /metrics`, Prometheus)

| Metric | What |
|---|---|
| `jevstiller_requests_total{route, source}` | `route` = systemone / passthrough; `source` = local / upstream |
| `jevstiller_request_duration_seconds{source}` | Latency of systemone requests, local vs forwarded |
| `jevstiller_questions_total{outcome}` | Questions answered locally, or why they went to Jev (`co_deferred`, `key_unverified`, `not_admitted`, `unsupported`, …) |
| `jevstiller_upstream_responses_total{status}` | Jev's `2xx` / `4xx` / `5xx`, or the proxy's own: `timeout` (504), `unreachable` / `error` (502), `invalid_url` (400), `backoff` (429 during `retry-after`), `overload` (503). `retried` counts the one retry of a connection Jev had just closed. |
| `jevstiller_upstream_duration_seconds` | Jev latency as seen by the proxy |
| `jevstiller_unrouted_total{reason}` | `/v1/systemone` requests forwarded without routing or recording: `images` (requests with images, when `[encoder] images` is unset), `image_scope` (with it set: outside what is learned, e.g. several images), `image_invalid` (breaks one of Jev's image rules: Jev refuses it too), `image_unreadable`, `key_unverified` (an image request from a key Jev hasn't accepted yet: forwarded unread, and Jev's answer accepts the key), `content_encoding` (a compressed body the proxy doesn't read: anything but one zstd frame within the body limit), `not_understood`, `no_choice`, `too_many_questions`, `overloaded` (also: more than two image requests being read at once), `proxy_error` |
| `jevstiller_rejected_total{reason}` | Refused by the proxy: `network`, `token`, `duplicate_auth`, `path`, `body`, `large_bodies` (503: more than `max_large_bodies` image requests above `max_body_mb` at once), `body_timeout` (408: the body didn't arrive within `body_timeout_s`) |
| `jevstiller_tasks`, `jevstiller_tasks_loaded`, `jevstiller_student_memory_bytes` | Task counts and memory |
| `jevstiller_training_jobs{state}` | `running` / `queued` |
| `jevstiller_verified_keys` | API keys currently accepted |
| `jevstiller_task_teacher_calls_per_minute{task, production, mode}` | Per loaded task: how much training it would save |
| `jevstiller_encoder_wait_seconds` | How long a request would now wait for the shared encoder. Above `max_encoder_wait_ms`, requests are forwarded (`questions_total{outcome="overloaded"}`). |
| `jevstiller_store_dropped_records_total` | Records the sample stores could not write (disk full, I/O errors). Serving goes on; those requests just don't train anything. |
| `jevstiller_data_dir_writable` | 1 if the data directory accepts writes, 0 if not (a full disk?). Readiness doesn't depend on it. |

Useful alerts:
- **Local share:** `rate(requests_total{source="local"}) / rate(requests_total)` dropping suddenly usually means a fallback. Check the tasks' status for `fallback` or `teacher_changed` events.
- **Upstream errors:** `upstream_responses_total{status=~"5xx|timeout|unreachable"}` rising means Jev is struggling. Callers see Jev's errors for forwarded requests; local answers continue.
- **Queued training:** `training_jobs{state="queued"}` growing for hours means training can't keep up. Raise `train_workers` or cores.
- **Refusals:** `rejected_total` rising means misconfigured callers (token, network) or abuse.
- **Disk nearly full:** below `min_free_disk_mb` (1 GiB) free, new rows are stored without their text, so they take a few KB each and old ones are still pruned.
- **Disk full:** the proxy keeps answering, and requests are not recorded (`jevstiller_store_dropped_records_total` rises, `jevstiller_data_dir_writable` is 0). Readiness doesn't fail on it, so a full disk never takes the proxy out of service.
- **Dropped records:** any increase in `store_dropped_records_total` means the disk is full or failing. Requests are still answered, but nothing new is learned, and a task's audit statistics go stale.
- **Loads:** `jevstiller admin stats` shows `loads`. If it climbs by more than a few per minute, there are more active tasks than `max_loaded`: raise it.

## Logs

With `log_format = "json"` there is one JSON object per line. Each `/v1/systemone` request produces an access-log line (`logger: jevstiller.access`) with these fields: `source`, `status`, `request_id`, `latency_ms`, `questions`, `tenant`, `tasks` (keys), `reasons` (counts), and `reason` when the request was forwarded without routing (`not_understood`, `content_encoding`, `images`, `no_choice`, `too_many_questions`, `overloaded`, `proxy_error`). The line never contains an API key or request text.

Events worth watching (logger `jevstiller`):

| Event | Meaning |
|---|---|
| `task … admitted` | A question became a task |
| `teacher model changed` | Jev's resolved version moved; the task falls back or raises auditing. Logged once per change, not at every start |
| `training failed` | Retried later |
| `training pool broke` | A worker died (e.g. out of memory); the pool is replaced |
| `sample store … dropped N records` | A write failed (disk full); logged at most once a minute per task |
| `re-keyed task` | Migration on start |

## Data

- **Backup:** `jevstiller backup --data-dir /data --out /backups/<date>`. It is consistent while serving: SQLite's online backup, and the version files copied after the registry index. It includes `key-salt`.
- **Restore:** stop the server, then `jevstiller restore --from /backups/<date> --data-dir /data`. The data dir must be empty, or use `--force`.
- **Delete a task or tenant:** `jevstiller admin delete <key>`, `jevstiller admin delete-tenant <tenant>`. This removes its directory: samples, models and `task.json`.
- **Stop storing text:** `store_text = false` for new rows. Blank existing text with `text_retention_days` (applied hourly, securely deleted).
- **Lost `key-salt`:** a new one is created on start. Every key hash changes, so update the tenants map, and callers are re-verified by Jev on their next request. Tasks and models are unaffected.

## Common situations

| Symptom | Likely cause | What to do |
|---|---|---|
| Nothing is answered locally | Tasks not admitted yet (`admit_after`), the first student still collecting (`status` shows what it waits for), a target no threshold meets (`status` says so), or the caller's key not yet accepted | `jevstiller admin tasks` / `status <key>`; wait, or lower the target, `admit_after` (`[manager]`) or `min_train_samples` / `min_calib_samples` (`[engine]`) |
| A task stopped answering locally | Fallback: audit agreement confidently below target, or Jev's model changed | `status <key>` events; it retrains by itself on answers from the fallback on (`since_id`), usually within a few thousand requests. `mode <key> teacher_only` to hold it while you investigate. `mode <key> auto` ends a fallback by hand (serving the old student again). |
| "classes below N … blocking" | Rare classes with `rare_classes = "wait"`, or fewer than two classes with enough samples yet | Wait, or use the default, `rare_classes = "defer"` (`[engine]`) |
| Nothing is answered locally, and `jevstiller_unrouted_total{reason="content_encoding"}` grows | Callers compress request bodies in a way the proxy doesn't read: a coding other than zstd, or a zstd body that decodes to more than `max_body_mb` | Send zstd (the SDK's default from 0.7.5) or no compression (`TypeSafeClient(compression=False)`), or raise `max_body_mb` |
| `admin status <key>` answers 409, "images are off on this server" | A task about images, on a server restarted with images off | Turn images on again with the same encoder to use it (another encoder makes it learn again), or `admin delete <key>` |
| The server stops at start: "… isn't in the local model cache, and HF_HUB_OFFLINE is set" | It is set to use a model that isn't baked into the image (another text encoder, or images), or, outside Docker, the cache doesn't hold the model at its pinned commit | Build it in with the build argument the message names; outside Docker, fill the cache with jevstiller itself ([deploy](deploy.md), "Models and the network") |
| The server stops at start: `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'` | Jevstiller 0.6.3 or earlier, installed with pip next to tokenizers 1.0 (December 2026) | Upgrade Jevstiller, or `pip install "tokenizers<1"` |
| `pip install jevstiller` stops over `onnxruntime`, or gave you 0.3.1 | ONNX Runtime, which every release since 0.3.2 needs, has no build for your system: Python 3.15, Alpine (musl), or an Intel Mac with Python 3.14. Until 2026-12-25, `pip` installed 0.3.1 there | Use Python 3.11 to 3.14 (up to 3.13 on an Intel Mac), or the container image. Don't run 0.3.1 (September 2026): it lacks every fix since, security fixes included |
| Behind a firewall, the server takes many minutes to start, or stops with `ConnectTimeout` | Jevstiller 0.9.2 and earlier ask the Hugging Face Hub about the model at every start, even with the model on the machine. A firewall that drops the packets leaves them waiting for an answer | Upgrade. If you named the model yourself, or can't upgrade, start the server with `HF_HUB_OFFLINE=1` once the model is on the machine ([deploy](deploy.md), "Models and the network") |
| The server connects to `mobile.events.data.microsoft.com` | ONNX Runtime's telemetry, in 0.9.2 and earlier. No request text or key is in it ([security](security.md#onnx-runtimes-telemetry)) | Upgrade, or start the server again with `ORT_DISABLE_TELEMETRY=1`. Blocking that host does no harm |
| Callers get 401 from the proxy | `access_token` set and the caller doesn't send `x-jevstiller-token` | Add the header in the SDK: `TypeSafeClient(headers={"x-jevstiller-token": ...})` |
| Callers get 403 | Client network not in `allow_networks` | Add the CIDR, or `trust_forwarded_for` for a reverse proxy |
| Callers get 413 | Body larger than `max_body_mb` | Raise it (Jev's own limit is ~64k tokens) |
| Callers get 429 from the proxy | Jev rate-limited that key; the proxy waits out `retry-after` | Nothing; it clears by itself |
| Memory grows | Many loaded tasks | Lower `max_loaded` or set `max_memory_mb` |
| Local share drops at peak times; `questions_total{outcome="overloaded"}` rising | Traffic beyond the encoder's capacity; the excess is forwarded to Jev | A GPU, more cores, or a smaller encoder. Forwarding is the safe overflow: answers stay correct, only Jev usage rises. |
| `loads` climbing fast, local share low | More active tasks than `max_loaded`: tasks keep reloading | Raise `max_loaded` (a few MB per task) |
| Disk full | Samples can't be written | Serving continues (local and forwarded). Free space; `store_dropped_records_total` stops rising and learning resumes by itself. |
| The server was killed (`kill -9`, OOM) | — | Restart it. SQLite recovers its journal, half-built versions are discarded, and training workers of the dead process exit by themselves within seconds. |
