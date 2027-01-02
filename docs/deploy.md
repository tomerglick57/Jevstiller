# Deploying Jevstiller
<!-- title: Deploying Jevstiller: Docker, Compose and Kubernetes -->
<!-- description: One process, one data directory, anywhere that can reach Jev: the container image, Compose and Kubernetes manifests, GPU builds, configuration and upgrades. -->

One process, one data directory, anywhere that can reach Jev. The calling services change one environment variable:

```bash
export TYPESAFE_BASE_URL=http://jevstiller:8080
```

## Options

### Docker

```bash
docker run -d --name jevstiller -p 8080:8080 -v jevstiller-data:/data ghcr.io/tomerglick57/jevstiller:0.9.2
curl -s localhost:8080/readyz
```

About the image:
- Published for every release for linux/amd64 and linux/arm64: `ghcr.io/tomerglick57/jevstiller:<version>` (also `:<major>.<minor>` and `:latest`), with build provenance and an SBOM attached.
- CPU, ONNX Runtime, bge-small baked in. It runs as uid 10001, with `/data` as the volume, and needs no network except to Jev: with a model baked in, it never contacts the Hugging Face Hub ([Models and the network](#models-and-the-network)).
  - **Up to 0.9.2, ONNX Runtime in the image also sends usage reports to Microsoft**, without any request text or key. Add `-e ORT_DISABLE_TELEMETRY=1` to turn that off. Later images don't send them ([ONNX Runtime's telemetry](security.md#onnx-runtimes-telemetry)).
- It works with a read-only root filesystem when `/tmp` is writable, and with all capabilities dropped. `deploy/smoke_test.py` checks this, and more, against any image: `python deploy/smoke_test.py <image>`. CI runs it on every image build, on amd64 and on arm64.

To build it yourself: `docker build -t jevstiller .`. Every package in the build is hash-checked: the dependencies from `uv.lock`, and the build tools (the build backend, `build`, `uv`) from `build-requirements.txt`. The project is built without build isolation, so nothing unpinned is fetched. Build arguments: `PRELOAD_ENCODER` (default `small`; `base`, or empty, which downloads on first start), `PRELOAD_IMAGES` (default none; an image encoder such as `siglip`, with `EXTRAS=images`), `EXTRAS` (default none; `gpu` adds PyTorch, `images` adds Pillow), `PYTHON=3.12`.

**GPU:**
1. Build on a CUDA base image with `--build-arg EXTRAS=gpu` (adds PyTorch), e.g. start from `nvidia/cuda:13.4.3-cudnn-runtime-ubuntu24.04` and install Python 3.12 (Ubuntu 24.04's `python3`). CUDA images aren't rebuilt for every Ubuntu security update, so run `apt-get update && apt-get -y upgrade` in the build, and rebuild regularly.
2. Run with `--gpus all`. With CUDA available, the encoder runs on PyTorch automatically.

The encoder is the only GPU user. On a 16-CPU machine, bge-small encodes about 1.6–7 ms per text, and the measured student-path throughput is about 130 messages/s per process, bounded by the encoder; a GPU raises it to ~2,000/s. For fewer CPUs, see [Sizing](#sizing).

### docker compose

`docker-compose.yml` runs the image with `deploy/jevstiller.toml` and an admin token from a file:

```bash
openssl rand -hex 32 > deploy/admin-token.txt     # gitignored
docker compose up -d
```

### Kubernetes

`deploy/kubernetes/jevstiller.yaml` contains a ConfigMap (the settings), a PVC (data), a Deployment and a Service:
- The Deployment has **1 replica**, the **Recreate** strategy, non-root, a read-only root filesystem, and readiness on `/readyz` and liveness on `/healthz`.
- The admin token comes from the `jevstiller` Secret:

```bash
kubectl create secret generic jevstiller --from-literal=admin-token=$(openssl rand -hex 32)
kubectl apply -f deploy/kubernetes/jevstiller.yaml
```

If you write your own manifest, set `enableServiceLinks: false` in the pod's `spec`, as this one does, or don't call the Service `jevstiller`. Otherwise Kubernetes sets `JEVSTILLER_PORT` to the Service's address. The server takes that for its own port setting, and stops at start.

More than one replica is not supported. Each task's state is a local SQLite file, and two processes must never share a data directory (DEPLOYMENT_PLAN P2.3). Scale up with CPU/GPU on one pod, or run separate deployments for separate groups of services.

### pip

```bash
pip install jevstiller              # on a GPU machine: pip install "jevstiller[gpu]"
jevstiller serve --config jevstiller.toml
```

## Models and the network

The encoders are models from the Hugging Face Hub. Each model jevstiller ships (the text tiers and the image models) is downloaded at a pinned commit, the one the benchmarks measured, so a later change to its repo on the Hub doesn't reach your server. A model you name yourself (`onnx:<repo>`, `torch:<model>`) follows its repo's main branch. Where the server gets them:

- **An image with a model baked in** (the published image, and any build with `PRELOAD_ENCODER`, the default, or `PRELOAD_IMAGES`): `HF_HUB_OFFLINE` is set, so the server never contacts the Hub, and every model it runs with must be baked in.
  - Another text encoder (`JEVSTILLER_ENCODER=base`) needs `--build-arg PRELOAD_ENCODER=base`.
  - Images (`JEVSTILLER_IMAGES=siglip`) need `--build-arg EXTRAS=images --build-arg PRELOAD_IMAGES=siglip`, with the same name. `PRELOAD_IMAGES=auto` bakes in what `auto` picks on CPU, `siglip`.
  - A model that isn't baked in stops the server at start, with a message that names it and the build argument that adds it.
  - `PRELOAD_IMAGES` needs `PRELOAD_ENCODER`: the build stops without it.
- **An image with nothing baked in** (`--build-arg PRELOAD_ENCODER=`): the encoder is downloaded at start, into `/models`. That needs `huggingface.co`, and a writable `/models`: with a read-only root filesystem, mount a volume or a tmpfs there.
- **pip:** models are downloaded on first use into the Hugging Face cache (`~/.cache/huggingface`, or `HF_HOME`). With `HF_HUB_OFFLINE=1`, a model that isn't there at its pinned commit stops the server at start, as in the image.

The build arguments bake in the ONNX models the CPU image uses. On a GPU the encoders run on PyTorch, and need their PyTorch weights: add them to your GPU build, or leave `HF_HUB_OFFLINE` unset there.

**On a host that can reach only Jev:**
1. Use an image with every model it will run with baked in: the published image for text questions, or your own build with `PRELOAD_ENCODER`, and `EXTRAS=images` with `PRELOAD_IMAGES` for images.
2. Build or pull it where there is network, and bring it in through your registry, or with `docker save` and `docker load`.
3. Check it there: `python deploy/smoke_test.py <image>` runs it with no network at all, with each model it has, and checks that a model it lacks stops it at start.
4. Without Docker, copy in a Hugging Face cache that has the models at their pinned commits, and set `HF_HOME` to it and `HF_HUB_OFFLINE=1`. Fill it with jevstiller itself, which fetches those commits (a plain `hf download` fetches the repo's main branch, which can move). To fill one, on a machine with network: `HF_HOME=./models python -c "from jevstiller import load_encoder; load_encoder('small', backend='onnx')"` (for images, also `from jevstiller.encoders import load_image_encoder; load_image_encoder('siglip', device='cpu')`).

## Configure

Start from `deploy/jevstiller.toml`. Every key is in [configuration.md](configuration.md). The decisions worth making on day one:

| Decision | Setting | Default |
|---|---|---|
| Do all callers share trained tasks? Only callers that trust each other should ([proxy](proxy.md), "Tenancy"). | `tenancy = "shared" \| "per_key"`, or a tenants map | shared |
| Who may use the proxy? | `allow_networks`, `access_token_file` | anyone who can reach it |
| Keep request text? | `store_text`, `text_retention_days` | kept |
| Admin API and metrics | `admin_token_file` | off |
| How close to Jev? | `target_agreement` (per task via the admin API) | 0.98 |
| Does your code act on Jev's `confidence` (e.g. review below 0.6)? | `confidence_floor` (per task via the admin API) | none |
| Which Jev version? Pin one: when `jev-latest` moves, every question goes back to Jev for a while ([compatibility](compatibility.md#pin-a-jev-version)). | `TYPESAFE_DEFAULT_MODEL=jev-1.16.0`, in the calling services | `jev-latest` |
| How much CPU for training? | `train_workers` (× 2 threads each) | 2 |

Secrets (`admin_token`, `access_token`) belong in files or environment variables, not flags (flags show in the process list). `jevstiller config` prints the effective settings with secrets redacted.

### Questions about images (experimental)

Off by default: requests with images are forwarded. To learn them:

```bash
pip install "jevstiller[gpu,images]"        # on a GPU; "jevstiller[images]" on CPU
jevstiller serve --images auto              # or [encoder] images = "auto"; JEVSTILLER_IMAGES=auto
```

Images need Pillow 13 or later: older versions aren't safe with callers' images ([security](security.md#requests-with-images-experimental)). Upgrading `jevstiller` without the extra keeps the Pillow you have; with one that is too old, the server stops at start and says so.

`auto` takes the best overall model, SigLIP so400m, on a GPU, and SigLIP B/16 on CPU, where so400m takes ~3.6 s an
image, more than Jev. Name a model to pin it ([configuration](configuration.md)).

For Docker, build with the image encoder baked in, then turn it on with the same name (one that isn't baked in stops the server at start: [Models and the network](#models-and-the-network)):

```bash
docker build -t jevstiller --build-arg EXTRAS=images --build-arg PRELOAD_IMAGES=siglip .
docker run -e JEVSTILLER_IMAGES=siglip -p 8080:8080 -v jevstiller-data:/data jevstiller
```

- **What is learned:** one image per request, as the whole state or one top-level field of it, with `choice` and yes/no
  questions. Everything else is forwarded ([coverage](coverage.md)).
- **What to expect:** the first local answer after about 3,500 requests, as with text. In replays with the default
  settings and so400m, 27% of the last 1,000 of 5,444 requests were answered locally for a question with 101 dishes,
  and 39% of the last 1,000 of 7,559 for one with 16 document types
  ([experiments](https://github.com/tomerglick57/Jevstiller/blob/main/experiments/README.md)). Until 0.6.3 the 101
  dishes reached 3%, because a class needed 50 of Jev's answers before the student could give it; now it needs 5
  (`min_samples_per_class`).
- **Speed:** on an RTX 3090, so400m takes ~33 ms per image (~21 ms batched) and ~2 GB of GPU memory; on 4 CPU cores
  SigLIP B/16 takes ~130 ms.
  Text takes ~10 ms. An image request to Jev took ~280 ms from our test machine in October 2026.
  The image encoder has its own queue, so image traffic doesn't slow text tasks. Requests that would wait for it longer
  than `max_encoder_wait_ms` go to Jev unrecorded, so on a busy CPU an image task learns slowly; a GPU is much faster.
- **Keys:** an image request is read only for a key Jev has accepted. A new key's first image request goes to Jev
  unread, and its answer accepts the key; at most two image requests are read at once.
- **Experimental:** TypeSafe calls Jev's images not for production, and may change their format between releases.

### TLS and reverse proxies

- **Built in:** `ssl_certfile` + `ssl_keyfile`. Callers then use `https://`, and need to trust the certificate.
- **Behind a reverse proxy or load balancer:** terminate TLS there. If you use `allow_networks`, list the proxy's address in `trust_forwarded_for` and make sure it **overwrites or appends** `X-Forwarded-For` rather than passing the client's value through. Without `trust_forwarded_for`, the TCP peer is used and `X-Forwarded-For` is ignored.
- **Timeouts:** keep the proxy's upstream timeout (9 s) under the SDK's 10 s client timeout. A load balancer in front should allow at least 10 s.

### Sizing

Measured on a 16-vCPU VM, and the CPU on servers with 1 to 4 CPUs (docs/benchmarks.md):

| Resource | Guide |
|---|---|
| CPU | Most of it goes to the text encoder. One CPU embeds about 90–160 short messages per second on x86-64 and 40–50 on ARM64, and two CPUs 120–380 and 75–90 ([benchmarks](benchmarks.md#the-encoder-on-few-cpus-january-2027)). The rest of a locally answered request takes a few more ms of CPU. What the encoder has no time for is forwarded to Jev. Trainings come on top, in bursts of up to `train_workers × 2` cores at low priority. Start with 2–4 CPUs, and take more on ARM64 or for hundreds of requests per second. |
| Memory | ~70 MB base, the encoder (~150 MB for bge-small ONNX), and ~2–8 MB per loaded task (`max_loaded`, default 64). Plan 2 GB, and cap it with `max_memory_mb`. Set `max_loaded` above the number of tasks that are active at once: below it, tasks reload from disk many times a second. That is safe (memory stays flat: a 20-minute soak with 20 active tasks and `max_loaded = 12` held ~160 MB, and the audit and calibration draws continue across reloads) but costs CPU and disk reads, and slows each task's learning. |
| Disk | Per task, bounded. The store keeps at most ~80,000 rows (`max_train_samples` + `max_calib_samples` + `keep_local_rows`) of ~3–4 KB each (text, embedding, answers and indexes): ~300 MB for a busy task, less for a quiet one. Add ~8 MB per kept model version (production, shadow and at most `keep_versions`, 3, of each finished state). `idle_ttl_days` deletes tasks nobody uses. |
| Network | To the upstream (`api.typesafe.ai:443`) and from the callers. Nothing else from an image with its models baked in ([outgoing connections](security.md#outgoing-connections)). |

## Upgrade

1. `jevstiller backup --data-dir /data --out /backups/$(date +%F)`. This is safe while serving.
2. Deploy the new version: stop the old one, then start the new one (never both on one data directory).
3. Stores migrate themselves on open (schema version). Tasks re-key themselves if the key scheme changed. Both are logged.
4. Check `/readyz`, `jevstiller admin stats`, and the `jevstiller_requests_total` metric.

To roll back, restore the backup into an empty data directory with `jevstiller restore`, and run the old version.
