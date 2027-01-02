"""Check a Jevstiller container image end to end: python deploy/smoke_test.py [IMAGE]  (default jevstiller:latest)

Runs the image on a private Docker network next to a mock Jev (this script, run in the same image), and checks:
- /healthz and /readyz, as a non-root user, with a read-only root filesystem and every capability dropped;
- a /v1/systemone request is forwarded with the caller's key and Jev's answer comes back unchanged; a key Jev
  rejects gets Jev's 401;
- the task is admitted and recorded (admin API), and /metrics needs the admin token;
- neither CA bundle in the image (certifi's, the system's) trusts a root whose intermediates' keys are public, and
  the image has no pip;
- ONNX Runtime's telemetry is off, in the server and in the image;
- the models: with any baked in, the image is offline (it needs no network except to Jev), so with no network at all
  it gets ready with each model it has, and a model it doesn't have (another text encoder, an image encoder, images
  without Pillow) stops it at start with a message naming the build argument, not a traceback. With none baked in,
  it downloads its encoder at start (needs huggingface.co);
- `docker stop` shuts it down cleanly, and the log has no traceback.

It reads what the image has baked in from the image itself, so it checks any build of the Dockerfile:
`--build-arg EXTRAS=images --build-arg PRELOAD_IMAGES=siglip`, `PRELOAD_ENCODER=base` or none.

Standard library only; needs the docker CLI (and no shared filesystem with the daemon). CI runs it on every image build
(.github/workflows/docker.yml).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "smoke-test-key"
ADMIN = "smoke-test-admin-token-0123456789"
LABELS = ["billing", "technical", "other"]
REQUEST = {"state": "My invoice is wrong", "model": "jev-latest",
           "questions": {"team": {"type": "choice", "instructions": "Which team handles this?",
                                  "criteria": {c: "" for c in LABELS}}}}
# SHA-256 of root certificates whose intermediates' private keys are public (eMudhra, 2026-10-17; Debian DSA-6572-1)
COMPROMISED_ROOTS = {
    "86a1ecba089c4a8d3bbe2734c612ba341d813e043cf9e8a862cd5c57a36bbe6b": "emSign ECC Root CA - G3",
    "d7a7a0fb5d7e2731d771e9484ebcdef71d5f0c3e0a2948782bc83ee0ea699ef4": "AAA Certificate Services",
}


class MockJev(BaseHTTPRequestHandler):
    def do_POST(self):                                        # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if self.headers.get("authorization") != f"Bearer {KEY}":
            return self._send(401, {"detail": "invalid API key"})
        answers = {name: {"type": "choice", "choice": "billing", "confidence": 0.9,
                          "probabilities": {"billing": 0.9, "technical": 0.05, "other": 0.05}}
                   for name in body.get("questions", {})}
        self._send(200, {"model": "jev-smoke-1", "answers": answers, "usage": {"input_tokens": 12, "output_tokens": 1}})

    def _send(self, status: int, data: dict) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("x-typesafe-request-id", "req_smoke")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def docker(*args: str, check: bool = True) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"docker {' '.join(args)} failed:\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def http(method: str, url: str, body: dict | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, method=method, headers={"content-type": "application/json", **(headers or {})},
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


# What the image has baked in, read from the image: its hub mode, and which of jevstiller's models are in its cache.
BAKED = """
import importlib.util, json, os
from huggingface_hub import try_to_load_from_cache
from jevstiller.encoders import IMAGE_MODELS, TIERS
from jevstiller.encoders._hub import revision
has = lambda repo, file: isinstance(try_to_load_from_cache(repo, file, revision=revision(repo)), str)
print(json.dumps({"offline": os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE"),
                  "text": [t for t, (_, repo) in TIERS.items() if has(repo, "onnx/model.onnx")],
                  "images": [n for n, m in IMAGE_MODELS.items() if m["onnx"] and has(*m["onnx"])],
                  "pillow": importlib.util.find_spec("PIL") is not None}))
"""


def baked(image: str) -> dict:
    return json.loads(docker("run", "--rm", "--network", "none", "--entrypoint", "python", image, "-c", BAKED))


def wait_ready(url: str, container: str, seconds: float = 180) -> dict:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            status, _, body = http("GET", url)
            if status == 200:
                return json.loads(body)
        except OSError:
            pass
        if docker("inspect", "-f", "{{.State.Running}}", container) != "true":
            raise SystemExit(f"container exited:\n{docker('logs', container, check=False)}")
        time.sleep(1)
    raise SystemExit(f"not ready after {seconds:.0f} s:\n{docker('logs', container, check=False)}")


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        raise SystemExit(1)


HARDENED = ["--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]


def main(image: str) -> None:
    name = f"jevstiller-smoke-{os.getpid()}"
    net, mock, label = f"{name}-net", f"{name}-jev", f"jevstiller-smoke={os.getpid()}"
    has = baked(image)
    print(f"the image: {'offline' if has['offline'] else 'online'}; text encoders baked in: {has['text'] or 'none'}; "
          f"image encoders: {has['images'] or 'none'}; Pillow: {'yes' if has['pillow'] else 'no'}")
    # with nothing baked in, the encoder is downloaded at start: into /models, read-only with the root filesystem
    models = [] if has["offline"] else ["--tmpfs", "/models:mode=1777"]
    docker("network", "create", net)
    try:
        with open(__file__) as f:                           # as source: the daemon may not see this file's directory
            docker("run", "-d", "--name", mock, "--label", label, "--network", net, "--entrypoint", "python",
                   image, "-c", f.read(), "--mock-jev", "8000")
        docker("run", "-d", "--name", name, "--label", label, "--network", net, "-p", "127.0.0.1::8080", *HARDENED,
               *models, "-e", f"JEVSTILLER_UPSTREAM=http://{mock}:8000", "-e", f"JEVSTILLER_ADMIN_TOKEN={ADMIN}",
               "-e", "JEVSTILLER_ADMIT_AFTER=1", image)
        base = "http://" + docker("port", name, "8080/tcp").splitlines()[0].replace("0.0.0.0", "127.0.0.1")
        run_checks(image, name, base, label, has)
    finally:
        for c in docker("ps", "-aq", "--filter", f"label={label}", check=False).split():
            docker("rm", "-f", c, check=False)
        docker("network", "rm", net, check=False)
    print("smoke test passed")


def ready_without_network(image: str, label: str, env: dict[str, str]) -> str:
    """/readyz of the image run with no network at all, with `env`; the log if it never answers."""
    c = docker("run", "-d", "--label", label, "--network", "none", *HARDENED,
               *[a for k, v in env.items() for a in ("-e", f"{k}={v}")], image)
    probe = ("import json, time, urllib.request\n"
             "for _ in range(180):\n"
             "    try:\n"
             "        r = json.load(urllib.request.urlopen('http://127.0.0.1:8080/readyz', timeout=2))\n"
             "        print(json.dumps(r)); break\n"
             "    except Exception:\n"
             "        time.sleep(1)\n")
    out = docker("exec", c, "python", "-c", probe, check=False)
    return out or docker("logs", c, check=False) or "no answer"


def stops_at_start(image: str, label: str, env: dict[str, str]) -> tuple[int | None, str]:
    """(exit code, log) of the image run with no network and `env`, expected to stop at start (None: still up)."""
    c = docker("run", "-d", "--label", label, "--network", "none", *HARDENED,
               *[a for k, v in env.items() for a in ("-e", f"{k}={v}")], image)
    for _ in range(120):
        if docker("inspect", "-f", "{{.State.Running}}", c) != "true":
            break
        time.sleep(1)
    else:
        return None, docker("logs", c, check=False)
    logs = subprocess.run(["docker", "logs", c], capture_output=True, text=True)
    return int(docker("inspect", "-f", "{{.State.ExitCode}}", c)), logs.stdout + logs.stderr


def check_stops(image: str, label: str, env: dict[str, str], must_say: list[str], what: str) -> None:
    code, log = stops_at_start(image, label, env)
    said = all(m in log for m in must_say) and "Traceback" not in log
    check(code == 1 and said, f"{what}: stops at start saying so" + ("" if code == 1 and said else
                                                                    f" (exit {code}):\n{log[-1500:]}"))


def run_checks(image: str, name: str, base: str, label: str, has: dict) -> None:
    ready = wait_ready(f"{base}/readyz", name)
    check(ready.get("ready") is True and all(ready["checks"].values()), f"/readyz: {ready['checks']}")
    check(http("GET", f"{base}/healthz")[0] == 200, "/healthz")
    check(docker("exec", name, "id", "-u") == "10001", "runs as uid 10001")

    # TLS to Jev is verified with certifi's bundle (the proxy, httpx) or the system's (truststore, ssl)
    probe = ("import certifi, hashlib, ssl\n"
             "for f in (certifi.where(), '/etc/ssl/certs/ca-certificates.crt'):\n"
             "    ders = ssl.create_default_context(cafile=f).get_ca_certs(binary_form=True)\n"
             "    print(f, len(ders), *sorted({hashlib.sha256(d).hexdigest() for d in ders} & BAD))\n")
    for line in docker("exec", name, "python", "-c", f"BAD = {set(COMPROMISED_ROOTS)!r}\n{probe}").splitlines():
        path, count, *bad = line.split()
        check(int(count) > 0 and not bad, f"{path}: {count} roots, none compromised"
              + "".join(f"; trusts {COMPROMISED_ROOTS[b]}" for b in bad))
    check(docker("exec", name, "python", "-c", "import importlib.util; print(importlib.util.find_spec('pip'))")
          == "None", "no pip in the image")
    # with its telemetry on, ONNX Runtime makes these files as soon as it is imported, before it sends anything: the
    # server, or this probe, which doesn't go through jevstiller
    probe = ("import onnxruntime, pathlib\n"
             "files = [f for d in ('/data', '/tmp') for f in pathlib.Path(d).rglob('*')]\n"
             "print(*(f for f in files if f.name in ('deviceid', '.ses')))")
    left = docker("exec", name, "python", "-c", probe)
    check(not left, "ONNX Runtime's telemetry is off" + (f": it made {left}" if left else ""))

    status, headers, body = http("POST", f"{base}/v1/systemone", REQUEST, {"authorization": f"Bearer {KEY}"})
    answer = json.loads(body)
    check(status == 200 and headers.get("x-jevstiller-source") == "upstream"
          and answer["answers"]["team"]["choice"] == "billing" and answer["model"] == "jev-smoke-1",
          "a systemone request is forwarded and Jev's answer relayed")
    status, _, _ = http("POST", f"{base}/v1/systemone", REQUEST, {"authorization": "Bearer wrong-key"})
    check(status == 401, "a key Jev rejects gets Jev's 401")

    auth = {"authorization": f"Bearer {ADMIN}"}
    status, _, body = http("GET", f"{base}/jevstiller/v1/tasks", headers=auth)
    check(status == 200 and len(json.loads(body)) == 1, "the question became a task (admin API)")
    check(http("GET", f"{base}/metrics")[0] == 401, "/metrics needs the admin token")
    status, _, body = http("GET", f"{base}/metrics", headers=auth)
    check(status == 200 and b"jevstiller_requests_total" in body, "/metrics with the admin token")

    check_models(image, label, has)

    docker("stop", "-t", "30", name)
    check(docker("inspect", "-f", "{{.State.ExitCode}}", name) == "0", "docker stop: clean exit")
    logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True)
    check("Traceback" not in logs.stdout + logs.stderr, "no traceback in the log")


def check_models(image: str, label: str, has: dict) -> None:
    """The image's models and the network (docs/deploy.md, "Models and the network")."""
    from_cache = "isn't in the local model cache"
    if not has["offline"]:                                  # nothing baked in: it downloaded its encoder at start
        check(not has["text"] and not has["images"], "online only with nothing baked in")
        print("skip  the checks without network: nothing is baked in")
        return
    out = ready_without_network(image, label, {})               # its own encoder (JEVSTILLER_ENCODER), baked in
    check('"ready": true' in out, f"ready with no network (encoder baked in): {out}")
    for model in has["images"] if has["pillow"] else []:
        out = ready_without_network(image, label, {"JEVSTILLER_IMAGES": model})
        check('"ready": true' in out, f"ready with no network, images on ({model}, baked in): {out}")
    if (tier := next((t for t in ("base", "large", "small") if t not in has["text"]), None)) is not None:
        check_stops(image, label, {"JEVSTILLER_ENCODER": tier}, [from_cache, f"--build-arg PRELOAD_ENCODER={tier}"],
                    f"a text encoder not baked in ({tier})")
    if not has["pillow"]:
        check_stops(image, label, {"JEVSTILLER_IMAGES": "siglip"}, ["jevstiller[images]", "--build-arg EXTRAS=images"],
                    "images on, without Pillow in the image")
    elif (other := next((m for m in ("siglip", "siglip-384", "clip") if m not in has["images"]), None)) is not None:
        check_stops(image, label, {"JEVSTILLER_IMAGES": other}, [from_cache, f"--build-arg PRELOAD_IMAGES={other}"],
                    f"an image encoder not baked in ({other})")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mock-jev"]:                        # inside the mock's container
        ThreadingHTTPServer(("0.0.0.0", int(sys.argv[2])), MockJev).serve_forever()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "jevstiller:latest")
