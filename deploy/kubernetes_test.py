"""Check deploy/kubernetes/jevstiller.yaml in a real cluster: python deploy/kubernetes_test.py [IMAGE]

Creates a cluster with kind, applies the file as docs/deploy.md says, and checks that
- the pod starts and gets ready;
- the Service answers a request from another pod, with the answer of a mock Jev (deploy/smoke_test.py's);
- when the pod is deleted, the next one gets ready, still has the recorded question, and answers too.

The last one matters: a pod that starts while the Service exists finds the Service's address in its environment
(JEVSTILLER_PORT=tcp://...), unless the file switches that off. Up to 0.9.2 it didn't, and the server stopped at start.

The cluster pulls the image that the file names. With IMAGE, a local image takes its place, under the same name.

Standard library only; needs docker, kind and kubectl. Uses a kubeconfig of its own, so it touches no other cluster.
.github/workflows/kubernetes.yml runs it when the file changes, and release-check.yml before and after each release.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import smoke_test
from smoke_test import check

MANIFEST = Path(__file__).parent / "kubernetes" / "jevstiller.yaml"
CLUSTER = f"jevstiller-test-{os.getpid()}"
ASK = f"""
import json, time, urllib.request
request = urllib.request.Request(
    "http://jevstiller.default.svc:8080/v1/systemone", json.dumps({smoke_test.REQUEST!r}).encode(),
    {{"authorization": "Bearer {smoke_test.KEY}", "content-type": "application/json"}})
for _ in range(15):                     # the Service takes a moment to see that the pod is ready
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            print(r.headers["x-jevstiller-source"], json.load(r)["answers"]["team"]["choice"])
        break
    except OSError as e:
        error = e
        time.sleep(1)
else:
    print(error)
"""


def run(*args: str | Path) -> str:
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{' '.join(map(str, args))[:300]} failed:\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def kubectl(*args: str | Path) -> str:
    return run("kubectl", *args)


def ready_pod(after: str = "") -> str:
    """The name of the server's pod, once it is ready. `after`: the pod it replaces."""
    end = time.time() + 180
    while time.time() < end:
        for pod in json.loads(kubectl("get", "pods", "-l", "app=jevstiller", "-o", "json"))["items"]:
            name, status = pod["metadata"]["name"], pod["status"]
            if name == after:
                continue
            if any(c["type"] == "Ready" and c["status"] == "True" for c in status.get("conditions", [])):
                return name
            if any(c["restartCount"] for c in status.get("containerStatuses", [])):
                raise SystemExit(f"FAIL  the server stops at start. The end of its log:\n"
                                 f"{kubectl('logs', name, '--previous', '--tail', '12')}")
        time.sleep(1)
    raise SystemExit(f"FAIL  no pod is ready after 3 minutes:\n{kubectl('describe', 'pods', '-l', 'app=jevstiller')}")


def main(image: str | None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["KUBECONFIG"] = f"{tmp}/kubeconfig"
        run("kind", "create", "cluster", "--name", CLUSTER, "--wait", "2m")
        try:
            run_checks(image)
        finally:
            run("kind", "delete", "cluster", "--name", CLUSTER)
    print("Kubernetes test passed")


def run_checks(image: str | None) -> None:
    named = re.search(r"^ *image: *(\S+)", MANIFEST.read_text(), re.MULTILINE)[1]
    if image:
        run("docker", "tag", image, named)
        run("kind", "load", "docker-image", named, "--name", CLUSTER)

    kubectl("create", "secret", "generic", "jevstiller", f"--from-literal=admin-token={secrets.token_hex(32)}")
    kubectl("apply", "-f", MANIFEST)
    pod = ready_pod()
    version = kubectl("exec", pod, "--", "python", "-c", "import jevstiller; print(jevstiller.__version__)")
    check(True, f"the pod starts: Jevstiller {version}, from {image or named}")

    # the mock Jev in a pod of its own, which the server is then told to use, and from which the server is asked
    kubectl("run", "jev", f"--image={named}", "--port=8000", "--expose", "--command", "--",
            "python", "-c", Path(smoke_test.__file__).read_text(), "--mock-jev", "8000")
    kubectl("wait", "--for=condition=Ready", "pod/jev", "--timeout=60s")
    kubectl("set", "env", "deployment/jevstiller", "JEVSTILLER_UPSTREAM=http://jev:8000", "JEVSTILLER_ADMIT_AFTER=1")
    pod = ready_pod(after=pod)
    answer = kubectl("exec", "jev", "--", "python", "-c", ASK)
    check(answer == "upstream billing", f"a request to the Service gets Jev's answer: {answer}")

    kubectl("delete", "pod", pod)
    pod = ready_pod(after=pod)
    tasks = json.loads(kubectl("exec", pod, "--", "jevstiller", "admin", "tasks"))
    check(len(tasks) == 1, f"the pod that replaces a deleted one has the question of before: {len(tasks)} of 1")
    answer = kubectl("exec", "jev", "--", "python", "-c", ASK)
    check(answer == "upstream billing", f"and answers through the Service: {answer}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
