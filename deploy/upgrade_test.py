"""Check that a Jevstiller image carries on where the one before it stopped, and connects to nothing but Jev:
python deploy/upgrade_test.py OLD NEW

Runs OLD on an empty data volume, next to a mock Jev (this script, run in the same image), until it answers most texts
itself, for a `choice` and a yes/no question. Then runs NEW on the same volume, and checks that it
- answers the same texts itself from the start, with the same models and the same numbers;
- still has the questions, their models and their history, and doesn't think that Jev's version has changed;
- trains them again, and learns a question it hasn't seen;
- stops cleanly, with no error in its log;
- connects to nothing but Jev: every packet is recorded, from before the server starts.

What OLD connects to is printed, for comparison. Would the recording show a connection, if there were one? To know
that, NEW also runs with ONNX Runtime's usage reports allowed (docs/security.md): its recording has to show them, and
within the time that every server gets. That run can't look up any address, so it reports to nobody. But an OLD up to
0.9.2 does report to Microsoft, from the machine this runs on.

Standard library only; needs the docker CLI, and a daemon that sees this machine's temporary folder. The images can be
any with `jevstiller` as the entrypoint, so .github/workflows/release-check.yml checks an upgrade with pip this way too.
"""
from __future__ import annotations

import ipaddress
import json
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAME = f"jevstiller-upgrade-{os.getpid()}"                  # of the network and the volume, and the containers' label
KEY, ADMIN = "upgrade-test-key", "upgrade-test-admin-token-0123456789"
WATCH = 30              # seconds that each server runs at least: ONNX Runtime reports about 10 s after a start
TOPICS = ["sports", "cooking", "finance"]
CHOICE = {"type": "choice", "instructions": "Which section?", "criteria": {t: "" for t in TOPICS}}
YES_NO = {"type": "noul", "instructions": "Is this about sports?"}
UNSEEN = {"type": "choice", "instructions": "Which section of the newspaper?", "criteria": {t: "" for t in TOPICS}}
CONFIG = f"""
[server]
data_dir = "/data"
admin_token = "{ADMIN}"
[proxy]
upstream = "http://127.0.0.1:8000"
max_encoder_wait_ms = 5000                  # the callers here keep the encoder busy, and can wait for it
[manager]
admit_after = 1
[engine]                                    # learn from fewer answers than usual
min_train_samples = 300
min_calib_samples = 200
calib_fraction = 0.4
shadow_min_samples = 100
min_new_samples = 1000000                   # one model per question: none takes over while answers are compared
"""
failed: list[str] = []


def text(r: random.Random) -> str:
    n, m = r.randint(1, 4000), r.randint(1, 90)
    teams, foods = ["Lions", "Bears", "Hawks", "Tigers", "Wolves"], ["bread", "salmon", "lasagne", "chicken", "pie"]
    return r.choice([f"{r.choice(teams)} beat {r.choice(teams)} {n} to {m} in the cup final",
                     f"Bake the {r.choice(foods)} for {m} minutes at {n} degrees",
                     f"{r.choice(['Acme', 'Globex', 'Initech', 'Hooli'])} shares fell {m} percent in {n} minutes"])


def topic(s: str) -> str:
    return "sports" if "cup final" in s else "cooking" if s.startswith("Bake") else "finance"


# ---- in a container of its own, whose network the server shares ----------------------------------------------------
class MockJev(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        time.sleep(0.04)
        t, answers = topic(body["state"]), {}
        for name, q in body["questions"].items():
            if q["type"] == "noul":
                answers[name] = {"type": "noul", "noul": 0.97 if t == "sports" else 0.02}
            else:
                answers[name] = {"type": "choice", "choice": t, "confidence": 0.97,
                                 "probabilities": {c: 0.97 if c == t else 0.015 for c in TOPICS}}
        raw = json.dumps({"model": "jev-1.16.0", "answers": answers,
                          "usage": {"input_tokens": 50, "output_tokens": 1}}).encode()
        self.send_response(200)
        for header, value in {"content-type": "application/json", "x-typesafe-request-id": "req_upgrade",
                              "content-length": str(len(raw))}.items():
            self.send_header(header, value)
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def beside() -> None:
    """The mock Jev, and a record of every packet on this network, until stopped. Then prints as JSON with whom the
    server exchanged packets, other than itself (so this mock too) and the callers of its port: for each, the second of
    the first packet, and how many there were."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    ThreadingHTTPServer.request_queue_size = 128
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", 8000), MockJev).serve_forever, daemon=True).start()
    packets, others, start = 0, {}, time.time()
    sock = socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM, socket.htons(3))      # 3: every protocol (ETH_P_ALL)
    sock.setsockopt(socket.SOL_SOCKET, 33, 2**26)       # SO_RCVBUFFORCE: nothing is lost while the machine is busy
    print("recording", flush=True)
    try:
        while True:
            raw, (_, kind, direction, *_) = sock.recvfrom(400)
            if kind == 0x0800:                                                      # IPv4
                source, target, protocol, rest = raw[12:16], raw[16:20], raw[9], raw[(raw[0] & 15) * 4:]
            elif kind == 0x86DD:                                                    # IPv6
                source, target, protocol, rest = raw[8:24], raw[24:40], raw[6], raw[40:]
            else:                                                                   # ARP: stays on this network
                continue
            packets += 1
            sent = direction == 4                                                   # PACKET_OUTGOING; 0: PACKET_HOST
            peer = ipaddress.ip_address(target if sent else source)
            ports = struct.unpack("!HH", rest[:4]) if protocol in (6, 17) else (0, 0)       # TCP, UDP
            own, theirs = ports if sent else ports[::-1]
            if (direction not in (0, 4) or str(peer) in ("127.0.0.1", "::1") or own == 8080
                    or peer.version == 6 and peer.is_multicast):                    # the kernel greeting its neighbours
                continue
            if protocol == 17 and (theirs == 53 or str(peer) == "127.0.0.11"):      # Docker's own DNS server
                labels, at = [], 8 + 12                                             # after the UDP and DNS headers
                while at < len(rest) and rest[at]:
                    labels.append(rest[at + 1:at + 1 + rest[at]].decode("ascii", "replace"))
                    at += rest[at] + 1
                who = f"the address of {'.'.join(labels)}"
            else:
                who = f"{peer} port {theirs}" if theirs else f"{peer} protocol {protocol}"
            others.setdefault(who, [int(time.time() - start), 0])[1] += 1
    finally:
        lost = struct.unpack("II", sock.getsockopt(263, 6, 8))[1]                   # SOL_PACKET, PACKET_STATISTICS
        print(json.dumps({"packets": packets, "lost": lost, "others": others}), flush=True)


# ---- on this machine -----------------------------------------------------------------------------------------------
def docker(*args: str) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"docker {' '.join(args)[:300]} failed:\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def logs(container: str) -> str:
    return subprocess.run(["docker", "logs", container], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True).stdout


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        failed.append(what)


class Server:
    """`image` as a server, with a container of its own beside it that is its Jev and records its packets. That one is
    kept until the end, so that no later server gets its address, and with it the last packets of old connections."""

    def __init__(self, what: str, image: str, config: str, *options: str, dns: tuple[str, ...] = ()):
        self.what = what
        with open(__file__) as f:                           # as source: the daemon may not see this file's directory
            self.beside = docker("run", "-d", "--label", NAME, "--network", NAME, *dns, "-p", "127.0.0.1::8080",
                                 "-u", "0", "--cap-add", "NET_ADMIN", "--entrypoint", "python", image, "-c", f.read(),
                                 "--beside")
        while docker("logs", self.beside) != "recording":
            if docker("inspect", "-f", "{{.State.Running}}", self.beside) != "true":
                raise SystemExit(f"the mock Jev for {image} stopped:\n{logs(self.beside)}")
            time.sleep(0.2)
        self.url = "http://" + docker("port", self.beside, "8080/tcp").splitlines()[0]
        self.container = docker("run", "-d", "--label", NAME, "--network", f"container:{self.beside}", *options, "-v",
                                f"{config}:/etc/upgrade-test.toml:ro", image, "serve", "--config",
                                "/etc/upgrade-test.toml")
        self.started = time.time()
        while True:
            try:
                self.http("GET", "/readyz")
                break
            except OSError:
                pass
            if (time.time() > self.started + 90
                    or docker("inspect", "-f", "{{.State.Running}}", self.container) != "true"):
                raise SystemExit(f"{image} did not get ready:\n{logs(self.container)[-3000:]}")
            time.sleep(0.2)
        # without importing onnxruntime: in an OLD up to 0.9.2, that would report as well
        code = ("from importlib.metadata import version as v\n"
                "print(v('jevstiller'), 'with ONNX Runtime', v('onnxruntime'))")
        version = docker("exec", self.container, "python", "-c", code)
        print(f"{what}: Jevstiller {version} ({image}), ready after {time.time() - self.started:.1f} s", flush=True)

    def http(self, method: str, path: str, body: dict | None = None, token: str = KEY):
        request = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(),
                                         {"authorization": f"Bearer {token}", "content-type": "application/json"},
                                         method=method)
        with urllib.request.urlopen(request, timeout=60) as r:
            return json.load(r), r.headers

    def ask(self, question: dict, s: str) -> tuple[dict, str | None]:
        """The answer, and which local model gave it (None: Jev did)."""
        answer, headers = self.http("POST", "/v1/systemone", {"state": s, "model": "jev-1.16.0",
                                                              "questions": {"q": question}})
        return answer["answers"]["q"], (headers["x-jevstiller-detail"] if headers["x-jevstiller-source"] == "local"
                                        else None)

    def admin(self, path: str, method: str = "GET"):
        return self.http(method, "/jevstiller/v1" + path, token=ADMIN)[0]

    def questions(self) -> dict[str, dict]:
        """What the server knows about each question, by its key."""
        return {t["key"]: self.admin(f"/tasks/{t['key']}")["status"] for t in self.admin("/tasks")}

    def learn(self, *questions: dict) -> None:
        """Ask new texts, until the server answers more than 8 of 10 itself, for each question."""
        r, local = random.Random(len(questions)), [[] for _ in questions]
        start, wrong = time.time(), 0
        with ThreadPoolExecutor(12) as pool:
            while time.time() < start + 150 and (todo := [i for i, x in enumerate(local) if sum(x[-100:]) <= 80]):
                texts = [(i, text(r)) for _ in range(30) for i in todo]
                answers = pool.map(lambda x: self.ask(questions[x[0]], x[1]), texts)
                for (i, s), (answer, model) in zip(texts, answers, strict=True):
                    local[i].append(model is not None)
                    wrong += (answer["choice"] != topic(s) if "choice" in answer else
                              (answer["noul"] >= 0.5) != (topic(s) == "sports"))
        n, shares = sum(map(len, local)), [sum(x[-100:]) for x in local]
        check(min(shares) > 80 and wrong <= 0.02 * n, f"{self.what} learns {len(questions)} question(s) in "
              f"{time.time() - start:.0f} s and {n} requests: {shares} of the last 100 answered itself, {wrong} wrong")

    def stop(self) -> dict:
        """Stops it, checks how that went, and returns its recording."""
        time.sleep(max(0, self.started + WATCH - time.time()))
        docker("stop", "-t", "30", self.container)
        code = docker("inspect", "-f", "{{.State.ExitCode}}", self.container)
        errors = [x for x in logs(self.container).splitlines()
                  if "Traceback" in x or " ERROR " in x or " CRITICAL " in x]
        check(code == "0" and not errors, f"{self.what} stops cleanly: exit code {code}, errors in its log: "
              f"{errors[:5] or 'none'}")
        docker("stop", self.beside)
        recording = json.loads(docker("logs", self.beside).splitlines()[-1])
        check(recording["packets"] > 0 and not recording["lost"],
              f"{self.what}: {recording['packets']} packets recorded, {recording['lost']} lost")
        return recording["others"]


def names(others: dict) -> str:
    return ", ".join(f"{who} ({n} packets, from second {t} on)" for who, (t, n) in others.items()) or "nobody else"


def compare(before: list, after: list, what: str) -> None:
    """Both answered the same texts. Whatever both answered themselves has to be the same, and from the same model."""
    def numbers(answer: dict) -> list[float]:
        return list(answer["probabilities"].values()) if "probabilities" in answer else [answer["noul"]]

    both = [(a, b) for a, b in zip(before, after, strict=True) if a[1] and b[1]]
    gap = max((abs(x - y) for a, b in both for x, y in zip(numbers(a[0]), numbers(b[0]), strict=True)), default=1)
    check(len(both) > 100 and gap < 1e-4 and all(a[1] == b[1] for a, b in both),
          f"{what}: of {len(before)} texts, OLD answered {sum(a[1] is not None for a in before)} itself, and NEW "
          f"{sum(b[1] is not None for b in after)}. In the {len(both)} that both did, the numbers differ by at most "
          f"{gap:.0e}, from {sorted({x[1] for pair in both for x in pair})}")


def main(old_image: str, new_image: str) -> None:
    r = random.Random(7)
    texts = [text(r) for _ in range(150)]
    docker("network", "create", NAME)
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".toml") as config:
            config.write(CONFIG)
            config.flush()
            os.chmod(config.name, 0o644)                                # the image's user reads it
            run_checks(old_image, new_image, config.name, texts)
    finally:
        for c in docker("ps", "-aq", "--filter", f"label={NAME}").split():
            docker("rm", "-f", "-v", c)
        docker("network", "rm", NAME)
        docker("volume", "rm", "-f", NAME)
    if failed:
        raise SystemExit("upgrade test failed:\n" + "\n".join(failed))
    print("upgrade test passed")


def run_checks(old_image: str, new_image: str, config: str, texts: list[str]) -> None:
    talkative = Server("NEW, reports allowed", new_image, config, "-e", "ORT_DISABLE_TELEMETRY=0",
                       dns=("--dns", "192.0.2.1"))                      # nobody has this address (RFC 5737)
    old = Server("OLD", old_image, config, "-v", f"{NAME}:/data")
    old.learn(CHOICE, YES_NO)
    before = [[old.ask(q, s) for s in texts] for q in (CHOICE, YES_NO)]
    had = old.questions()
    old_others = old.stop()

    new = Server("NEW", new_image, config, "-v", f"{NAME}:/data")
    new.ask(CHOICE, "hello")                                            # all go to Jev until it has accepted the key
    after = [[new.ask(q, s) for s in texts] for q in (CHOICE, YES_NO)]
    compare(before[0], after[0], "choice")
    compare(before[1], after[1], "yes/no")
    has = new.questions()
    check(has.keys() == had.keys() and all(
        has[k][x] == had[k][x] for k in had for x in ("production", "mode", "teacher_model")) and all(
        has[k]["requests"] > had[k]["requests"] for k in had), "NEW has the same questions: " + "; ".join(
        f"{x['kind']}, {x['production']}, {x['teacher_model']}, {x['requests']} requests" for x in has.values()))
    events = sorted({e["kind"] for x in has.values() for e in x["events"]})
    check(not [e for e in events if "changed" in e or "fallback" in e], f"and nothing has changed for them: {events}")
    reports = [new.admin(f"/tasks/{key}/train", "POST") for key in had]
    check(all(x["accepted"] for x in reports), "NEW trains them again: "
          + ", ".join(f"{x['version']} ({x['reason']})" for x in reports))
    new.learn(UNSEEN)
    new_others, talkative_others = new.stop(), talkative.stop()

    print(f"      for comparison, besides Jev and its callers, OLD talks to {names(old_others)}")
    check(not new_others, f"besides Jev and its callers, NEW talks to {names(new_others)}")
    check(any(t < WATCH for t, _ in talkative_others.values()), "and the recording would show it: with ONNX Runtime's "
          f"reports allowed, NEW talks to {names(talkative_others)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--beside"]:
        beside()
    else:
        main(*sys.argv[1:])
