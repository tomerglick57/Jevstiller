"""How far is TypeSafe from other places? Times a request that runs no model, from data centres in several regions.

    python3 experiments/region_latency.py                 # no API key, no cost: 180 probes, under a minute
    python3 experiments/region_latency.py --add KR        # another country

jev_profile.py measures Jev from one machine, and most of that latency can be the network (its `no_model`), so it says
little about callers elsewhere. Here each probe of Globalping (globalping.io, a free public service, at most 250 probes
an hour) fetches TypeSafe's robots.txt once. TypeSafe's own servers answer that, not the Cloudflare cache in front of
them (only answers marked `cf-cache-status: DYNAMIC` count), and from the same probes it takes as long as a path of the
API. Setting up the connection is not included. For an estimate of a Jev answer from a region, add what Jev itself
takes: jev_profile.py's median minus its `no_model`. That assumes the question is answered where robots.txt is;
TypeSafe picks a processing region from the caller's location and its load.
Writes experiments/results/region-latency.json, or --out.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

API = "https://api.globalping.io/v1/measurements"
TARGET, PATH = "api.typesafe.ai", "/robots.txt"          # without an account Globalping only allows a few paths
PROBES = 18                                              # per region
US = {"US east": ("VA", "NY", "NJ"), "US central": ("TX", "IL", "MO"), "US west": ("CA", "OR", "WA")}
COUNTRIES = {"DE": "Germany", "GB": "United Kingdom", "IN": "India", "SG": "Singapore", "JP": "Japan", "AU": "Australia",
             "BR": "Brazil"}


def measure(region: str, places: list[dict]) -> dict:
    """One Globalping measurement: a request from each of `PROBES` data-centre probes in `places`."""
    body = {"type": "http", "target": TARGET,
            "locations": [{**p, "tags": ["datacenter-network"], "limit": PROBES // len(places)} for p in places],
            "measurementOptions": {"protocol": "HTTPS", "request": {"method": "GET", "path": PATH}}}
    with httpx.Client(timeout=30, headers={"User-Agent": "region-latency-check/1.0"}) as c:
        r = c.post(API, json=body)
        if r.status_code != 202:
            raise SystemExit(f"{region}: Globalping answered {r.status_code}: {r.text[:300]}")
        mid = r.json()["id"]
        for _ in range(60):
            time.sleep(1)
            m = c.get(f"{API}/{mid}").raise_for_status().json()
            if m["status"] != "in-progress":
                break
    return summary(region, m)


def summary(region: str, m: dict) -> dict:
    ms, setup = [], []
    for x in m["results"]:
        res = x["result"]
        headers = {k.lower(): v for k, v in (res.get("headers") or {}).items()}
        if res["status"] == "finished" and res["statusCode"] == 200 and headers.get("cf-cache-status") == "DYNAMIC":
            ms.append(res["timings"]["firstByte"])
            setup.append(res["timings"]["tcp"] + (res["timings"]["tls"] or 0))
    s = sorted(ms)
    return {"region": region, "probes": len(s), "skipped": len(m["results"]) - len(s),
            "median_ms": statistics.median(s) if s else None,
            "p10_ms": s[len(s) // 10] if s else None, "p90_ms": s[min(len(s) - 1, len(s) * 9 // 10)] if s else None,
            "setup_median_ms": statistics.median(setup) if s else None, "all_ms": s,
            "measurement": f"https://globalping.io?measurement={m['id']}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs="*", default=[], metavar="CC", help="more countries, by their two-letter codes")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "experiments" / "results" / "region-latency.json")
    a = ap.parse_args()
    regions = {name: [{"country": "US", "state": s} for s in states] for name, states in US.items()}
    regions |= {COUNTRIES.get(cc, cc): [{"country": cc}] for cc in [*COUNTRIES, *a.add]}
    started = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(measure, regions, regions.values()))
    print(f"{TARGET}{PATH}, {started}: ms from sending the request to the first byte of the answer")
    for r in rows:
        ms = "no answers" if r["median_ms"] is None else (f"median {r['median_ms']:>4.0f}  (p10 {r['p10_ms']}, p90 {r['p90_ms']}; "
                                                          f"connection setup {r['setup_median_ms']:.0f} more)")
        print(f"  {r['region']:<15} {r['probes']:>3} probes  {ms}" + (f"  {r['skipped']} skipped" if r["skipped"] else ""))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"started": started, "target": TARGET + PATH, "regions": rows}, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
