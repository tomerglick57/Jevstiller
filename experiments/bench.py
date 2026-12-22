"""Build the benchmark tables from the result files.

    python3 experiments/bench.py [--tag bench] [--write]

Reads experiments/results/<dataset>-cached-<encoder>-probs-t98-<tag>-s<seed>/{results,target-curve}.json (one replay
per dataset and seed, see bench.sh) and experiments/results/baselines-<dataset>.json (baselines.py), prints the
Markdown tables, and with `--write` replaces the block between `<!-- bench:start -->` and `<!-- bench:end -->` in
docs/benchmarks.md, and the short version of it (one table, one sentence) between the same markers in README.md.
Everything about a replay is averaged over the seeds. `--write` also writes website/src/data/banking77.json, the data
of the README's and the website's results chart (`npm run media` in website/ draws the README's).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import LOADERS  # noqa: E402
from run import PRODUCT, THRESHOLDS  # noqa: E402

DATASETS = [d for d in LOADERS if d != "synthetic"]
TARGET = 0.98                      # the replays' target agreement (run.py's default)
NAMES = {"banking77": "Banking77 (77 intents)", "clinc150": "CLINC150 (150 intents + other, 12k sample)",
         "ag_news": "AG News (4 sections, 20k sample)", "tweet_sentiment": "TweetEval sentiment (3)",
         "tweet_offensive": "TweetEval offensive (2)"}


def replays(d: str, tag: str, encoder: str) -> list[dict]:
    """The end of each replay of a dataset, one per seed."""
    out = []
    for p in sorted((ROOT / "experiments" / "results").glob(f"{d}-cached-{encoder}-probs-t98-{tag}-s*/results.json")):
        r = json.loads(p.read_text())
        a, fs, prof, e = r["args"], r["final_status"], r["teacher_profile"], r["checkpoints"][-1].get("eval")
        changed = [flag for flag, name, _ in THRESHOLDS if a[flag[2:].replace("-", "_")] != getattr(PRODUCT, name)]
        if changed or a["rare_classes"] or a["audit_calib_fraction"] is not None or a["audit"] != PRODUCT.audit_rate:
            raise SystemExit(f"{p} didn't run at the product's defaults ({', '.join(changed) or 'audit or rare classes'})")
        jev = prof["teacher_accuracy_vs_truth"]
        out.append({"seed": a["seed"], "stream": r["n_stream"], "jev": jev, "share": fs["student_share"],
                    "coverage": e["coverage"] if e else 0.0, "agreement": e["system_agreement"] if e else 1.0,
                    "differ": 1 - e["system_agreement"] if e else 0.0,
                    "system": e["system_accuracy_vs_truth"] if e else jev,
                    "first": r["first_local_at"] or r["n_stream"], "cost": fs["teacher_cost_usd"] + prof["cost_usd"],
                    "path": [(c["examples"], c.get("eval")) for c in r["checkpoints"]],
                    "curve": json.loads(c.read_text()) if (c := p.with_name("target-curve.json")).exists() else None})
    return out


def mean(runs: list[dict], key: str) -> float:
    return sum(r[key] for r in runs) / len(runs)


def replay_row(d: str, runs: list[dict]) -> str:
    cov, agr = [r["coverage"] for r in runs], [r["agreement"] for r in runs]
    return (f"| {NAMES.get(d, d)} | {runs[0]['stream']:,} | **{mean(runs, 'coverage'):.1%}** ({min(cov):.0%}–{max(cov):.0%}) "
            f"| **{mean(runs, 'agreement'):.2%}** ({min(agr):.2%}) | {mean(runs, 'differ') / max(mean(runs, 'coverage'), 1e-9):.1%} "
            f"| {mean(runs, 'jev'):.1%} / {mean(runs, 'system'):.1%} "
            f"| {round(mean(runs, 'first'), -2):,.0f} | {mean(runs, 'share'):.0%} | ${mean(runs, 'cost'):.2f} |")


def baseline_rows(d: str) -> list[str]:
    p = ROOT / "experiments" / "results" / f"baselines-{d}.json"
    if not p.exists():
        return []
    r = json.loads(p.read_text())
    rows = []
    for rule in ("soft+bound", "hard+bound", "soft+point", "hard+point"):
        runs = r["runs"][rule]
        cov = sum(x["coverage"] for x in runs) / len(runs)
        dis = sum(x["disagreement"] for x in runs) / len(runs)
        worst = max(x["disagreement"] for x in runs)
        viol = sum(x["violated"] for x in runs)
        acc = sum(x["system_accuracy"] for x in runs) / len(runs)
        label = {"soft+bound": "**Jevstiller** (soft labels, bound, OOD gate)", "hard+bound": "hard labels, bound, OOD gate",
                 "soft+point": "soft labels, point estimate", "hard+point": "hard labels, point estimate (stuntd's recipe)"}[rule]
        rows.append(f"| {NAMES.get(d, d)} | {label} | {cov:.1%} | {dis:.2%} | {worst:.2%} | {viol}/{len(runs)} | {acc:.1%} |")
    return rows


def build(tag: str, encoder: str) -> str:
    got = {d: runs for d in DATASETS if (runs := replays(d, tag, encoder))}
    n = "/".join(sorted({str(len(runs)) for runs in got.values()})) or "no"
    L = ["### Quality: the loop against live Jev's answers", "",
         f"`experiments/bench.sh`: the dataset's labels are hidden, 2,000 rows are held out, and the rest stream through "
         f"the loop with Jev's recorded answers as the teacher. Every setting is at its default (target agreement 98%, "
         f"audit rate 2%, bge-small on CPU). Each number is the mean of {n} replays per task, which differ in the random "
         "split, the order of the stream and the audit draw. Coverage and agreement are measured at the end of the "
         "stream on the held-out rows, against Jev, with the range (lowest and highest replay) or the lowest replay in "
         "brackets. Agreement counts every request; \"local answers that differ\" is the same disagreement as a share of "
         "the local answers alone. Accuracy is against the dataset's own labels, for Jev alone and for the system "
         "(student where it answers, Jev elsewhere). \"First local answer\" is the request the student first answered, "
         "and \"local share\" is over the whole stream, that cold start included.", "",
         "| Task | Stream | Held-out coverage | Agreement with Jev | Local answers that differ | Accuracy: Jev / system "
         "| First local answer | Local share | Jev cost |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [replay_row(d, runs) for d, runs in got.items()] or ["| (no replays yet) | | | | | | | | |"]
    L += ["", "### Threshold rules on the same data", "",
          "`experiments/baselines.py`: 20 random train / calibration / test splits per task, one head per split, "
          "then the confidence threshold is picked on the calibration split by each rule and judged on the test "
          "split. Disagreement is the share of *all* test requests the student answered differently from Jev, "
          "which is what the 2% budget limits; a violation is a split where it exceeded the budget.", "",
          "| Task | Rule | Coverage | Disagreement (mean) | Disagreement (worst) | Violations | System accuracy |",
          "|---|---|---:|---:|---:|---:|---:|"]
    rows = [r for d in DATASETS for r in baseline_rows(d)]
    L += rows or ["| (not run yet) | | | | | | |"]
    L += curve_table(got)
    return "\n".join(L) + "\n"


SHORT_NAMES = {"banking77": "Banking77, 77 intents", "clinc150": "CLINC150, 150 intents", "ag_news": "AG News, 4 sections",
               "tweet_sentiment": "TweetEval sentiment, 3 classes", "tweet_offensive": "TweetEval offensive, 2 classes"}


def build_readme(tag: str, encoder: str) -> str:
    """The README's version: held-out coverage, agreement and accuracy per task, and how often each threshold rule
    broke the budget, so the README can't drift from docs/benchmarks.md."""
    got = {d: runs for d in DATASETS if (runs := replays(d, tag, encoder))}
    n = "/".join(sorted({str(len(runs)) for runs in got.values()}))
    L = ["Five public tasks, replayed through the loop with Jev's recorded answers as the teacher and every setting at "
         "its default (bge-small on CPU, target agreement 98%). Answered locally and agreement are measured at the end "
         "of each replay, on 2,000 held-out rows against Jev; accuracy is against the dataset's own labels, for Jev "
         f"alone and for the system (student where it answers, Jev elsewhere). Means of {n} replays per task, each with "
         "its own random split.", "",
         "| Task | Answered locally | Agreement with Jev | Accuracy, Jev / system |", "|---|---:|---:|---:|"]
    for d, runs in got.items():
        L.append(f"| {SHORT_NAMES.get(d, d)} | **{mean(runs, 'coverage'):.1%}** | **{mean(runs, 'agreement'):.2%}** "
                 f"| {mean(runs, 'jev'):.1%} / {mean(runs, 'system'):.1%} |")
    ends = [(r["agreement"], d) for d, runs in got.items() for r in runs]
    if ends:
        low, d = min(ends)
        L += ["", f"{sum(a >= TARGET for a, _ in ends)} of the {len(ends)} replays ended at {TARGET:.0%} "
              f"agreement or more on their held-out rows; the lowest was {low:.2%} ({SHORT_NAMES.get(d, d).split(',')[0]})."]
    bound_viol = bound_n = 0
    point_viol: list[int] = []
    for d in DATASETS:
        p = ROOT / "experiments" / "results" / f"baselines-{d}.json"
        if not p.exists():
            continue
        runs = json.loads(p.read_text())["runs"]
        bound_viol += sum(x["violated"] for x in runs["soft+bound"])
        bound_n += len(runs["soft+bound"])
        point_viol += [sum(x["violated"] for x in runs[rule]) for rule in ("soft+point", "hard+point")]
    if bound_n:
        per = bound_n // max(1, len(point_viol) // 2)
        L += ["", f"Outside the loop, over {bound_n} random splits of the {len(point_viol) // 2} tasks, the calibrated threshold exceeded the 2% "
              f"budget {'once' if bound_viol == 1 else f'{bound_viol} times'}; the usual point-estimate rule exceeded it on "
              f"{min(point_viol)}–{max(point_viol)} of {per} splits per task."]
    return "\n".join(L) + "\n"


def curve_table(got: dict[str, list[dict]]) -> list[str]:
    curves = {d: [r["curve"] for r in runs if r["curve"]] for d, runs in got.items()}
    curves = {d: c for d, c in curves.items() if c}
    if not curves:
        return []
    targets = [pt["target"] for pt in next(iter(curves.values()))[0]["points"]]
    L = ["", "### What the agreement target buys", "",
         "`experiments/target_curve.py`: at the end of each replay above, the threshold of its production student is "
         "picked again at other targets, on the replay's calibration rows, and measured on the 2,000 held-out rows. That "
         "is what `jevstiller admin target <task> 0.95` does to a running task. Each cell is held-out coverage at the "
         "agreement with Jev actually reached, averaged over the replays; one where no threshold meets the target "
         "counts as 0% (–: none does in any replay). The last column is the system's accuracy against the "
         "dataset's labels across all targets, next to Jev's.", "",
         "| Task | " + " | ".join(f"target {t:.0%}" for t in targets) + " | Accuracy (Jev / system) |",
         "|---|" + "---:|" * len(targets) + "---|"]
    for d, cs in curves.items():
        cells, accs = [], []
        for i in range(len(targets)):
            pts = [c["points"][i] for c in cs]
            if all(pt["threshold"] is None for pt in pts):
                cells.append("–")
                continue
            cells.append(f"{mean(pts, 'coverage'):.0%} @ {mean(pts, 'agreement'):.1%}")
            accs.append(mean(pts, "accuracy"))
        jev = sum(c["jev_accuracy"] for c in cs) / len(cs)
        L.append(f"| {NAMES.get(d, d)} | " + " | ".join(cells) + f" | {jev:.1%} / {min(accs):.1%}–{max(accs):.1%} |")
    return L


def chart_data(runs: list[dict]) -> dict:
    """The results chart: Banking77 as it learns. Before a replay's first student it answers nothing locally."""
    points = []
    for i, (messages, _) in enumerate(runs[0]["path"]):
        at = [r["path"][i][1] or {"coverage": 0.0, "system_agreement": 1.0} for r in runs]
        learned = any(r["path"][i][1] for r in runs)
        points.append({"messages": messages, "answered_locally": round(mean(at, "coverage"), 4),
                       "agreement": round(mean(at, "system_agreement"), 4) if learned else None})
    return {"source": "experiments/bench.py --write: the mean of the Banking77 replays in docs/benchmarks.md, 'Quality' "
                      "(Jev's recorded answers, default settings), on 2,000 held-out messages per replay",
            "target": 0.98, "classes": 77, "messages": runs[0]["stream"], "held_out": 2000, "replays": len(runs),
            "jev_accuracy": round(mean(runs, "jev"), 4), "system_accuracy": round(mean(runs, "system"), 4), "points": points}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="bench")
    ap.add_argument("--encoder", default="small")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    table = build(a.tag, a.encoder)
    print(table)
    if a.write:
        start, end = "<!-- bench:start -->", "<!-- bench:end -->"
        for p, block in ((ROOT / "docs" / "benchmarks.md", table), (ROOT / "README.md", build_readme(a.tag, a.encoder))):
            s = p.read_text()
            i, j = s.index(start) + len(start), s.index(end)
            p.write_text(s[:i] + "\n" + block + s[j:])
            print(f"updated {p}")
        if runs := replays("banking77", a.tag, a.encoder):
            p = ROOT / "website" / "src" / "data" / "banking77.json"
            p.write_text(json.dumps(chart_data(runs), indent=1) + "\n")
            print(f"updated {p}: run `npm run media` in website/ to redraw the README's chart from it")


if __name__ == "__main__":
    main()
