"""Offline validation of the checker and calibration of tau (paper, Section 3.2, Table 2).

Runs on a CPU, before any agent run:

1. Complete reference fixes: the checker should stay silent. These set tau:
   the lowest threshold at which at most ``--target-fa`` of them fire.
2. Multi-site reference fixes with one site removed (one case per site): the
   checker should fire, with a removed site in its top three.
3. Optionally, agent patches labelled complete or incomplete by coverage.

Example with the testbed of "Small Coding Agents Fail at the Edit, Not the Search":

    python -m completeness_gate validate \\
        --tasks sound-swe-tasks-small-agents/tasks.jsonl \\
        --snapshots sound-swe-tasks-snapshots \\
        --graphs sound-swe-tasks-small-agents/graphs \\
        --out validation
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .checker import SIGNALS, Candidate, CheckerConfig, check_patch, fuse, select_top
from .diffs import PatchError, count_blocks, parse_unified_diff
from .graph import load_external_edges
from .repo import extract_snapshot, load_python_files
from .sites import coverage, drop_site, sites_touched


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_split(path: Optional[str]) -> Optional[set]:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip() and not line.startswith("#")}


def load_agent_patches(path: Optional[str]) -> Dict[str, str]:
    """{instance_id: diff} from a JSONL file (instance_id + patch/model_patch) or a directory."""
    if not path:
        return {}
    p = Path(path)
    out: Dict[str, str] = {}
    if p.is_file():
        for row in read_jsonl(str(p)):
            diff = row.get("patch") or row.get("model_patch") or ""
            if row.get("instance_id"):
                out[row["instance_id"]] = diff
        return out
    for f in p.rglob("*"):
        if not f.is_file() or f.suffix not in (".diff", ".patch", ".txt", ""):
            continue
        stem = f.stem if f.suffix else f.name
        key = stem if stem not in ("patch", "model_patch", "diff") else f.parent.name
        out[key] = f.read_text(encoding="utf-8", errors="replace")
    return out


def repo_files(instance_id: str, args, cache: Dict[str, Dict[str, str]]) -> Optional[Dict[str, str]]:
    if instance_id in cache:
        return cache[instance_id]
    root = None
    if args.repos:
        candidate = Path(args.repos) / instance_id
        root = str(candidate) if candidate.is_dir() else None
    elif args.snapshots:
        for suffix in (".tgz", ".tar.gz", ".tar"):
            archive = Path(args.snapshots) / f"{instance_id}{suffix}"
            if archive.exists():
                root = extract_snapshot(str(archive), args.cache)
                break
    if root is None:
        return None
    cache.clear()  # keep one repository in memory at a time
    cache[instance_id] = load_python_files(root)
    return cache[instance_id]


def best_rank(candidates: List[Candidate], targets: Iterable[str]) -> Optional[int]:
    wanted = set(targets)
    for i, c in enumerate(candidates, start=1):
        if c.site in wanted:
            return i
    return None


def top3_with(candidates: List[Candidate], cfg: CheckerConfig, signals: Tuple[str, ...]) -> List[str]:
    """Top three sites when fusion uses only ``signals`` (for the signal ablation)."""
    raw = {c.site: c.values for c in candidates}
    fused = fuse(raw, signals, cfg.k, cfg.fusion)
    by_site = {c.site: c for c in candidates}
    ordered = [Candidate(s, score, by_site[s].values, ranks, by_site[s].coupled_names,
                         by_site[s].hops, by_site[s].other_file) for s, (score, ranks) in fused.items()]
    ordered.sort(key=lambda c: (-c.score, -c.values.get("text", 0.0), c.site))
    return [c.site for c in select_top(ordered, cfg.top_n, cfg.reserved_other_file)[:3]]


def calibrate(complete: List[Tuple[float, bool]], target: float) -> Tuple[float, str]:
    """Lowest tau with at most ``target`` of complete fixes firing (hard rules count too)."""
    n = len(complete)
    if n == 0:
        return math.inf, "no complete fixes"
    allowed = math.floor(target * n)
    hard = sum(1 for _, h in complete if h)
    if hard > allowed:
        return math.inf, f"hard rules alone fire on {hard}/{n} complete fixes; the score rule is off"
    scores = sorted((s for s, h in complete if not h), reverse=True)
    remaining = allowed - hard
    if remaining >= len(scores):
        return (min(scores) if scores else 0.0), "every score may fire within the target"
    return scores[remaining] + 1e-12, "ok"


def rate(flags: List[bool]) -> Optional[float]:
    return None if not flags else sum(flags) / len(flags)


def fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline validation of the completeness checker.")
    ap.add_argument("--tasks", required=True, help="tasks.jsonl with instance_id and patch")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--snapshots", help="directory of <instance_id>.tgz snapshots")
    src.add_argument("--repos", help="directory of <instance_id>/ repository checkouts")
    ap.add_argument("--cache", default=".snapshot_cache", help="where snapshots are extracted")
    ap.add_argument("--graphs", help="directory of <instance_id>.json released call graphs")
    ap.add_argument("--split", help="file listing the instance ids to use")
    ap.add_argument("--agent-patches", help="directory or JSONL of agent patches")
    ap.add_argument("--target-fa", type=float, default=0.10, help="false-alarm target on complete fixes")
    ap.add_argument("--fusion", choices=("weighted", "rrf"), default="weighted")
    ap.add_argument("--tau", type=float, help="use this tau instead of calibrating")
    ap.add_argument("--limit", type=int, help="only the first N tasks (smoke test)")
    ap.add_argument("--out", default="validation", help="output directory")
    args = ap.parse_args(argv)

    tasks = read_jsonl(args.tasks)
    split = load_split(args.split)
    if split is not None:
        tasks = [t for t in tasks if t["instance_id"] in split]
    if args.limit:
        tasks = tasks[: args.limit]
    agent = load_agent_patches(args.agent_patches)
    cfg = CheckerConfig(fusion=args.fusion)  # tau stays infinite while collecting scores
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    ablation_hits: Dict[str, List[bool]] = {f"without {s}": [] for s in SIGNALS}
    files_cache: Dict[str, Dict[str, str]] = {}
    for n, task in enumerate(tasks, start=1):
        iid = task["instance_id"]
        print(f"[{n}/{len(tasks)}] {iid}", file=sys.stderr)
        files = repo_files(iid, args, files_cache)
        if files is None:
            print(f"  no snapshot for {iid}; skipped", file=sys.stderr)
            continue
        edges = None
        if args.graphs and (Path(args.graphs) / f"{iid}.json").exists():
            edges = load_external_edges(str(Path(args.graphs) / f"{iid}.json"))
        try:
            patches = parse_unified_diff(task["patch"])
            ref = sites_touched(files, patches, cfg.exclude_tests, cfg.ignore_imports)
        except (PatchError, KeyError) as exc:
            print(f"  reference patch does not apply: {exc}", file=sys.stderr)
            continue
        n_files = len({p.path for p in patches})
        multi = n_files > 1 or count_blocks(patches) > 1
        base = {"instance_id": iid, "multi_site": multi, "n_reference_sites": len(ref.sites)}

        res = check_patch(files, patches, cfg, edges)
        rows.append({**base, "case": "complete", "top_score": res.top_score,
                     "hard": bool(res.hard_rule_hits), "reason": res.reason})

        if len(ref.sites) >= 2:
            for site in sorted(ref.sites):
                reduced = drop_site(ref, site)
                if not reduced:
                    continue
                try:
                    kept = sites_touched(files, reduced, cfg.exclude_tests, cfg.ignore_imports).sites
                except PatchError:
                    continue
                removed = sorted(ref.sites - kept)
                if not removed or not kept:
                    continue
                r = check_patch(files, reduced, cfg, edges, keep_candidates=True)
                top3 = [c.site for c in r.top[:3]]
                rows.append({**base, "case": "one_site_removed", "removed_sites": " ".join(removed),
                             "top_score": r.top_score, "hard": bool(r.hard_rule_hits), "reason": r.reason,
                             "in_top3": any(s in top3 for s in removed),
                             "best_rank": best_rank(r.candidates, removed)})
                for s in SIGNALS:
                    keep = tuple(x for x in SIGNALS if x != s)
                    ablation_hits[f"without {s}"].append(
                        any(x in top3_with(r.candidates, cfg, keep) for x in removed))

        if iid in agent and agent[iid].strip():
            try:
                agent_sites = sites_touched(files, agent[iid], cfg.exclude_tests, cfg.ignore_imports).sites
            except PatchError:
                agent_sites = None
            if agent_sites:
                _, full = coverage(ref.sites, agent_sites)
                r = check_patch(files, agent[iid], cfg, edges)
                rows.append({**base, "case": "agent_complete" if full else "agent_incomplete",
                             "top_score": r.top_score, "hard": bool(r.hard_rule_hits), "reason": r.reason})

    complete = [(r["top_score"], r["hard"]) for r in rows if r["case"] == "complete"]
    tau, note = (args.tau, "given") if args.tau is not None else calibrate(complete, args.target_fa)
    for r in rows:
        r["fired"] = bool(r["hard"] or r["top_score"] >= tau)

    def fired(case: str, multi: Optional[bool] = None) -> List[bool]:
        return [r["fired"] for r in rows if r["case"] == case and (multi is None or r["multi_site"] == multi)]

    loso = [r for r in rows if r["case"] == "one_site_removed"]
    metrics = {
        "complete_fixes": len(complete),
        "false_alarm_complete": rate(fired("complete")),
        "false_alarm_complete_single_site": rate(fired("complete", False)),
        "false_alarm_complete_multi_site": rate(fired("complete", True)),
        "one_site_removed_cases": len(loso),
        "fires_one_site_removed": rate([r["fired"] for r in loso]),
        "removed_site_in_top3": rate([r["in_top3"] for r in loso]),
        "fires_agent_incomplete": rate(fired("agent_incomplete")),
        "fires_agent_complete": rate(fired("agent_complete")),
        "agent_incomplete_cases": len(fired("agent_incomplete")),
        "agent_complete_cases": len(fired("agent_complete")),
        "top3_ablation": {k: rate(v) for k, v in ablation_hits.items()},
    }
    summary = {"tau": None if math.isinf(tau) else tau, "calibration": note,
               "config": {**cfg.to_dict(), "tau": None if math.isinf(tau) else tau},
               "target_false_alarm": args.target_fa, "metrics": metrics}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    keys = ["instance_id", "case", "multi_site", "n_reference_sites", "removed_sites", "top_score",
            "hard", "reason", "fired", "in_top3", "best_rank"]
    with open(out_dir / "cases.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    table = [
        "| Input | Measure | Value |",
        "| --- | --- | --- |",
        f"| {metrics['complete_fixes']} complete reference fixes | fires (false alarm) | {fmt(metrics['false_alarm_complete'])} |",
        f"| {metrics['one_site_removed_cases']} reference fixes with one site removed | fires | {fmt(metrics['fires_one_site_removed'])} |",
        f"| same | removed site in top 3 | {fmt(metrics['removed_site_in_top3'])} |",
        f"| agent patches, incomplete (n = {metrics['agent_incomplete_cases']}) | fires | {fmt(metrics['fires_agent_incomplete'])} |",
        f"| agent patches, complete (n = {metrics['agent_complete_cases']}) | fires | {fmt(metrics['fires_agent_complete'])} |",
        "",
        f"tau = {summary['tau']} ({note}); fusion = {cfg.fusion}.",
        "Top-3 hit rate with one signal dropped: "
        + ", ".join(f"{k}: {fmt(v)}" for k, v in metrics["top3_ablation"].items()) + ".",
    ]
    (out_dir / "table2.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
