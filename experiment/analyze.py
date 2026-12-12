"""Analyse each stage of the protocol from the run matrix's outputs.

    python analyze.py --config matrix.json --stage pilot   --out analysis/pilot
    python analyze.py --config matrix.json --stage main    --out analysis/main --export-refused refused.jsonl
    python analyze.py --config matrix.json --stage main    --out analysis/main --refused-grades refused_grades.jsonl
    python analyze.py --config matrix.json --stage explore --out analysis/explore

Writes results.json (all numbers) and results.md (the numbers in paper order).
Statistics are fixed by Section 7 of the report:
  * arms are paired by task; with k runs per (task, arm) a task's value is the
    mean over its k runs; differences carry 95% task-bootstrap intervals
    (10,000 draws, resampling tasks within libraries);
  * pilot: run-to-run noise d = share of tasks whose full coverage differs
    between the two A runs; OV - A with its interval; go if OV - A > 0;
    main-stage repeats k = 2 if d <= 0.10, else 3;
  * main, confirmatory (Holm over H1, H2, H3):
      H1  OV - P on E4B multi-site full coverage, two-sided bootstrap p
          (exact McNemar as a check when k = 1);
      H2  (OV - A for E4B) - (OV - A for 12B), two-sided bootstrap p;
      H3  single-site resolve V - A, one-sided 95% lower bound, non-inferior
          if it lies above -3 points (one-sided bootstrap p);
    secondary, unadjusted: V - P; headroom OV - V;
  * explore: W - V and OW - OV (rep 1 of the main stage), estimates only.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

DRAWS = 10_000
SEED = 20261212
MARGIN = 0.03


# --------------------------------------------------------------------------- loading
def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _iid(rec):
    for k in ("instance_id", "task_id", "id"):
        if rec.get(k):
            return rec[k]
    raise KeyError(f"no instance id in task_results record: {sorted(rec)}")


def _resolved(rec):
    for k in ("resolved", "is_resolved"):
        if k in rec:
            return bool(rec[k])
    if "score" in rec:
        return float(rec["score"]) >= 1.0
    m = rec.get("metrics") or {}
    if "resolved" in m:
        return bool(m["resolved"])
    raise KeyError(f"cannot find the resolve outcome in task_results record: {sorted(rec)}")


def gate_summary(events):
    submits = [e for e in events if e.get("event") == "submit"]
    refusals = [e for e in submits if not e.get("accepted")]
    first_ref_t = refusals[0]["t"] if refusals else None
    calls_after = None
    if first_ref_t is not None:
        calls_after = sum(1 for e in events if e.get("event") == "tool" and not e.get("free")
                          and e["t"] > first_ref_t)
    return {"reached": bool(submits), "n_submits": len(submits), "n_refusals": len(refusals),
            "fired": any(e.get("fired") for e in submits), "calls_after_refusal": calls_after,
            "refused_patches": [e.get("refused_patch", "") for e in refusals]}


def load_runs(stage_root):
    runs = []
    for done in sorted(Path(stage_root).glob("*/*/rep*/*/DONE.json")):
        d = done.parent
        meta = json.loads(done.read_text(encoding="utf-8"))
        for rec in read_jsonl(d / "task_results.jsonl"):
            iid = _iid(rec)
            patch_file = d / "patches" / f"{iid}.patch"
            run = {"stage": meta.get("stage"), "model": meta["model"], "arm": meta["arm"], "rep": int(meta["rep"]),
                   "set": meta["set"], "instance_id": iid, "resolved": _resolved(rec),
                   "patch": patch_file.read_text(encoding="utf-8", errors="replace") if patch_file.exists() else ""}
            run.update(gate_summary(read_jsonl(d / "gate_logs" / f"{iid}.jsonl")))
            runs.append(run)
    return runs


def wall_hours(stage_root):
    return sum(json.loads(p.read_text())["wall_seconds"] for p in Path(stage_root).glob("*/*/rep*/*/DONE.json")) / 3600


# --------------------------------------------------------------------------- coverage
class CheckerCoverage:
    """Full edit coverage with the checker's own site definitions (completeness_gate.sites)."""

    def __init__(self, tasks_jsonl, snapshots_dir, cache_dir="/tmp/gate_cache"):
        self.ref = {t["instance_id"]: t["patch"] for t in read_jsonl(tasks_jsonl)}
        self.snapshots = Path(snapshots_dir)
        self.cache = Path(cache_dir)

    def for_task(self, iid, patches):
        import shutil
        from completeness_gate import repo, sites
        from completeness_gate.diffs import parse_unified_diff

        archive = next(self.snapshots / (iid + e) for e in (".tgz", ".tar.gz", ".tar")
                       if (self.snapshots / (iid + e)).is_file())
        self.cache.mkdir(parents=True, exist_ok=True)
        root = repo.extract_snapshot(str(archive), str(self.cache))
        try:
            files = repo.load_python_files(root)
        finally:
            shutil.rmtree(root, ignore_errors=True)

        def site_set(text):
            if not text.strip():
                return set()
            try:
                ps = sites.sites_touched(files, text)
            except (TypeError, AttributeError):
                ps = sites.sites_touched(files, parse_unified_diff(text))
            return set(ps.sites)

        ref_sites = site_set(self.ref[iid])
        return [bool(sites.coverage(ref_sites, site_set(p))[1]) if p.strip() else False for p in patches]


def add_coverage(runs, coverage_fn):
    by_task = defaultdict(list)
    for r in runs:
        by_task[r["instance_id"]].append(r)
    for iid, rs in by_task.items():
        for r, full in zip(rs, coverage_fn(iid, [r["patch"] for r in rs])):
            r["full_coverage"] = bool(full)


# --------------------------------------------------------------------------- statistics
def bootstrap(contrast, strata, draws=DRAWS, seed=SEED):
    """contrast: {task: value}. Returns (point, draws) of the mean, resampling tasks within strata."""
    ids = sorted(contrast)
    vals = np.array([contrast[i] for i in ids], dtype=float)
    groups = defaultdict(list)
    for k, i in enumerate(ids):
        groups[strata[i]].append(k)
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for idx in groups.values():
        idx = np.array(idx)
        pick = rng.integers(0, len(idx), size=(draws, len(idx)))
        total += vals[idx[pick]].sum(axis=1)
    return float(vals.mean()), total / len(ids)


def ci(d, lo=2.5, hi=97.5):
    return [float(np.percentile(d, lo)), float(np.percentile(d, hi))]


def p_two_sided(d):
    return max(2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))), 1 / DRAWS)


def mcnemar_exact(gained, lost):
    gained, lost = int(gained), int(lost)
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for j, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - j) * p))
        out[name] = running
    return out


def sig3(p):
    return None if p is None else float(f"{p:.3g}")


def pts(x):
    return None if x is None else round(100 * float(x), 1)


# --------------------------------------------------------------------------- per-task values
def group(runs):
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        g[(r["model"], r["arm"], r["set"])][r["instance_id"]].append(r)
    return g


def task_means(g, model, arm, set_name, metric, rep=None):
    out = {}
    for iid, rs in g.get((model, arm, set_name), {}).items():
        rs = [r for r in rs if rep is None or r["rep"] == rep]
        if rs:
            out[iid] = float(np.mean([r[metric] for r in rs]))
    return out


def contrast(a, b, strata):
    """b - a over tasks in both, with interval, bootstrap p and (k = 1) McNemar."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    point, d = bootstrap({i: b[i] - a[i] for i in common}, strata)
    res = {"n": len(common), "a": pts(np.mean([a[i] for i in common])), "b": pts(np.mean([b[i] for i in common])),
           "diff": pts(point), "ci95": [pts(x) for x in ci(d)], "p_bootstrap": sig3(p_two_sided(d)), "_draws": d}
    if all(a[i] in (0.0, 1.0) and b[i] in (0.0, 1.0) for i in common):
        g = sum(1 for i in common if b[i] > a[i])
        l = sum(1 for i in common if a[i] > b[i])
        res.update({"gained": g, "lost": l, "p_mcnemar": sig3(mcnemar_exact(g, l))})
    return res


def arm_row(g, model, arm, set_name="multi"):
    runs = [r for rs in g.get((model, arm, set_name), {}).values() for r in rs]
    if not runs:
        return None
    refused = [r for r in runs if r["n_refusals"]]
    return {"model": model, "arm": arm, "runs": len(runs), "tasks": len(g[(model, arm, set_name)]),
            "full_coverage": pts(np.mean([r["full_coverage"] for r in runs])),
            "resolve": pts(np.mean([r["resolved"] for r in runs])),
            "exposure": pts(np.mean([r["reached"] for r in runs])),
            "runs_refused": None if arm == "A" else pts(len(refused) / len(runs)),
            "calls_after_refusal": None if arm == "A" or not refused else
            round(float(np.mean([r["calls_after_refusal"] for r in refused])), 2)}


def noise(g, model, arm, set_name, rep_a=1, rep_b=2):
    a = task_means(g, model, arm, set_name, "full_coverage", rep_a)
    b = task_means(g, model, arm, set_name, "full_coverage", rep_b)
    common = set(a) & set(b)
    if not common:
        return None
    k = sum(1 for i in common if a[i] != b[i])
    return {"tasks": len(common), "disagree": k, "d": round(k / len(common), 3)}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "_draws"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


# --------------------------------------------------------------------------- stages
def analyze_pilot(runs, meta):
    strata = {i: m["library"] for i, m in meta.items()}
    g = group(runs)
    R = {"stage": "pilot"}
    R["noise"] = noise(g, "e4b", "A", "multi_test")
    R["arms"] = [r for r in (arm_row(g, "e4b", a, "multi_test") for a in ("A", "OV")) if r]
    a = task_means(g, "e4b", "A", "multi_test", "full_coverage", rep=1)
    ov = task_means(g, "e4b", "OV", "multi_test", "full_coverage", rep=1)
    R["OV-A"] = contrast(a, ov, strata)
    go = bool(R["OV-A"] and R["OV-A"]["diff"] > 0)
    d = R["noise"]["d"] if R["noise"] else None
    R["decision"] = {"go": go, "rule": "go if OV - A > 0 points",
                     "repeats": (2 if d is not None and d <= 0.10 else 3) if go else None,
                     "repeats_rule": "k = 2 if d <= 0.10, else 3"}
    return strip(R)


def analyze_main(runs, meta, refused_grades=None):
    strata = {i: m["library"] for i, m in meta.items()}
    g = group(runs)
    R = {"stage": "main"}
    R["table"] = [r for r in (arm_row(g, m, a) for m, arms in (("e4b", ("A", "P", "V", "OV")), ("12b", ("A", "OV")))
                              for a in arms) if r]
    R["exposure"] = {m: (arm_row(g, m, "A") or {}).get("exposure") for m in ("e4b", "12b")}
    cov = lambda m, a, s="multi": task_means(g, m, a, s, "full_coverage")
    res = lambda m, a, s="multi": task_means(g, m, a, s, "resolved")
    R["H1"] = contrast(cov("e4b", "P"), cov("e4b", "OV"), strata)
    R["H1_resolve"] = contrast(res("e4b", "P"), res("e4b", "OV"), strata)
    R["V-P"] = contrast(cov("e4b", "P"), cov("e4b", "V"), strata)
    R["headroom_OV-V"] = contrast(cov("e4b", "V"), cov("e4b", "OV"), strata)
    R["OV-A"] = {m: contrast(cov(m, "A"), cov(m, "OV"), strata) for m in ("e4b", "12b")}
    R["V-A_e4b"] = contrast(cov("e4b", "A"), cov("e4b", "V"), strata)
    ea, eo, ta, to = cov("e4b", "A"), cov("e4b", "OV"), cov("12b", "A"), cov("12b", "OV")
    common = sorted(set(ea) & set(eo) & set(ta) & set(to))
    if common:
        point, d = bootstrap({i: (eo[i] - ea[i]) - (to[i] - ta[i]) for i in common}, strata)
        R["H2"] = {"n": len(common), "diff": pts(point), "ci95": [pts(x) for x in ci(d)], "p_bootstrap": sig3(p_two_sided(d))}
        reached = {m: task_means(g, m, "OV", "multi", "reached") for m in ("e4b", "12b")}
        for m, (A, O) in {"e4b": (ea, eo), "12b": (ta, to)}.items():
            gained = [i for i in set(A) & set(O) if O[i] > A[i]]
            R["H2"][f"{m}_tasks_gained"] = len(gained)
            R["H2"][f"{m}_gained_where_reached"] = sum(1 for i in gained if reached[m].get(i, 0) > 0)
    h3 = contrast(res("e4b", "A", "single"), res("e4b", "V", "single"), strata)
    if h3:
        d = h3["_draws"]
        h3["lower_bound_one_sided_95"] = pts(float(np.percentile(d, 5)))
        h3["non_inferior"] = float(np.percentile(d, 5)) > -MARGIN
        h3["p_noninferiority"] = sig3(max(float(np.mean(d <= -MARGIN)), 1 / DRAWS))
    R["H3"] = h3
    sv = [r for rs in g.get(("e4b", "V", "single"), {}).values() for r in rs]
    R["single_site_fired"] = pts(np.mean([r["n_refusals"] > 0 for r in sv])) if sv else None
    R["correct_at_refusal_ended_incorrect"] = None
    if refused_grades is not None and sv:
        ok = defaultdict(bool)
        for x in refused_grades:
            ok[(x["model"], x["arm"], int(x["rep"]), x["instance_id"])] |= bool(x["resolved"])
        R["correct_at_refusal_ended_incorrect"] = sum(
            1 for r in sv if ok[("e4b", "V", r["rep"], r["instance_id"])] and not r["resolved"])
    R["noise"] = {a: noise(g, "e4b", a, "multi") for a in ("A", "P", "V", "OV")}
    pv = {"H1": (R["H1"] or {}).get("p_bootstrap"), "H2": (R.get("H2") or {}).get("p_bootstrap"),
          "H3": (h3 or {}).get("p_noninferiority")}
    pv = {k: v for k, v in pv.items() if v is not None}
    R["holm"] = {k: sig3(v) for k, v in holm(pv).items()} if pv else {}
    return strip(R)


def analyze_explore(runs, main_runs, meta):
    strata = {i: m["library"] for i, m in meta.items()}
    g = group(runs + [r for r in main_runs if r["rep"] == 1])
    cov = lambda a: task_means(g, "e4b", a, "multi", "full_coverage", rep=1)
    return strip({"stage": "explore",
                  "W-V": contrast(cov("V"), cov("W"), strata), "OW-OV": contrast(cov("OV"), cov("OW"), strata),
                  "arms": [r for r in (arm_row(group(runs), "e4b", a) for a in ("W", "OW")) if r]})


# --------------------------------------------------------------------------- report
def fmt(x):
    return "n/a" if x is None else str(x)


def c(r, key="diff"):
    r = r or {}
    return f"{fmt(r.get(key))} points [95% CI {fmt((r.get('ci95') or [None, None])[0])}, {fmt((r.get('ci95') or [None, None])[1])}]"


def report(R, gpu_hours=None):
    L = [f"# {R['stage']} stage results", ""]
    if R["stage"] == "pilot":
        n = R["noise"] or {}
        L += [f"- run-to-run noise d: {fmt(n.get('disagree'))} of {fmt(n.get('tasks'))} tasks differ between the two A runs (d = {fmt(n.get('d'))})",
              f"- OV - A full coverage: {c(R['OV-A'])}"]
        for r in R["arms"]:
            extra = "" if r["arm"] == "A" else (f", refused {fmt(r['runs_refused'])}%, "
                                                 f"calls after refusal {fmt(r['calls_after_refusal'])}")
            L.append(f"- {r['arm']}: coverage {r['full_coverage']}%, resolve {r['resolve']}%, "
                     f"exposure {r['exposure']}%{extra}")
        dec = R["decision"]
        L += [f"- decision: {'GO' if dec['go'] else 'STOP'} ({dec['rule']}); main-stage repeats k = {fmt(dec['repeats'])} ({dec['repeats_rule']})"]
    elif R["stage"] == "main":
        L += ["| Model, arm | Runs | Full coverage % | Resolve % | Reached gate % | Runs refused % | Calls after refusal |",
              "|---|---|---|---|---|---|---|"]
        for r in R["table"]:
            L.append(f"| {r['model'].upper()} {r['arm']} | {r['runs']} | {r['full_coverage']} | {r['resolve']} | {r['exposure']} | "
                     f"{fmt(r['runs_refused']) if r['arm'] != 'A' else '--'} | {fmt(r['calls_after_refusal']) if r['arm'] != 'A' else '--'} |")
        h2, h3 = R.get("H2") or {}, R.get("H3") or {}
        L += ["", f"- H1 OV - P (E4B coverage): {c(R['H1'])}, p = {fmt((R['H1'] or {}).get('p_bootstrap'))}, Holm {fmt(R['holm'].get('H1'))}",
              f"- H1 resolve OV - P: {c(R['H1_resolve'])}",
              f"- V - P (secondary): {c(R['V-P'])}; headroom OV - V: {c(R['headroom_OV-V'])}",
              f"- OV - A: E4B {c(R['OV-A']['e4b'])}; 12B {c(R['OV-A']['12b'])}",
              f"- H2 difference: {c(h2)}, p = {fmt(h2.get('p_bootstrap'))}, Holm {fmt(R['holm'].get('H2'))}; "
              f"E4B gains where the gate was reached: {fmt(h2.get('e4b_gained_where_reached'))} of {fmt(h2.get('e4b_tasks_gained'))}",
              f"- H3 single-site resolve V - A: {c(h3)}, one-sided lower bound {fmt(h3.get('lower_bound_one_sided_95'))}, "
              f"non-inferior at -3: {fmt(h3.get('non_inferior'))}, Holm {fmt(R['holm'].get('H3'))}",
              f"- checker fired on {fmt(R['single_site_fired'])}% of single-site V runs; correct at refusal but incorrect at the end: "
              f"{fmt(R['correct_at_refusal_ended_incorrect'])}",
              f"- run-to-run noise by arm: {json.dumps(R['noise'])}"]
    else:
        L += [f"- W - V: {c(R['W-V'])}", f"- OW - OV: {c(R['OW-OV'])}"]
    if gpu_hours is not None:
        L += ["", f"Wall-clock hours of this stage's blocks (one GPU): {gpu_hours:.1f}"]
    return "\n".join(L) + "\n"


def export_refused(runs, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in runs:
            for n, p in enumerate(r["refused_patches"], 1):
                f.write(json.dumps({k: r[k] for k in ("model", "arm", "rep", "set", "instance_id")} | {"n": n, "patch": p}) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=("pilot", "main", "explore"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-refused", metavar="JSONL")
    ap.add_argument("--refused-grades", metavar="JSONL",
                    help="the --export-refused file with a boolean 'resolved' added to each line")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    meta = json.loads((Path(cfg["sets_dir"]) / "task_sets.json").read_text(encoding="utf-8"))["tasks"]
    root = Path(cfg["results_root"])
    runs = load_runs(root / args.stage)
    if not runs:
        raise SystemExit(f"no finished blocks under {root / args.stage}")
    cov = CheckerCoverage(Path(cfg["data_dir"]) / "tasks.jsonl", cfg["snapshots_dir"], cfg.get("gate_cache", "/tmp/gate_cache"))
    add_coverage(runs, cov.for_task)
    if args.export_refused:
        export_refused(runs, args.export_refused)
    if args.stage == "pilot":
        R = analyze_pilot(runs, meta)
    elif args.stage == "main":
        R = analyze_main(runs, meta, read_jsonl(args.refused_grades) if args.refused_grades else None)
    else:
        main_runs = load_runs(root / "main")
        add_coverage(main_runs, cov.for_task)
        R = analyze_explore(runs, main_runs, meta)
    R["n_runs"] = len(runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    (out / "results.md").write_text(report(R, wall_hours(root / args.stage)), encoding="utf-8")
    print(f"{len(runs)} runs analysed. See {out / 'results.md'}")


if __name__ == "__main__":
    main()
