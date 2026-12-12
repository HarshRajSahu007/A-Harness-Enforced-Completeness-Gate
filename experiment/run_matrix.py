"""Run the staged design of the paper through the gated harness.

    python run_matrix.py --config matrix.json --stage pilot --model e4b
    python run_matrix.py --config matrix.json --stage main --repeats 3 --model e4b
    python run_matrix.py --config matrix.json --stage main --repeats 3 --model 12b
    python run_matrix.py --config matrix.json --stage explore --model e4b
    python run_matrix.py --config matrix.json --stage pilot --model e4b --dry-run
    python run_matrix.py --config matrix.json --model e4b --smoke fastapi_11194

Stages (Section 7 of the report):
  pilot   E4B, 51 multi-site test tasks: A twice, OV once (153 runs). Measures
          run-to-run noise d (A vs A), exposure, and OV - A.
  main    k runs per (task, arm), k set from the pilot's d (k = 2 if d <= 0.10, else 3):
          E4B A, P, V, OV on 256 multi-site tasks; E4B A, V on 188 single-site tasks;
          12B A, OV on 256 multi-site tasks (1,912 runs per k).
  explore E4B W and OW once on 256 multi-site tasks (512 runs), estimation only.
Tasks are cut into blocks; inside a block every (arm, repeat) runs in a shuffled
order, so drift hits all arms alike. Each block is one swegemma call with its own
folder under results_root/<stage>/, so a crash loses at most one block.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ("pilot", "main", "explore")


def plan(stage, repeats=1):
    """{model: [(arms, set, reps)]} for a stage."""
    reps = tuple(range(1, repeats + 1))
    return {
        "pilot": {"e4b": [(("A", "OV"), "multi_test", (1,)), (("A",), "multi_test", (2,))]},
        "main": {"e4b": [(("A", "P", "V", "OV"), "multi", reps), (("A", "V"), "single", reps)],
                 "12b": [(("A", "OV"), "multi", reps)]},
        "explore": {"e4b": [(("W", "OW"), "multi", (1,))]},
    }[stage]


def expected_runs(stage, repeats=1):
    return {"pilot": 153, "main": 1912 * repeats, "explore": 512}[stage]


def repeats_for(d):
    """Pre-registered rule: repeats in the main stage from the pilot's noise d."""
    return 2 if d <= 0.10 else 3


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("data_dir", "snapshots_dir", "sets_dir", "submissions", "results_root", "tau"):
        if key not in cfg:
            raise SystemExit(f"matrix config is missing {key!r}")
    return cfg


def units(cfg, stage, model, block_size, seed, repeats=1):
    sets = json.loads((Path(cfg["sets_dir"]) / "task_sets.json").read_text(encoding="utf-8"))["sets"]
    rng = random.Random(f"{seed}-{stage}-{model}")
    out = []
    for arms, set_name, reps in plan(stage, repeats).get(model, []):
        ids = list(sets[set_name])
        rng.shuffle(ids)
        for b in range(0, len(ids), block_size):
            block = sorted(ids[b:b + block_size])
            combos = [(a, r) for a in arms for r in reps]
            rng.shuffle(combos)
            for arm, rep in combos:
                out.append({"stage": stage, "model": model, "set": set_name, "rep": rep,
                            "block": b // block_size, "arm": arm, "tasks": block})
    rank = {k: i for i, k in enumerate(dict.fromkeys(u["set"] for u in out))}
    out.sort(key=lambda u: (u["block"], rank[u["set"]]))  # stable: keeps the shuffled order in a block
    return out


def unit_dir(cfg, u):
    return (Path(cfg["results_root"]) / u["stage"] / u["model"] / u["arm"] / f"rep{u['rep']}"
            / f"{u['set']}_b{u['block']:03d}")


def write_block_tasks(cfg, u, path):
    want = set(u["tasks"])
    src = Path(cfg["data_dir"]) / "tasks.jsonl"
    with open(src, encoding="utf-8") as fin, open(path, "w", encoding="utf-8") as fout:
        for line in fin:
            if line.strip() and json.loads(line)["instance_id"] in want:
                fout.write(line)


def command(cfg, u, out_dir, tasks_file):
    c = cfg.get("harness", {})
    cmd = [sys.executable, str(HERE / "gated_swegemma.py"), "eval",
           "--tasks", str(tasks_file), "--snapshots-dir", cfg["snapshots_dir"],
           "--submission-dir", cfg["submissions"][u["model"]], "--results-dir", str(out_dir),
           "--sandbox", c.get("sandbox", "docker"),
           "--max-tool-calls", str(c.get("max_tool_calls", 28)),
           "--max-time-minutes", str(c.get("max_time_minutes", 8)),
           "--timeout-seconds", str(c.get("timeout_seconds", 240)),
           "--concurrency", str(c.get("concurrency", 4))]
    if c.get("models_yaml"):
        cmd += ["--models-yaml", c["models_yaml"]]
    return cmd + list(c.get("extra_args", []))


def env_for(cfg, u, out_dir):
    env = dict(os.environ)
    env.update({
        "GATE_ARM": u["arm"], "GATE_LOG_DIR": str(out_dir / "gate_logs"),
        "GATE_TASKS": str(Path(cfg["data_dir"]) / "tasks.jsonl"),
        "GATE_SNAPSHOTS": cfg["snapshots_dir"], "GATE_GRAPHS": str(Path(cfg["data_dir"]) / "graphs"),
        "GATE_TAU": repr(float(cfg["tau"])), "GATE_CACHE": cfg.get("gate_cache", "/tmp/gate_cache"),
    })
    if cfg.get("checker_path"):
        env["PYTHONPATH"] = cfg["checker_path"] + os.pathsep + env.get("PYTHONPATH", "")
    return env


def check_logs(out_dir, task_ids):
    """No log for any task = the hook is not active: stop. A few missing = tasks that died in setup: record."""
    logs = out_dir / "gate_logs"
    missing = [i for i in task_ids if not (logs / f"{i}.jsonl").is_file()]
    if missing and len(missing) == len(task_ids):
        raise SystemExit(f"no task in {out_dir} has a gate log. The hook is not active where the agent "
                         "runs; see the runbook's troubleshooting table ('no gate log').")
    if missing:
        print(f"warning: {len(missing)} task(s) in {out_dir} have no gate log (setup failure?): {missing}", flush=True)
    return missing


def run_unit(cfg, u, dry):
    out_dir = unit_dir(cfg, u)
    done = out_dir / "DONE.json"
    if done.exists():
        return "skip"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_file = out_dir / "tasks.jsonl"
    cmd = command(cfg, u, out_dir, tasks_file)
    if dry:
        return cmd
    write_block_tasks(cfg, u, tasks_file)
    t0 = time.time()
    with open(out_dir / "harness.log", "a", encoding="utf-8") as log:
        rc = subprocess.call(cmd, env=env_for(cfg, u, out_dir), stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f"swegemma exited {rc} for {out_dir}; see harness.log there")
    missing = check_logs(out_dir, u["tasks"])
    done.write_text(json.dumps({**{k: v for k, v in u.items() if k != "tasks"}, "n_tasks": len(u["tasks"]),
                                "missing_gate_logs": missing, "wall_seconds": round(time.time() - t0, 1)}),
                    encoding="utf-8")
    return "ran"


def smoke(cfg, model, task_id):
    """One task, arm P (always refuses the first submit): proves the hook works end to end."""
    u = {"stage": "smoke", "model": model, "set": "smoke", "rep": 0, "block": 0, "arm": "P", "tasks": [task_id]}
    out_dir = Path(cfg["results_root"]) / "_smoke" / f"{model}_{task_id}_{int(time.time())}"
    out_dir.mkdir(parents=True)
    write_block_tasks(cfg, u, out_dir / "tasks.jsonl")
    rc = subprocess.call(command(cfg, u, out_dir, out_dir / "tasks.jsonl"), env=env_for(cfg, u, out_dir))
    log = out_dir / "gate_logs" / f"{task_id}.jsonl"
    if rc != 0 or not log.exists():
        raise SystemExit(f"smoke run failed (exit {rc}); no gate log at {log}")
    events = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    submits = [e for e in events if e["event"] == "submit"]
    print(json.dumps(submits, indent=1, default=str)[:3000])
    if not submits:
        print("The agent never called submit_patch; try another task (the gate was not reached).")
    elif submits[0]["accepted"]:
        raise SystemExit("arm P accepted the first submit: the gate is not refusing. Check gate_hook.")
    elif not submits[0].get("calls_granted"):
        raise SystemExit("refusal worked but extra calls were not granted: the call counter was not found.")
    else:
        after = [e for e in events if e["event"] == "tool" and not e["free"] and e["t"] > submits[0]["t"]]
        print(f"OK: first submit refused, {len(after)} budgeted call(s) after it, "
              f"time refunded: {submits[0]['time_refunded']}. Results in {out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=STAGES, default="pilot")
    ap.add_argument("--model", required=True, choices=("e4b", "12b"))
    ap.add_argument("--repeats", type=int, default=1, help="main stage: runs per (task, arm), from the pilot")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", metavar="INSTANCE_ID")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.smoke:
        return smoke(cfg, args.model, args.smoke)
    if args.stage == "main" and args.repeats not in (2, 3):
        raise SystemExit("the main stage takes --repeats 2 or 3, set from the pilot's noise (analyze.py --stage pilot)")
    k = args.repeats if args.stage == "main" else 1
    todo = units(cfg, args.stage, args.model, args.block_size, args.seed, k)
    n_runs = sum(len(u["tasks"]) for u in todo)
    total = sum(len(u["tasks"]) for m in ("e4b", "12b") for u in units(cfg, args.stage, m, args.block_size, args.seed, k))
    print(f"{args.stage} / {args.model}: {len(todo)} invocations, {n_runs} runs "
          f"(stage total: {total}; protocol: {expected_runs(args.stage, k)})")
    if total != expected_runs(args.stage, k):
        raise SystemExit("run count differs from the protocol; check task_sets.json")
    if not todo:
        print("nothing to run for this model in this stage")
    for i, u in enumerate(todo, 1):
        r = run_unit(cfg, u, args.dry_run)
        if args.dry_run:
            if i <= 3:
                print(" ".join(r) if isinstance(r, list) else r)
            continue
        print(f"[{i}/{len(todo)}] {u['stage']} {u['model']} {u['arm']} {u['set']} rep{u['rep']} "
              f"block {u['block']}: {r}", flush=True)


if __name__ == "__main__":
    main()
