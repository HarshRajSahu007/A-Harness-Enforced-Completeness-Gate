"""Split the 444 tasks into the sets the run matrix needs, and check the counts.

    python make_task_sets.py --data /path/to/sound-swe-tasks-small-agents --out sets/

Writes sets/task_sets.json plus one tasks JSONL per set:
  multi.jsonl (256), single.jsonl (188), multi_test.jsonl (51 = repeats).
A task is single-site when its reference fix changes one block in one file [1].
"""
import argparse
import json
from pathlib import Path

EXPECTED = {"multi": 256, "single": 188, "multi_test": 51, "single_test": 49,
            "multi_train": 205, "single_train": 139}
SPLITS = Path("code/infra/aws/paper/tasksets")


def read_ids(path: Path):
    return {l.strip() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")}


def is_single_site(task: dict) -> bool:
    for key in ("multi_site", "is_multi_site"):  # use [1]'s own label when present
        if key in task:
            return not bool(task[key])
    if "site_class" in task:
        return str(task["site_class"]).lower().startswith("single")
    from completeness_gate.diffs import count_blocks, parse_unified_diff
    fps = parse_unified_diff(task["patch"])
    return len(fps) == 1 and count_blocks(fps) == 1


def library(task: dict) -> str:
    return task.get("repo", "").split("/")[-1] or task["instance_id"].rsplit("_", 1)[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root of the small-agents dataset (has tasks.jsonl)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(l) for l in (data / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train = read_ids(data / SPLITS / "train344.txt")
    test = read_ids(data / SPLITS / "pool100.txt")
    by_id = {t["instance_id"]: t for t in tasks}
    single = sorted(i for i, t in by_id.items() if is_single_site(t))
    multi = sorted(i for i in by_id if i not in set(single))
    sets = {
        "multi": multi, "single": single,
        "multi_test": sorted(set(multi) & test), "single_test": sorted(set(single) & test),
        "multi_train": sorted(set(multi) & train), "single_train": sorted(set(single) & train),
    }
    counts = {k: len(v) for k, v in sets.items()}
    bad = {k: (counts[k], EXPECTED[k]) for k in EXPECTED if counts[k] != EXPECTED[k]}
    if bad:
        raise SystemExit(f"set sizes differ from the paper (got, expected): {bad}. "
                         "Check the single/multi-site rule against [1] before running anything.")
    meta = {i: {"library": library(t), "single_site": i in set(single), "split": "test" if i in test else "train"}
            for i, t in by_id.items()}
    (out / "task_sets.json").write_text(json.dumps({"sets": sets, "tasks": meta}, indent=1), encoding="utf-8")
    for name in ("multi", "single", "multi_test"):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i in sets[name]:
                f.write(json.dumps(by_id[i]) + "\n")
    print("ok:", counts)


if __name__ == "__main__":
    main()
