import json
import tarfile

from completeness_gate import validate
from completeness_gate.repo import extract_snapshot, load_python_files

from test_checker import STATS_BASE, STATS_BOTH, STATS_MEAN_ONLY, STEP_BASE, STEP_F_AND_G, STEP_F_ONLY

SINGLE_BASE = {"lib/util.py": "def clamp(v, lo, hi):\n    return max(lo, min(v, hi))\n\n\ndef unused():\n    return 0\n"}
SINGLE_FIX = (
    "--- a/lib/util.py\n+++ b/lib/util.py\n@@ -1,2 +1,4 @@\n def clamp(v, lo, hi):\n"
    "+    if lo > hi:\n+        lo, hi = hi, lo\n     return max(lo, min(v, hi))\n"
)


def make_snapshot(tmp_path, instance_id, files):
    root = tmp_path / "build" / f"repo-{instance_id}"
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    snaps = tmp_path / "snapshots"
    snaps.mkdir(exist_ok=True)
    with tarfile.open(snaps / f"{instance_id}.tgz", "w:gz") as tar:
        tar.add(root, arcname=f"repo-{instance_id}")
    return snaps


def test_snapshot_extraction(tmp_path):
    snaps = make_snapshot(tmp_path, "step_1", STEP_BASE)
    root = extract_snapshot(str(snaps / "step_1.tgz"), str(tmp_path / "cache"))
    assert load_python_files(root) == STEP_BASE
    assert extract_snapshot(str(snaps / "step_1.tgz"), str(tmp_path / "cache")) == root  # cached


def test_validate_end_to_end(tmp_path):
    tasks = [
        ("step_1", STEP_BASE, STEP_F_AND_G),
        ("stats_2", STATS_BASE, STATS_BOTH),
        ("single_3", SINGLE_BASE, SINGLE_FIX),
    ]
    for iid, files, _ in tasks:
        snaps = make_snapshot(tmp_path, iid, files)
    with open(tmp_path / "tasks.jsonl", "w") as fh:
        for iid, _, patch in tasks:
            fh.write(json.dumps({"instance_id": iid, "patch": patch, "test_patch": ""}) + "\n")
    agent_dir = tmp_path / "agent_patches"
    agent_dir.mkdir()
    (agent_dir / "step_1.diff").write_text(STEP_F_ONLY)  # incomplete: misses g
    (agent_dir / "stats_2.diff").write_text(STATS_MEAN_ONLY)  # incomplete: misses the sibling
    (agent_dir / "single_3.diff").write_text(SINGLE_FIX)  # complete

    out = tmp_path / "out"
    code = validate.main([
        "--tasks", str(tmp_path / "tasks.jsonl"), "--snapshots", str(snaps),
        "--cache", str(tmp_path / "cache"), "--agent-patches", str(agent_dir),
        "--target-fa", "0.34", "--out", str(out),
    ])
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    m = summary["metrics"]
    assert m["complete_fixes"] == 3
    assert m["one_site_removed_cases"] == 4  # two sites each in step_1 and stats_2
    assert m["agent_incomplete_cases"] == 2 and m["agent_complete_cases"] == 1
    assert m["false_alarm_complete"] <= 0.34
    assert m["removed_site_in_top3"] == 1.0  # every removed site is ranked in the top three
    assert m["fires_agent_incomplete"] == 1.0
    assert (out / "table2.md").exists() and (out / "cases.csv").exists()
