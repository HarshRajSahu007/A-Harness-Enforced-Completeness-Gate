import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze  # noqa: E402
import make_submissions  # noqa: E402
import make_task_sets  # noqa: E402
import run_matrix  # noqa: E402

COUNTS = {"multi_train": 205, "multi_test": 51, "single_train": 139, "single_test": 49}


def fake_tasks():
    tasks, libs = [], [f"lib{k}" for k in range(15)]
    n = 0
    for name, c in COUNTS.items():
        for _ in range(c):
            n += 1
            tasks.append({"instance_id": f"{libs[n % 15]}_{n}", "repo": f"o/{libs[n % 15]}",
                          "patch": f"p{n}", "multi_site": name.startswith("multi"),
                          "_split": name.split("_")[1]})
    return tasks


@pytest.fixture
def dataset(tmp_path):
    tasks = fake_tasks()
    data = tmp_path / "data"
    (data / make_task_sets.SPLITS).mkdir(parents=True)
    (data / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    for split, fname in (("train", "train344.txt"), ("test", "pool100.txt")):
        (data / make_task_sets.SPLITS / fname).write_text(
            "# ids\n" + "\n".join(t["instance_id"] for t in tasks if t["_split"] == split))
    make_task_sets.main(["--data", str(data), "--out", str(tmp_path / "sets")])
    cfg = {"data_dir": str(data), "snapshots_dir": str(tmp_path / "snaps"), "sets_dir": str(tmp_path / "sets"),
           "submissions": {"e4b": "sub/e4b", "12b": "sub/12b"}, "results_root": str(tmp_path / "results"),
           "tau": 0.03223781348929813}
    (tmp_path / "matrix.json").write_text(json.dumps(cfg))
    return tmp_path, cfg, tasks


def test_task_sets(dataset):
    tmp_path, _, _ = dataset
    ts = json.loads((tmp_path / "sets" / "task_sets.json").read_text())
    assert {k: len(v) for k, v in ts["sets"].items()} == make_task_sets.EXPECTED
    assert len((tmp_path / "sets" / "multi_test.jsonl").read_text().splitlines()) == 51


def test_task_sets_reject_wrong_counts(tmp_path):
    tasks = fake_tasks()[:-1]
    data = tmp_path / "d"
    (data / make_task_sets.SPLITS).mkdir(parents=True)
    (data / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    for split, fname in (("train", "train344.txt"), ("test", "pool100.txt")):
        (data / make_task_sets.SPLITS / fname).write_text("\n".join(t["instance_id"] for t in tasks if t["_split"] == split))
    with pytest.raises(SystemExit):
        make_task_sets.main(["--data", str(data), "--out", str(tmp_path / "s")])


def test_plan_counts_and_dry_run(dataset, capsys):
    tmp_path, cfg, _ = dataset
    count = lambda stage, k=1: sum(len(u["tasks"]) for m in ("e4b", "12b")
                                   for u in run_matrix.units(cfg, stage, m, 16, 1, k))
    assert count("pilot") == 153 == run_matrix.expected_runs("pilot")
    assert count("main", 2) == 2 * 1912 and count("main", 3) == 3 * 1912
    assert count("explore") == 512
    main3 = [u for m in ("e4b", "12b") for u in run_matrix.units(cfg, "main", m, 16, 1, 3)]
    keys = [(u["model"], t, u["arm"], u["rep"], u["set"]) for u in main3 for t in u["tasks"]]
    assert len(keys) == len(set(keys))  # every (model, task, arm, repeat) once
    assert {u["arm"] for u in main3 if u["model"] == "12b"} == {"A", "OV"}
    assert run_matrix.repeats_for(0.10) == 2 and run_matrix.repeats_for(0.11) == 3
    run_matrix.main(["--config", str(tmp_path / "matrix.json"), "--stage", "pilot", "--model", "e4b", "--dry-run"])
    out = capsys.readouterr().out
    assert "153 runs" in out and "protocol: 153" in out and "--max-tool-calls 28" in out and "/pilot/e4b/" in out
    with pytest.raises(SystemExit):
        run_matrix.main(["--config", str(tmp_path / "matrix.json"), "--stage", "main", "--model", "e4b", "--dry-run"])


def test_make_submissions(tmp_path):
    src = tmp_path / "bf"
    (src / "configs").mkdir(parents=True)
    (src / "prompts").mkdir()
    (src / "agent.yaml").write_text(
        "name: swe_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: !include prompts/system.md\ntools:\n"
        "  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n  - submit_patch\n"
        "  - get_code_neighbors\n  - search_similar_code\n  - get_code_subgraph\n"
        "generate_content_config: !include configs/sampling.yaml\n")
    (src / "configs" / "sampling.yaml").write_text(
        "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\nthinking_config:\n  thinking_budget: 4096\n  include_thoughts: true\n")
    (src / "prompts" / "system.md").write_text("prompt")
    (src / "eval_config.yaml").write_text("evaluation:\n  max_tool_calls: 28\n")
    z = tmp_path / "submission.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in src.rglob("*"):
            f.write(p, p.relative_to(src))
    make_submissions.main(["--budget-fit", str(z), "--out", str(tmp_path / "subs"), "--seed", "7"])
    a = (tmp_path / "subs" / "e4b" / "agent.yaml").read_text()
    assert "model: gemma-4-e4b-it-qat-w4a16-ct" in a and "get_code" not in a and "search_similar" not in a
    assert "  - submit_patch\n" in a and "generate_content_config" in a
    s = (tmp_path / "subs" / "12b" / "configs" / "sampling.yaml").read_text()
    assert "seed: 7" in s and "temperature: 0.2" in s and "thinking_budget: 4096" in s
    assert "gemma-4-12b" in (tmp_path / "subs" / "12b" / "agent.yaml").read_text()


# ----------------------------------------------------------------------------- analysis
def synth(sets, stage, k=1, seed=0):
    """Synthetic outcomes with known structure: OV lifts coverage most, V a little, 12B reaches the gate less."""
    rng = random.Random(seed)
    lift = {"A": 0, "P": 0.01, "V": 0.05, "OV": 0.15, "W": 0.05, "OW": 0.15}
    reach = {"e4b": 0.8, "12b": 0.3}
    plan = {"pilot": [("e4b", "A", "multi_test", 1), ("e4b", "A", "multi_test", 2), ("e4b", "OV", "multi_test", 1)],
            "main": [("e4b", a, "multi", r) for a in ("A", "P", "V", "OV") for r in range(1, k + 1)]
                    + [("e4b", a, "single", r) for a in ("A", "V") for r in range(1, k + 1)]
                    + [("12b", a, "multi", r) for a in ("A", "OV") for r in range(1, k + 1)],
            "explore": [("e4b", a, "multi", 1) for a in ("W", "OW")]}[stage]
    runs = []
    for model, arm, set_name, rep in plan:
        for iid in sets[set_name]:
            base = random.Random(f"{iid}{model}").random()
            reached = rng.random() < reach[model]
            cov = (base + rng.gauss(0, 0.1)) < 0.3 + (lift[arm] if reached else 0)
            refused = arm != "A" and reached and rng.random() < 0.4
            runs.append({"stage": stage, "model": model, "arm": arm, "rep": rep, "set": set_name, "instance_id": iid,
                         "full_coverage": cov, "resolved": cov and rng.random() < 0.6, "reached": reached,
                         "n_refusals": int(refused), "calls_after_refusal": 5 if refused else None,
                         "refused_patches": ["x"] if refused else []})
    return runs


def test_pilot_analysis(dataset):
    tmp_path, cfg, _ = dataset
    ts = json.loads((tmp_path / "sets" / "task_sets.json").read_text())
    R = analyze.analyze_pilot(synth(ts["sets"], "pilot"), ts["tasks"])
    assert R["noise"]["tasks"] == 51 and 0 <= R["noise"]["d"] <= 1
    assert R["OV-A"]["n"] == 51 and R["OV-A"]["ci95"][0] <= R["OV-A"]["diff"] <= R["OV-A"]["ci95"][1]
    assert R["decision"]["go"] == (R["OV-A"]["diff"] > 0)
    if R["decision"]["go"]:
        assert R["decision"]["repeats"] == (2 if R["noise"]["d"] <= 0.10 else 3)
    assert "decision" in analyze.report(R)


def test_main_analysis(dataset):
    tmp_path, cfg, _ = dataset
    ts = json.loads((tmp_path / "sets" / "task_sets.json").read_text())
    R = analyze.analyze_main(synth(ts["sets"], "main", k=3), ts["tasks"])
    rows = {(r["model"], r["arm"]): r for r in R["table"]}
    assert set(rows) == {("e4b", a) for a in ("A", "P", "V", "OV")} | {("12b", "A"), ("12b", "OV")}
    assert rows[("e4b", "A")]["runs"] == 3 * 256 and rows[("e4b", "A")]["tasks"] == 256
    assert R["H1"]["n"] == 256 and "p_mcnemar" not in R["H1"]  # k = 3: per-task means, no McNemar
    assert R["H1"]["diff"] > R["V-P"]["diff"]  # OV lifts more than V in the synthetic data
    assert R["H2"]["n"] == 256 and R["H2"]["e4b_gained_where_reached"] <= R["H2"]["e4b_tasks_gained"]
    assert R["H3"]["n"] == 188 and "lower_bound_one_sided_95" in R["H3"]
    assert set(R["holm"]) == {"H1", "H2", "H3"} and R["noise"]["A"]["tasks"] == 256
    R1 = analyze.analyze_main(synth(ts["sets"], "main", k=1), ts["tasks"])
    assert R1["H1"]["p_mcnemar"] == analyze.sig3(analyze.mcnemar_exact(R1["H1"]["gained"], R1["H1"]["lost"]))
    md = analyze.report(R, gpu_hours=12.5)
    assert "H1 OV - P" in md and "12.5" in md
    E = analyze.analyze_explore(synth(ts["sets"], "explore"), synth(ts["sets"], "main", k=1), ts["tasks"])
    assert E["W-V"]["n"] == 256 and E["OW-OV"]["n"] == 256


def test_stats_helpers():
    assert analyze.mcnemar_exact(0, 0) == 1.0
    assert analyze.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert analyze.mcnemar_exact(5, 5) == 1.0
    adj = analyze.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    point, d = analyze.bootstrap({f"t{i}": float(i % 2) for i in range(100)}, {f"t{i}": i % 5 for i in range(100)},
                                 draws=2000)
    assert analyze.p_two_sided(np.array([1.0] * 100)) == 1 / analyze.DRAWS
    assert analyze.p_two_sided(np.array([-1.0, 1.0] * 50)) == 1.0
    assert point == 0.5 and abs(np.mean(d) - 0.5) < 0.01


def test_load_runs_end_to_end(dataset):
    tmp_path, cfg, _ = dataset
    ts = json.loads((tmp_path / "sets" / "task_sets.json").read_text())
    iids = ts["sets"]["multi"][:3]
    d = Path(cfg["results_root"]) / "main" / "e4b" / "V" / "rep1" / "multi_b000"
    (d / "patches").mkdir(parents=True)
    (d / "gate_logs").mkdir()
    (d / "DONE.json").write_text(json.dumps({"stage": "main", "model": "e4b", "arm": "V", "rep": 1, "set": "multi",
                                              "block": 0, "n_tasks": 3, "wall_seconds": 3600}))
    with open(d / "task_results.jsonl", "w") as f:
        for k, i in enumerate(iids):
            f.write(json.dumps({"instance_id": i, "resolved": k == 0}) + "\n")
    (d / "patches" / f"{iids[0]}.patch").write_text("diff A")
    (d / "gate_logs" / f"{iids[0]}.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"t": 0, "event": "start", "arm": "V"},
        {"t": 1, "event": "tool", "name": "run_command", "free": False},
        {"t": 2, "event": "tool", "name": "submit_patch", "free": True},
        {"t": 2.1, "event": "submit", "accepted": False, "fired": True, "refused_patch": "diff 0"},
        {"t": 3, "event": "tool", "name": "edit_file", "free": False},
        {"t": 4, "event": "tool", "name": "run_command", "free": False},
        {"t": 5, "event": "submit", "accepted": True, "fired": False}]) + "\n")
    runs = analyze.load_runs(Path(cfg["results_root"]) / "main")
    assert len(runs) == 3
    r0 = next(r for r in runs if r["instance_id"] == iids[0])
    assert r0["reached"] and r0["n_refusals"] == 1 and r0["calls_after_refusal"] == 2 and r0["patch"] == "diff A"
    r1 = next(r for r in runs if r["instance_id"] == iids[1])
    assert not r1["reached"] and r1["patch"] == "" and r1["calls_after_refusal"] is None
    analyze.add_coverage(runs, lambda iid, patches: [p == "diff A" for p in patches])
    assert [r["full_coverage"] for r in runs].count(True) == 1
    assert analyze.wall_hours(Path(cfg["results_root"]) / "main") == 1.0
    out = tmp_path / "refused.jsonl"
    analyze.export_refused(runs, out)
    assert json.loads(out.read_text())["patch"] == "diff 0"


def test_check_logs(tmp_path):
    (tmp_path / "gate_logs").mkdir()
    with pytest.raises(SystemExit):
        run_matrix.check_logs(tmp_path, ["a", "b"])
    (tmp_path / "gate_logs" / "a.jsonl").write_text("{}\n")
    assert run_matrix.check_logs(tmp_path, ["a", "b"]) == ["b"]
