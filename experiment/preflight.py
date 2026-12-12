"""Check everything the gate needs, before any GPU time is spent.

    python preflight.py --config matrix.json --task <a multi-site instance_id>

1. completeness_gate (the checker from the Kaggle notebook) imports and has the six arms;
2. swegemma is installed, SwegemmaContext.create_tools exists, and the names the
   hook relies on (patch_submitted, submitted_patch, agent_start_time, a
   tool-call counter) appear in the installed source;
3. the gate works offline on one real task: the oracle arm accepts the reference
   fix and refuses it with one site removed; arm V reports whether it fires.
Exit code 0 means go; anything else prints what to fix.
"""
import argparse
import inspect
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OK, BAD = "  ok  ", "  FAIL"


def check(cond, msg, problems):
    print((OK if cond else BAD), msg)
    if not cond:
        problems.append(msg)
    return cond


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", required=True, help="a multi-site task id to test the gate on")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("checker_path"):
        sys.path.insert(0, cfg["checker_path"])
    problems = []

    print("Paths")
    for key in ("data_dir", "snapshots_dir", "sets_dir"):
        check(Path(cfg[key]).is_dir(), f"{key} = {cfg[key]}", problems)
    for m, d in cfg["submissions"].items():
        check(Path(d).is_dir(), f"submission {m} = {d}", problems)

    print("Checker (completeness_gate)")
    try:
        from completeness_gate import gate as G
        check(tuple(G.ARMS) == ("A", "P", "V", "W", "OV", "OW"), f"arms {G.ARMS}", problems)
    except Exception as e:  # noqa: BLE001
        check(False, f"import completeness_gate: {e!r} (set checker_path in matrix.json)", problems)

    print("Harness (swegemma)")
    import gate_hook
    try:
        cls = gate_hook.find_context_class()
        check(True, f"SwegemmaContext in {cls.__module__}", problems)
        check(callable(getattr(cls, "create_tools", None)), "SwegemmaContext.create_tools exists", problems)
        src = ""
        for obj in (cls, sys.modules[cls.__module__]):
            try:
                src += inspect.getsource(obj)
            except (OSError, TypeError):
                pass
        try:
            src += inspect.getsource(__import__("swegemma.tools.execution", fromlist=["x"]))
        except Exception:  # noqa: BLE001
            pass
        for name in (gate_hook.PATCH_FLAG, gate_hook.PATCH_TEXT, gate_hook.CLOCK_ATTR):
            check(name in src, f"'{name}' used by the installed kit", problems)
        counter = gate_hook.detect_counter_attr(cls)
        check(counter is not None, f"tool-call counter attribute: {counter}", problems)
    except Exception as e:  # noqa: BLE001
        check(False, f"swegemma: {e!r}", problems)
    import gated_swegemma
    try:
        gated_swegemma.swegemma_main()
        check(True, "`swegemma` console script found", problems)
    except SystemExit as e:
        check(False, str(e), problems)

    print(f"Gate offline on {args.task}")
    try:
        os.environ.update({"GATE_TASKS": str(Path(cfg["data_dir"]) / "tasks.jsonl"),
                           "GATE_SNAPSHOTS": cfg["snapshots_dir"], "GATE_GRAPHS": str(Path(cfg["data_dir"]) / "graphs"),
                           "GATE_TAU": repr(float(cfg["tau"])), "GATE_CACHE": cfg.get("gate_cache", "/tmp/gate_cache")})
        from completeness_gate import repo, sites
        from completeness_gate.diffs import parse_unified_diff
        ref = gate_hook._tasks()[args.task]["patch"]
        ov = gate_hook.make_gate(args.task, "OV")
        check(ov.on_submit(ref).accept, "OV accepts the complete reference fix", problems)
        snaps = Path(cfg["snapshots_dir"])
        archive = next(snaps / (args.task + e) for e in (".tgz", ".tar.gz", ".tar") if (snaps / (args.task + e)).is_file())
        root = repo.extract_snapshot(str(archive), os.environ["GATE_CACHE"])
        files = repo.load_python_files(root)
        try:
            ps = sites.sites_touched(files, ref)
        except (TypeError, AttributeError):
            ps = sites.sites_touched(files, parse_unified_diff(ref))
        site_list = sorted(ps.sites)
        if check(len(site_list) >= 2, f"{len(site_list)} reference sites (need 2+ for this check)", problems):
            partial = sites.drop_site(ps, site_list[0])
            text = partial if isinstance(partial, str) else None
            if text is None:  # render List[FilePatch] back to text only if the package offers it
                render = getattr(sys.modules["completeness_gate.diffs"], "format_patches", None)
                text = render(partial) if render else None
            if text is not None:
                ov2 = gate_hook.make_gate(args.task, "OV")
                d = ov2.on_submit(text)
                check(not d.accept and d.extra_calls == 6, "OV refuses the fix with one site removed, grants 6 calls", problems)
                print("       message:", d.message)
            else:
                print("  skip  partial-fix check (no diff renderer in completeness_gate); the smoke run covers it")
        v = gate_hook.make_gate(args.task, "V").on_submit(ref)
        print(f"  info  arm V on the reference fix: {'fires' if not v.accept else 'silent'} (tau={cfg['tau']})")
    except Exception as e:  # noqa: BLE001
        check(False, f"offline gate: {e!r}", problems)

    print()
    if problems:
        print(f"{len(problems)} problem(s); fix these before running the matrix.")
        return 1
    print("All checks passed. Next: python run_matrix.py --config matrix.json --model e4b --smoke <task_id>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
