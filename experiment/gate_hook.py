"""Submit-time completeness gate for the swegemma harness.

Importing this module and calling install() patches swegemma's
SwegemmaContext.create_tools() so that

  * every tool call is logged (name, time, status) to GATE_LOG_DIR/<id>.jsonl;
  * submit_patch() runs the original submit (which computes the diff), then asks
    completeness_gate.gate.SubmitGate whether to accept.  On refusal it undoes
    the submission (patch_submitted = False), grants the decision's extra tool
    calls, and returns the fixed refusal message to the agent;
  * the checker's own run time is taken off the agent's clock.

Configuration comes from environment variables (set by run_matrix.py):

  GATE_ARM        one of A, P, V, W, OV, OW              (required)
  GATE_LOG_DIR    directory for per-task JSONL logs       (required)
  GATE_TASKS      tasks.jsonl with reference patches      (required for OV/OW)
  GATE_SNAPSHOTS  directory with <instance_id>.tgz        (required)
  GATE_GRAPHS     directory with <instance_id>.json       (optional)
  GATE_TAU        frozen checker threshold                (required for V/W)
  GATE_CACHE      scratch dir for snapshot extraction     (default: /tmp/gate_cache)

Nothing here changes the grader, the sandbox, or the prompt.  The swegemma
attribute names it relies on come from the kit's HARNESS_README; preflight.py
checks them against the installed version before any GPU time is spent.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import json
import os
import pkgutil
import re
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Optional

ARMS = ("A", "P", "V", "W", "OV", "OW")
FREE_TOOLS = {"submit_patch", "get_status"}  # harness: these never count toward tool_calls
_LOCK = threading.Lock()
_TASKS: Optional[Dict[str, dict]] = None

# Names documented in HARNESS_README (sections 6.1 and 7.1).
PATCH_FLAG = "patch_submitted"
PATCH_TEXT = "submitted_patch"
CLOCK_ATTR = "agent_start_time"
COUNTER_CANDIDATES = ("tool_calls_used", "_tool_calls_used", "tool_call_count", "_tool_call_count", "n_tool_calls")


class GateSetupError(RuntimeError):
    pass


# --------------------------------------------------------------------------- config
def _env(name: str, required: bool = True, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(name, default)
    if required and not v:
        raise GateSetupError(f"environment variable {name} is not set")
    return v


def arm() -> str:
    a = _env("GATE_ARM")
    if a not in ARMS:
        raise GateSetupError(f"GATE_ARM={a!r}; expected one of {ARMS}")
    return a


def _tasks() -> Dict[str, dict]:
    global _TASKS
    if _TASKS is None:
        path = _env("GATE_TASKS", required=False)
        _TASKS = {}
        if path:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        _TASKS[t["instance_id"]] = t
    return _TASKS


# --------------------------------------------------------------------------- swegemma lookup
def find_context_class():
    """Locate swegemma's SwegemmaContext wherever this kit version defines it."""
    import swegemma  # noqa: F401  (must be installed)

    pkg = importlib.import_module("swegemma")
    subs = list(pkgutil.walk_packages(pkg.__path__, "swegemma.", onerror=lambda name: None))
    for mod in [pkg] + subs:
        name = mod.__name__ if hasattr(mod, "__name__") else mod.name
        try:
            m = importlib.import_module(name)
        except Exception:
            continue
        cls = getattr(m, "SwegemmaContext", None)
        if inspect.isclass(cls) and cls.__module__ == m.__name__:
            return cls
    raise GateSetupError("SwegemmaContext not found in the installed swegemma package")


def detect_counter_attr(cls) -> Optional[str]:
    """Find the attribute swegemma increments for each budgeted tool call."""
    srcs = []
    for obj in [cls] + [importlib.import_module(cls.__module__)]:
        try:
            srcs.append(inspect.getsource(obj))
        except (OSError, TypeError):
            pass
    try:  # the budget_gated decorator usually lives with the tools
        exec_mod = importlib.import_module("swegemma.tools.execution")
        srcs.append(inspect.getsource(exec_mod))
    except Exception:
        pass
    pat = re.compile(r"\.([A-Za-z_]*tool_call[A-Za-z_]*)\s*\+=\s*1")
    for s in srcs:
        m = pat.search(s)
        if m:
            return m.group(1)
    return None


def instance_id_of(ctx) -> str:
    for path in ("task.instance_id", "instance_id", "task_id", "task.id"):
        obj = ctx
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, str) and obj:
            return obj
    for v in vars(ctx).values():  # last resort: any attribute holding a task object
        iid = getattr(v, "instance_id", None)
        if isinstance(iid, str) and iid:
            return iid
    raise GateSetupError("cannot find the task's instance_id on SwegemmaContext")


# --------------------------------------------------------------------------- gate factory
def make_gate(instance_id: str, arm_name: str):
    """Build completeness_gate.gate.SubmitGate for one task (tests replace this)."""
    from completeness_gate import graph as cg_graph, repo as cg_repo
    from completeness_gate.checker import CheckerConfig
    from completeness_gate.gate import SubmitGate

    snaps = Path(_env("GATE_SNAPSHOTS"))
    archive = next((snaps / (instance_id + ext) for ext in (".tgz", ".tar.gz", ".tar")
                    if (snaps / (instance_id + ext)).is_file()), None)
    if archive is None:
        raise GateSetupError(f"no snapshot for {instance_id} in {snaps}")
    cache = Path(_env("GATE_CACHE", required=False, default="/tmp/gate_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    root = cg_repo.extract_snapshot(str(archive), str(cache))
    try:
        base_files = cg_repo.load_python_files(root)
    finally:
        if Path(root).resolve().parent == cache.resolve():
            shutil.rmtree(root, ignore_errors=True)

    edges = None
    graphs = _env("GATE_GRAPHS", required=False)
    if graphs and (Path(graphs) / f"{instance_id}.json").is_file():
        edges = cg_graph.load_external_edges(str(Path(graphs) / f"{instance_id}.json"))

    tau = float(_env("GATE_TAU")) if arm_name in ("V", "W") else float(_env("GATE_TAU", False, "inf"))
    ref = _tasks().get(instance_id, {}).get("patch") if arm_name in ("OV", "OW") else None
    if arm_name in ("OV", "OW") and not ref:
        raise GateSetupError(f"oracle arm {arm_name} needs the reference patch of {instance_id} in GATE_TASKS")
    return SubmitGate(arm=arm_name, base_files=base_files, checker_config=CheckerConfig(tau=tau),
                      reference_patch=ref, external_edges=edges)


# --------------------------------------------------------------------------- per-task state
class TaskState:
    def __init__(self, ctx):
        self.ctx = ctx
        self.instance_id = instance_id_of(ctx)
        self.arm = arm()
        self.gate = None
        log_dir = Path(_env("GATE_LOG_DIR"))
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"{self.instance_id}.jsonl"
        self.t0 = time.time()
        self.submits = 0
        self.log({"event": "start", "arm": self.arm})

    def log(self, rec: dict):
        rec = {"t": round(time.time() - getattr(self, "t0", time.time()), 3), **rec}
        with _LOCK, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def _counter_attr(ctx) -> Optional[str]:
    name = getattr(type(ctx), "_gate_counter_attr", None)
    if name and isinstance(getattr(ctx, name, None), int):
        return name
    for n in COUNTER_CANDIDATES:
        if isinstance(getattr(ctx, n, None), int):
            return n
    return None


def grant_calls(ctx, n: int) -> bool:
    """Give the agent n more budgeted tool calls by lowering its used-call counter."""
    name = _counter_attr(ctx)
    if name is None or n <= 0:
        return False
    setattr(ctx, name, getattr(ctx, name) - n)
    return True


def refund_time(ctx, seconds: float) -> bool:
    """Move the agent clock's start forward so checker time is not charged."""
    v = getattr(ctx, CLOCK_ATTR, None)
    if isinstance(v, (int, float)):
        setattr(ctx, CLOCK_ATTR, v + seconds)
        return True
    if isinstance(v, datetime):
        setattr(ctx, CLOCK_ATTR, v + timedelta(seconds=seconds))
        return True
    return False


def _status_of(result: Any) -> Optional[str]:
    if isinstance(result, str):
        try:
            return json.loads(result).get("status")
        except (ValueError, AttributeError):
            return None
    if isinstance(result, dict):
        return result.get("status")
    return None


def on_submit(state: TaskState, original: Callable[[], Any], result: Any) -> Any:
    """Called after the original submit_patch ran. Returns what the agent sees."""
    ctx = state.ctx
    state.submits += 1
    patch = getattr(ctx, PATCH_TEXT, "") or ""
    counter = _counter_attr(ctx)
    used = getattr(ctx, counter) if counter else None
    t_start = time.time()
    if state.gate is None:
        state.gate = make_gate(state.instance_id, state.arm)
    decision = state.gate.on_submit(patch)
    checker_s = time.time() - t_start
    refunded = refund_time(ctx, checker_s)
    rec = {"event": "submit", "n": state.submits, "accepted": bool(decision.accept),
           "fired": bool(getattr(decision, "fired", False)), "tool_calls_used": used,
           "checker_seconds": round(checker_s, 3), "time_refunded": refunded,
           "patch_chars": len(patch), "detail": getattr(decision, "detail", {})}
    if decision.accept:
        state.log(rec)
        return result
    # refusal: undo the submission so the harness keeps the agent running
    setattr(ctx, PATCH_FLAG, False)
    setattr(ctx, PATCH_TEXT, None)
    granted = grant_calls(ctx, int(decision.extra_calls))
    rec.update({"message": decision.message, "extra_calls": decision.extra_calls,
                "calls_granted": granted, "refused_patch": patch})
    state.log(rec)
    return json.dumps({"status": "error", "error_type": "SubmissionRefused",
                       "error_message": decision.message})


# --------------------------------------------------------------------------- tool wrapping
def _wrap_callable(fn: Callable, name: str, state: TaskState) -> Callable:
    is_submit = name == "submit_patch"

    def after(result):
        state.log({"event": "tool", "name": name, "free": name in FREE_TOOLS, "status": _status_of(result)})
        if is_submit and getattr(state.ctx, PATCH_FLAG, False):
            return on_submit(state, fn, result)
        return result

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapper(*a, **k):
            return after(await fn(*a, **k))
    else:
        @functools.wraps(fn)
        def wrapper(*a, **k):
            return after(fn(*a, **k))
    wrapper._gate_wrapped = True
    return wrapper


def _tool_name(tool) -> Optional[str]:
    return getattr(tool, "name", None) or getattr(tool, "__name__", None)


def wrap_tools(tools, ctx):
    state = TaskState(ctx)
    setattr(ctx, "_gate_state", state)

    def wrap_one(tool):
        name = _tool_name(tool)
        if name is None:
            return tool
        if callable(tool) and not hasattr(tool, "func"):
            return _wrap_callable(tool, name, state)
        fn = getattr(tool, "func", None)
        if callable(fn) and not getattr(fn, "_gate_wrapped", False):
            tool.func = _wrap_callable(fn, name, state)
        return tool

    if isinstance(tools, dict):
        return {k: wrap_one(v) for k, v in tools.items()}
    wrapped = [wrap_one(t) for t in tools]
    names = {_tool_name(t) for t in wrapped}
    if "submit_patch" not in names:
        raise GateSetupError(f"create_tools() returned no submit_patch tool (got {sorted(n for n in names if n)})")
    return type(tools)(wrapped) if isinstance(tools, (list, tuple)) else wrapped


def install(context_class=None) -> type:
    """Patch SwegemmaContext.create_tools. Safe to call twice."""
    arm()  # fail fast on bad configuration
    _env("GATE_LOG_DIR")
    cls = context_class or find_context_class()
    if getattr(cls.create_tools, "_gate_patched", False):
        return cls
    original = cls.create_tools
    cls._gate_counter_attr = detect_counter_attr(cls) if context_class is None else getattr(cls, "_gate_counter_attr", None)

    @functools.wraps(original)
    def create_tools(self, *a, **k):
        return wrap_tools(original(self, *a, **k), self)

    create_tools._gate_patched = True
    cls.create_tools = create_tools
    return cls
