import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "fakes"))

import gate_hook  # noqa: E402
from swegemma.context import SwegemmaContext  # noqa: E402


@dataclass
class Decision:
    accept: bool
    message: str = None
    extra_calls: int = 0
    fired: bool = False
    detail: dict = field(default_factory=dict)


class RefuseFirst:
    """Behaves like arm P: refuses the first submit, accepts the next."""

    def __init__(self):
        self.seen = []

    def on_submit(self, patch):
        self.seen.append(patch)
        if len(self.seen) == 1:
            return Decision(False, "Before you submit, check your patch once more against the issue. "
                                   "You have 6 more tool calls.", 6, True)
        return Decision(True)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("GATE_ARM", "P")
    monkeypatch.setenv("GATE_LOG_DIR", str(tmp_path / "logs"))
    gates = {}
    monkeypatch.setattr(gate_hook, "make_gate", lambda iid, arm: gates.setdefault(iid, RefuseFirst()))
    SwegemmaContext.create_tools = SwegemmaContext.__dict__["create_tools"]
    if getattr(SwegemmaContext.create_tools, "_gate_patched", False):  # undo an earlier test's patch
        SwegemmaContext.create_tools = SwegemmaContext.create_tools.__wrapped__
    SwegemmaContext._gate_counter_attr = "tool_calls_used"
    gate_hook.install(SwegemmaContext)
    return tmp_path, gates


def tools_by_name(tools):
    return {(getattr(t, "name", None) or t.__name__): (getattr(t, "func", None) or t) for t in tools}


def events(tmp_path, iid):
    return [json.loads(l) for l in (tmp_path / "logs" / f"{iid}.jsonl").read_text().splitlines()]


def test_refuse_then_accept(setup):
    tmp_path, gates = setup
    ctx = SwegemmaContext("lib_1", max_tool_calls=3)
    t = tools_by_name(ctx.create_tools())
    for _ in range(3):
        t["run_command"]("ls")
    assert json.loads(t["run_command"]("ls"))["error_type"] == "BudgetExhausted"
    ctx.workspace_diff = "diff --git a/x.py b/x.py\n"
    start = ctx.agent_start_time

    out = json.loads(t["submit_patch"]())
    assert out["error_type"] == "SubmissionRefused" and "6 more tool calls" in out["error_message"]
    assert ctx.patch_submitted is False and ctx.submitted_patch is None
    assert ctx.agent_start_time >= start  # checker time refunded
    for _ in range(6):  # the six granted calls work, the seventh does not
        assert json.loads(t["run_command"]("ls"))["status"] == "ok"
    assert json.loads(t["run_command"]("ls"))["error_type"] == "BudgetExhausted"

    out = json.loads(t["submit_patch"]())
    assert out["status"] == "ok" and ctx.patch_submitted is True
    assert gates["lib_1"].seen == ["diff --git a/x.py b/x.py\n"] * 2

    ev = events(tmp_path, "lib_1")
    subs = [e for e in ev if e["event"] == "submit"]
    assert [s["accepted"] for s in subs] == [False, True]
    assert subs[0]["calls_granted"] is True and subs[0]["refused_patch"].startswith("diff --git")
    budgeted = [e for e in ev if e["event"] == "tool" and not e["free"]]
    assert len(budgeted) == 3 + 1 + 6 + 1


def test_async_tools(setup):
    tmp_path, _ = setup
    ctx = SwegemmaContext("lib_2", async_tools=True)
    t = tools_by_name(ctx.create_tools())
    ctx.workspace_diff = "d"
    assert json.loads(asyncio.run(t["submit_patch"]()))["error_type"] == "SubmissionRefused"
    assert json.loads(asyncio.run(t["submit_patch"]()))["status"] == "ok"
    assert ctx.patch_submitted is True


def test_free_tools_and_no_submit_without_flag(setup):
    tmp_path, gates = setup
    ctx = SwegemmaContext("lib_3")
    t = tools_by_name(ctx.create_tools())
    t["get_status"]()
    ev = events(tmp_path, "lib_3")
    assert ev[0]["event"] == "start" and ev[0]["arm"] == "P"
    assert ev[1] == {**ev[1], "event": "tool", "name": "get_status", "free": True}
    assert "lib_3" not in gates  # the checker is never built unless the agent submits


def test_detect_counter_and_find_class(monkeypatch):
    import swegemma.context as fake
    assert gate_hook.detect_counter_attr(fake.SwegemmaContext) == "tool_calls_used"
    assert gate_hook.find_context_class() is fake.SwegemmaContext


def test_missing_submit_tool_is_an_error(setup):
    ctx = SwegemmaContext("lib_4")
    with pytest.raises(gate_hook.GateSetupError):
        gate_hook.wrap_tools([lambda: None], ctx)


def test_bad_arm(monkeypatch):
    monkeypatch.setenv("GATE_ARM", "X")
    with pytest.raises(gate_hook.GateSetupError):
        gate_hook.arm()
