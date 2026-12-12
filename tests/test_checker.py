import ast
import math
import textwrap

import pytest

from completeness_gate import CheckerConfig, SubmitGate, check_patch, coverage, sites_touched
from completeness_gate.diffs import PatchError, apply_patch, count_blocks, filter_hunks, parse_unified_diff
from completeness_gate.graph import RepoModel, build_call_graph
from completeness_gate.signals import call_compatible, signature_of
from completeness_gate.sites import ModuleIndex, drop_site
from completeness_gate.validate import calibrate


def src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


# ---- fixtures -----------------------------------------------------------------------
STEP_BASE = {
    "pkg/__init__.py": "",
    "pkg/a.py": src("""
        def f(x):
            return x + 1


        def g(y):
            return f(y) * 2
    """),
}

STEP_F_ONLY = src("""
    diff --git a/pkg/a.py b/pkg/a.py
    --- a/pkg/a.py
    +++ b/pkg/a.py
    @@ -1,2 +1,2 @@
    -def f(x):
    -    return x + 1
    +def f(x, step):
    +    return x + step
""")

STEP_F_AND_G = src("""
    diff --git a/pkg/a.py b/pkg/a.py
    --- a/pkg/a.py
    +++ b/pkg/a.py
    @@ -1,6 +1,6 @@
    -def f(x):
    -    return x + 1
    +def f(x, step):
    +    return x + step


     def g(y):
    -    return f(y) * 2
    +    return f(y, 1) * 2
""")

STATS_BASE = {
    "pkg/__init__.py": "",
    "pkg/stats.py": src("""
        def mean_ratio(values, count):
            total = sum(values)
            return total / count


        def median_ratio(values, count):
            ordered = sorted(values)
            middle = ordered[len(ordered) // 2]
            return middle / count


        def format_report(name, ratio):
            return f"{name}: {ratio:.2f}"


        def load_rows(path):
            with open(path) as fh:
                return [line.split(",") for line in fh]
    """),
}

STATS_MEAN_ONLY = src("""
    --- a/pkg/stats.py
    +++ b/pkg/stats.py
    @@ -1,3 +1,3 @@
     def mean_ratio(values, count):
         total = sum(values)
    -    return total / count
    +    return total / max(count, 1)
""")

STATS_BOTH = src("""
    --- a/pkg/stats.py
    +++ b/pkg/stats.py
    @@ -1,3 +1,3 @@
     def mean_ratio(values, count):
         total = sum(values)
    -    return total / count
    +    return total / max(count, 1)
    @@ -6,4 +6,4 @@
     def median_ratio(values, count):
         ordered = sorted(values)
         middle = ordered[len(ordered) // 2]
    -    return middle / count
    +    return middle / max(count, 1)
""")

RENAME_BASE = {
    "pkg/__init__.py": "",
    "pkg/a.py": "def old_name(x):\n    return x * 2\n",
    "pkg/b.py": "from pkg.a import old_name\n\n\ndef h(v):\n    return old_name(v) + 1\n",
}

RENAME_A_ONLY = src("""
    --- a/pkg/a.py
    +++ b/pkg/a.py
    @@ -1,2 +1,2 @@
    -def old_name(x):
    +def new_name(x):
         return x * 2
""")

SHAPES = {
    "pkg/__init__.py": "",
    "pkg/shapes.py": src("""
        class Base:
            def area(self):
                return 0

            def describe(self):
                return f"area={self.area()}"


        class Square(Base):
            def __init__(self, side):
                self.side = side

            def area(self):
                return self.side ** 2

            def describe(self):
                return "square " + super().describe()


        def make(side):
            return Square(side)
    """),
}


# ---- diffs --------------------------------------------------------------------------
def test_parse_and_apply():
    patches = parse_unified_diff(STEP_F_ONLY)
    assert [p.path for p in patches] == ["pkg/a.py"]
    new_files, applied = apply_patch(STEP_BASE, patches)
    assert "def f(x, step):" in new_files["pkg/a.py"]
    assert "return f(y) * 2" in new_files["pkg/a.py"]
    assert applied[0].removed == [[1, 2]]
    assert applied[0].added == [[1, 2]]


def test_apply_with_shifted_line_numbers():
    shifted = STEP_F_ONLY.replace("@@ -1,2 +1,2 @@", "@@ -3,2 +3,2 @@")
    new_files, _ = apply_patch(STEP_BASE, parse_unified_diff(shifted))
    assert "def f(x, step):" in new_files["pkg/a.py"]


def test_mismatched_context_raises():
    bad = STEP_F_ONLY.replace("-    return x + 1", "-    return x + 99")
    with pytest.raises(PatchError):
        apply_patch(STEP_BASE, parse_unified_diff(bad))


def test_new_file():
    diff = "--- /dev/null\n+++ b/pkg/c.py\n@@ -0,0 +1,2 @@\n+def k():\n+    return 1\n"
    new_files, _ = apply_patch(STEP_BASE, parse_unified_diff(diff))
    assert new_files["pkg/c.py"] == "def k():\n    return 1\n"
    assert sites_touched(STEP_BASE, diff).sites == {"pkg/c.py::k"}


def test_blocks_and_hunk_filter():
    patches = parse_unified_diff(STATS_BOTH)
    assert count_blocks(patches) == 2
    only_first = filter_hunks(patches, lambda fi, hi: hi == 0)
    assert len(only_first[0].hunks) == 1


# ---- sites --------------------------------------------------------------------------
def test_site_mapping():
    index = ModuleIndex("pkg/shapes.py", SHAPES["pkg/shapes.py"])
    lines = SHAPES["pkg/shapes.py"].splitlines()
    assert index.site_of_line(lines.index("        return self.side ** 2") + 1) == "pkg/shapes.py::Square.area"
    assert index.site_of_line(lines.index("class Square(Base):") + 1) == "pkg/shapes.py::Square"
    assert index.site_of_line(lines.index("def make(side):") + 1) == "pkg/shapes.py::make"


def test_sites_and_coverage():
    ref = sites_touched(STEP_BASE, STEP_F_AND_G).sites
    agent = sites_touched(STEP_BASE, STEP_F_ONLY).sites
    assert ref == {"pkg/a.py::f", "pkg/a.py::g"}
    assert agent == {"pkg/a.py::f"}
    assert coverage(ref, agent) == (0.5, False)
    assert coverage(ref, ref) == (1.0, True)


def test_drop_site_inside_a_shared_hunk():
    ref = sites_touched(STEP_BASE, STEP_F_AND_G)
    assert len(ref.file_patches[0].hunks) == 1  # both sites live in one hunk
    without_f = drop_site(ref, "pkg/a.py::f")
    assert sites_touched(STEP_BASE, without_f).sites == {"pkg/a.py::g"}
    new_files, _ = apply_patch(STEP_BASE, without_f)
    assert "def f(x):" in new_files["pkg/a.py"] and "f(y, 1)" in new_files["pkg/a.py"]


def test_import_only_and_test_files_are_ignored():
    base = {"pkg/a.py": "import os\n\n\ndef f():\n    return os.sep\n", "tests/test_a.py": "def test_f():\n    pass\n"}
    diff = src("""
        --- a/pkg/a.py
        +++ b/pkg/a.py
        @@ -1,1 +1,2 @@
         import os
        +import sys
        --- a/tests/test_a.py
        +++ b/tests/test_a.py
        @@ -1,2 +1,2 @@
         def test_f():
        -    pass
        +    assert True
    """)
    assert sites_touched(base, diff).sites == set()
    assert check_patch(base, diff).reason == "no_edit"


# ---- graph --------------------------------------------------------------------------
def test_call_graph_resolution():
    modules = {p: ModuleIndex(p, t) for p, t in SHAPES.items()}
    graph = build_call_graph(RepoModel(modules))
    adj = graph.adj
    p = "pkg/shapes.py::"
    assert p + "Base.area" in adj[p + "Base.describe"]          # self.area()
    assert p + "Base.describe" in adj[p + "Square.describe"]    # super().describe() and override
    assert p + "Base.area" in adj[p + "Square.area"]            # override
    assert p + "Square.__init__" in adj[p + "make"]             # class instantiation
    hops = graph.hops_from([p + "make"], 2)
    assert hops[p + "Square.__init__"] == 1


# ---- signatures ---------------------------------------------------------------------
def test_call_compatibility():
    sig = signature_of(ast.parse("def f(x, step, *, scale=1): pass").body[0])
    call = lambda s: ast.parse(s).body[0].value
    assert not call_compatible(call("f(1)"), sig, drop_first=False)
    assert call_compatible(call("f(1, 2)"), sig, drop_first=False)
    assert call_compatible(call("f(1, step=2, scale=3)"), sig, drop_first=False)
    assert not call_compatible(call("f(1, 2, colour=3)"), sig, drop_first=False)
    assert call_compatible(call("f(*args)"), sig, drop_first=False)
    method = signature_of(ast.parse("def m(self, a): pass").body[0])
    assert call_compatible(call("obj.m(1)"), method, drop_first=True)
    assert not call_compatible(call("obj.m()"), method, drop_first=True)


# ---- checker ------------------------------------------------------------------------
def test_signature_change_with_unedited_caller_fires():
    result = check_patch(STEP_BASE, STEP_F_ONLY)
    assert result.fired and result.reason == "hard_rule"
    hit = result.hard_rule_hits[0]
    assert (hit.kind, hit.site, hit.target) == ("call_mismatch", "pkg/a.py::g", "pkg/a.py::f")
    assert result.top[0].site == "pkg/a.py::g"


def test_complete_signature_change_does_not_fire():
    result = check_patch(STEP_BASE, STEP_F_AND_G, CheckerConfig(tau=1.0))
    assert not result.fired
    assert result.hard_rule_hits == []


def test_rename_with_remaining_use_fires():
    result = check_patch(RENAME_BASE, RENAME_A_ONLY)
    assert result.fired and result.reason == "hard_rule"
    kinds = {(h.kind, h.target) for h in result.hard_rule_hits}
    assert ("dangling_name", "pkg/a.py::old_name") in kinds
    assert any(h.site == "pkg/b.py::h" for h in result.hard_rule_hits)


def test_sibling_ranks_first_by_text():
    result = check_patch(STATS_BASE, STATS_MEAN_ONLY, CheckerConfig(tau=1e-6))
    assert result.top[0].site == "pkg/stats.py::median_ratio"
    assert result.top[0].values["text"] > 0
    assert result.fired and result.reason == "score"


def test_both_siblings_fixed_has_no_candidate():
    result = check_patch(STATS_BASE, STATS_BOTH, CheckerConfig(tau=1e-6))
    assert not result.fired
    assert result.edited_sites == ["pkg/stats.py::mean_ratio", "pkg/stats.py::median_ratio"]


def test_tau_infinite_means_score_rule_off():
    result = check_patch(STATS_BASE, STATS_MEAN_ONLY)
    assert math.isinf(CheckerConfig().tau)
    assert not result.fired and result.reason == "none"


def test_plain_rrf_option_runs():
    result = check_patch(STATS_BASE, STATS_MEAN_ONLY, CheckerConfig(fusion="rrf", tau=1e-6))
    assert result.top[0].site == "pkg/stats.py::median_ratio"


def test_external_edges_add_graph_neighbours():
    edges = [("pkg/stats.py::mean_ratio", "pkg/stats.py::load_rows")]
    result = check_patch(STATS_BASE, STATS_MEAN_ONLY, CheckerConfig(tau=1e-6), external_edges=edges)
    by_site = {c.site: c for c in result.top}
    assert by_site["pkg/stats.py::load_rows"].hops == 1


# ---- gate ---------------------------------------------------------------------------
def test_gate_arm_a_and_p():
    a = SubmitGate("A", STEP_BASE)
    assert a.on_submit(STEP_F_ONLY).accept
    p = SubmitGate("P", STEP_BASE)
    first = p.on_submit(STEP_F_AND_G)
    assert not first.accept and first.extra_calls == 6
    assert first.message.startswith("Before you submit, check your patch once more")
    assert p.on_submit(STEP_F_AND_G).accept


def test_gate_checker_arms_refuse_at_most_twice():
    with pytest.raises(ValueError):
        SubmitGate("V", STEP_BASE, CheckerConfig())  # tau not calibrated
    v = SubmitGate("V", STEP_BASE, CheckerConfig(tau=10.0))
    d1, d2, d3 = (v.on_submit(STEP_F_ONLY) for _ in range(3))
    assert not d1.accept and not d2.accept and d3.accept
    assert d1.message.startswith("The harness checked this patch and it looks incomplete")
    assert "Places to check" not in d1.message
    w = SubmitGate("W", STEP_BASE, CheckerConfig(tau=10.0))
    dw = w.on_submit(STEP_F_ONLY)
    assert "Places to check: pkg/a.py::g" in dw.message
    assert v.on_submit(STEP_F_AND_G).accept


def test_gate_oracle_arms():
    ov = SubmitGate("OV", STEP_BASE, reference_patch=STEP_F_AND_G)
    d = ov.on_submit(STEP_F_ONLY)
    assert not d.accept and "Places to check" not in d.message
    assert ov.on_submit(STEP_F_AND_G).accept
    ow = SubmitGate("OW", STEP_BASE, reference_patch=STEP_F_AND_G)
    assert "Places to check: pkg/a.py::g." in ow.on_submit(STEP_F_ONLY).message


# ---- calibration --------------------------------------------------------------------
def test_calibration():
    complete = [(0.05, False), (0.04, False), (0.03, False), (0.02, False), (0.01, False),
                (0.0, False), (0.0, False), (0.0, False), (0.0, False), (0.0, False)]
    tau, note = calibrate(complete, 0.10)  # one of ten may fire
    assert note == "ok"
    assert sum(1 for s, _ in complete if s >= tau) == 1
    hard_heavy = [(0.0, True)] * 3 + [(0.0, False)] * 7
    tau, note = calibrate(hard_heavy, 0.10)
    assert math.isinf(tau) and "hard rules" in note
