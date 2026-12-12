# Completeness-gate experiment kit

Code for the agent runs in *A Harness-Enforced Completeness Gate for Multi-Site
Fixes in Small Coding Agents* (staged protocol, Section 7). The step-by-step guide is the runbook doc; this
file is the map.

| File | What it does | Paper |
|---|---|---|
| `gate_hook.py` | Patches swegemma's `SwegemmaContext.create_tools()`: logs every tool call, runs `completeness_gate.gate.SubmitGate` on each `submit_patch()`, undoes refused submissions, grants 6 calls, refunds checker time | §3.3 |
| `gated_swegemma.py` | `swegemma` CLI with the hook installed | §3.3 |
| `make_task_sets.py` | 256 multi-site / 188 single-site / 51 repeat tasks; stops if counts differ | §2, §4 |
| `make_submissions.py` | Budget-Fit [11] → E4B and 12B agents, no graph tools, fixed seed | §2 |
| `preflight.py` | Checks the installed kit and the gate before GPU time | — |
| `run_matrix.py` | The staged design: pilot (153 runs), main (1,912 × k), explore (512); shuffled-arm blocks, resumable; `--smoke` proves the hook | §7 |
| `analyze.py` | Pilot decision (noise d, OV − A, k), main-stage H1/H3/H4 with Holm, exploratory W − V and OW − OV | §7 Statistics |
| `design_analysis.py` | Power, interval widths and predictions of §5–6 (seconds on a CPU) | §5, §6 |
| `tests/` | Hook tests against a fake harness; analysis tests on synthetic runs | — |

```bash
python -m pytest -q tests/          # 15 tests, no GPU or kit needed
```

The hook relies on names documented in the kit's `HARNESS_README.md`
(`patch_submitted`, `submitted_patch`, `agent_start_time`, the tool-call
counter). `preflight.py` checks them against the installed kit, and
`run_matrix.py --smoke` checks the behaviour end to end on one task.
