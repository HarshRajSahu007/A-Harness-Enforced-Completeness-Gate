# Completeness gate for small coding agents

Code for the registered report *A Harness-Enforced Completeness Gate for
Multi-Site Fixes in Small Coding Agents: Offline Validation and a Registered
Study Protocol* (Harsh Raj Sahu, University of Birmingham, 2026).

The gate runs in the agent harness at submit time. A model-free checker decides
whether a submitted patch looks incomplete; if it does, the harness refuses the
patch and gives the agent six more tool calls.

## Layout

| Path | Contents |
|---|---|
| `completeness_gate/` | The completeness checker, as used in the offline validation. `gate.py` holds `SubmitGate`: the six arms (A, P, V, W, OV, OW), the fixed messages, the two-refusal limit and the six extra calls |
| `tests/` | Unit tests for the checker (25) |
| `pyproject.toml` | Makes the checker installable: `pip install -e .` |
| `experiment/` | The harness hook, run matrix, analysis and design-analysis scripts, with 15 unit tests; see `experiment/README.md` |

The checker ranks every unedited definition in a repository as a possible
missing site, using graph proximity, name coupling and text similarity, and
fires when the fused score reaches the threshold τ. The report uses
τ = 0.03223781348929813, calibrated on the 344 training tasks.

## Quick check

```bash
pip install -e ".[test]"
python -m pytest -q tests/                      # 25 checker tests
cd experiment && python -m pytest -q tests/     # 15 experiment tests, no GPU needed
python design_analysis.py                       # recomputes Tables 5 and 6 of the report
```

To run the experiment, set `checker_path` in `experiment/matrix.json` to the
root of this repository (or install it with `pip install -e .`).

## Registered files

The report registers these two files by SHA-256. They must not change:

```
2b90deefe7d20e12caca7a3dbd770c6ec5e7fa6211bf9039443b9bd69228a908  experiment/analyze.py
3d676e8ac0e13f287ab07154de62c41bd293519845a0a9b570cd4bcdb04273cf  experiment/run_matrix.py
```

## Data

The tasks, repository snapshots and call graphs are not included. They are the
Kaggle datasets released with Patel (2026), *Small Coding Agents Fail at the
Edit, Not the Search*: `sound-swe-tasks-small-agents` and
`sound-swe-tasks-snapshots`. The offline validation notebook is at
<https://www.kaggle.com/code/harshrajsahu007/notebook73775ba258>.

## Citing

The registered version, v1.0.0, is archived on Zenodo:
[doi:10.5281/zenodo.25134335](https://doi.org/10.5281/zenodo.25134335).
The "all versions" DOI is [10.5281/zenodo.25134334](https://doi.org/10.5281/zenodo.25134334).
GitHub's "Cite this repository" button gives the same reference.

## Licence

Apache License 2.0; see `LICENSE`.
