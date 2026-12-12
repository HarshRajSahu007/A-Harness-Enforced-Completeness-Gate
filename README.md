<<<<<<< HEAD
# Completeness gate for small coding agents

Code for the registered report *A Harness-Enforced Completeness Gate for
Multi-Site Fixes in Small Coding Agents: Offline Validation and a Registered
Study Protocol* (Harsh Raj Sahu, University of Birmingham, 2026).

The gate runs in the agent harness at submit time. A model-free checker decides
whether a submitted patch looks incomplete; if it does, the harness refuses the
patch and gives the agent six more tool calls.

## Layout

| Folder | Contents |
|---|---|
| `checker/` | The completeness checker (`completeness_gate`) and its unit tests, as used in the offline validation |
| `experiment/` | The harness hook, run matrix, analysis and design-analysis scripts, with 15 unit tests |

See `experiment/README.md` for what each script does.

## Quick check

```bash
cd checker    && python -m pytest -q tests/   # checker tests
cd ../experiment && python -m pytest -q tests/ # 15 tests, no GPU needed
python design_analysis.py                     # recomputes Tables 5 and 6 of the report
```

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

Use the "Cite this repository" button on GitHub, or the DOI of the archived
release on Zenodo.

## Licence

Apache License 2.0; see `LICENSE`.
=======
Research Paper
>>>>>>> origin/main
