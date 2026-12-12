"""Submit-time completeness gate for multi-site fixes.

The package implements the checker, the gate and the offline validation
described in Section 3 of "Not Done Yet: A Harness-Enforced Completeness Gate
for Multi-Site Fixes in Small Coding Agents".

Standard library only; Python 3.9 or newer.
"""

from .checker import CheckerConfig, CheckResult, check_patch
from .gate import ARMS, GateDecision, SubmitGate
from .sites import coverage, sites_touched

__all__ = [
    "ARMS",
    "CheckResult",
    "CheckerConfig",
    "GateDecision",
    "SubmitGate",
    "check_patch",
    "coverage",
    "sites_touched",
]

__version__ = "0.1.0"
