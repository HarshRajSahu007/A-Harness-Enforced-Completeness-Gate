"""The submit gate (paper, Section 3.3 and Table 1).

The harness calls :meth:`SubmitGate.on_submit` with the agent's current diff
whenever the agent calls its submit tool, and follows the decision:

* ``accept``: end the run and grade the patch;
* otherwise: return ``message`` to the agent as the submit tool's result and
  add ``extra_calls`` to its tool-call budget.

Keep the gate's own run time off the agent's clock: pause the clock around
``on_submit``. A run is refused at most ``max_refusals`` times; the next submit
is accepted. When the budget runs out without a submit, the harness grades the
last diff as usual and the gate is never asked.

Arms:

    A   never refuses
    P   refuses the first submit, always, with the review message (placebo)
    V   refuses when the checker fires, with the verdict
    W   refuses when the checker fires, with the verdict and the checker's top 3
    OV  refuses when a reference site is unedited, with the verdict
    OW  refuses when a reference site is unedited, with the verdict and the
        unedited reference sites (up to 5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .checker import CheckerConfig, CheckResult, check_patch
from .diffs import PatchError
from .sites import sites_touched

ARMS = ("A", "P", "V", "W", "OV", "OW")

REVIEW = "Before you submit, check your patch once more against the issue. You have {n} more tool calls."
VERDICT = ("The harness checked this patch and it looks incomplete: fixes like this one usually change "
           "code in more than one place. You have {n} more tool calls.")
PLACES = "Places to check: {places}."


@dataclass
class GateDecision:
    accept: bool
    message: Optional[str] = None
    extra_calls: int = 0
    fired: bool = False  # the arm's trigger fired (even if the refusal budget was spent)
    detail: Dict = field(default_factory=dict)


class SubmitGate:
    """One gate per agent run."""

    def __init__(self, arm: str, base_files: Dict[str, str],
                 checker_config: Optional[CheckerConfig] = None,
                 reference_patch: Optional[str] = None,
                 external_edges: Optional[Iterable[Tuple[str, str]]] = None,
                 max_refusals: int = 2, extra_calls: int = 6,
                 checker_places: int = 3, oracle_places: int = 5):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
        if arm in ("OV", "OW") and reference_patch is None:
            raise ValueError("oracle arms need the reference patch")
        if arm in ("V", "W") and (checker_config is None or checker_config.tau == float("inf")):
            raise ValueError("checker arms need a CheckerConfig with a calibrated tau")
        self.arm = arm
        self.base_files = base_files
        self.config = checker_config
        self.external_edges = list(external_edges) if external_edges else None
        self.max_refusals = max_refusals
        self.extra_calls = extra_calls
        self.checker_places = checker_places
        self.oracle_places = oracle_places
        self.refusals = 0
        self.submits = 0
        self.log: List[Dict] = []
        self.reference_sites: Optional[set] = None
        if reference_patch is not None:
            cfg = checker_config or CheckerConfig()
            self.reference_sites = sites_touched(base_files, reference_patch, cfg.exclude_tests,
                                                 cfg.ignore_imports).sites

    def _trigger(self, patch_text: str) -> Tuple[bool, List[str], Dict]:
        if self.arm == "A":
            return False, [], {}
        if self.arm == "P":
            return self.submits == 1, [], {}
        if self.arm in ("V", "W"):
            result: CheckResult = check_patch(self.base_files, patch_text, self.config, self.external_edges)
            places = result.locations(self.checker_places) if self.arm == "W" else []
            return result.fired, places, result.to_dict()
        cfg = self.config or CheckerConfig()
        try:
            sites = sites_touched(self.base_files, patch_text, cfg.exclude_tests, cfg.ignore_imports).sites
        except PatchError as exc:
            return False, [], {"error": str(exc)}
        missing = sorted(self.reference_sites - sites)
        places = missing[: self.oracle_places] if self.arm == "OW" else []
        return bool(missing), places, {"missing_reference_sites": missing}

    def on_submit(self, patch_text: str) -> GateDecision:
        self.submits += 1
        fired, places, detail = self._trigger(patch_text)
        if not fired or self.refusals >= self.max_refusals:
            decision = GateDecision(True, None, 0, fired, detail)
        else:
            self.refusals += 1
            template = REVIEW if self.arm == "P" else VERDICT
            message = template.format(n=self.extra_calls)
            if places:
                message += " " + PLACES.format(places=", ".join(places))
            decision = GateDecision(False, message, self.extra_calls, True, detail)
        self.log.append({"submit": self.submits, "accept": decision.accept, "fired": decision.fired,
                         "message": decision.message})
        return decision
