# Checker

The completeness checker (`completeness_gate`) and its unit tests, exactly as
used in the offline validation notebook. It ranks every unedited definition in
a repository as a possible missing site, using graph proximity, name coupling
and text similarity, and fires when the fused score reaches the threshold τ.

The threshold used in the report is τ = 0.03223781348929813, calibrated on the
344 training tasks.

`completeness_gate.gate.SubmitGate` implements the six arms (A, P, V, W, OV,
OW), the fixed messages, the two-refusal limit and the six extra calls.
