"""Design analysis for the completeness-gate protocol. All inputs are labelled."""
import json, math
import numpy as np
from math import comb

# ---------------- measured (Kaggle notebook, 12 Dec 2026, held-out split) -------------
F_INC = 0.321          # checker fires on incomplete agent patches (n=53)
F_COMP = 0.207         # ... on complete agent patches (n=29)
INC_SHARE = 53 / 82    # incomplete share of released E4B patches scored on held-out tasks
FA_REF = 0.130         # false alarm on held-out complete reference fixes

# ---------------- cited figures (from the draft's own citations) ----------------------
C_VERDICT_7 = (0.40 - 0.22) / (1 - 0.22)   # [7]: verdict lifted success 22% -> 40%: share of failures converted
C_GATE_3 = 0.0                             # [3]: pre-submit gate never changed the solve rate (8/40 both arms)
BREAK_9 = 2 / 73                           # [9]: 12B kept 71 of 73 correct solutions when told to continue
LOC_7 = 0.19 - 0.22                        # [7]: location 19% vs 22% baseline

out = {}
# predicted V - A (and V - P, review converting ~0) on multi-site coverage, if every run reached the gate
ub = INC_SHARE * F_INC
out["V_minus_A_upper_c1"] = ub
out["V_minus_A_pred"] = [INC_SHARE * F_INC * C_GATE_3, INC_SHARE * F_INC * C_VERDICT_7]
out["OV_minus_A_pred"] = [INC_SHARE * C_GATE_3, INC_SHARE * C_VERDICT_7]
out["OV_minus_A_upper_c1"] = INC_SHARE
out["c_verdict_7"] = C_VERDICT_7
out["single_site_harm_upper"] = F_COMP * BREAK_9       # if every single-site run were correct at submit
out["single_site_harm_ref"] = FA_REF * BREAK_9

# ---------------- power by simulation (paired binary outcomes) ------------------------
rng = np.random.default_rng(20261212)

def mcnemar_p(g, l):
    g, l = int(g), int(l)
    n = g + l
    if n == 0: return 1.0
    k = min(g, l)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)

def sim_contrast(n, d, delta, k=1, sims=4000):
    """Per task: k runs per arm averaged. Noise: each run flips around a task's base rate.
    Model: a task's per-run outcome difference is +1/-1/0 with P(+1)=d/2+delta, P(-1)=d/2 (k=1).
    For k runs, average k independent per-run differences."""
    pg, pl = d / 2 + delta, d / 2
    draws = rng.choice([1, -1, 0], p=[pg, pl, 1 - pg - pl], size=(sims, n, k)).mean(axis=2)
    return draws  # sims x n per-task mean differences

def power_mcnemar(n, d, delta, alpha, sims=4000):
    x = sim_contrast(n, d, delta, 1, sims)
    g = (x > 0).sum(1); l = (x < 0).sum(1)
    return float(np.mean([mcnemar_p(a, b) < alpha for a, b in zip(g, l)]))

def mde(n, d, alpha, k=1, target=0.8):
    # smallest delta (in 0.5-point steps) with power >= target; k>1 uses a normal test on per-task means
    for pts in np.arange(0.5, 40.5, 0.5):
        delta = pts / 100
        if d / 2 + delta + d / 2 > 1: break
        if k == 1:
            pw = power_mcnemar(n, d, delta, alpha, 1500)
        else:
            x = sim_contrast(n, d, delta, k, 1500)
            z = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(n))
            from statistics import NormalDist
            zc = NormalDist().inv_cdf(1 - alpha / 2)
            pw = float(np.mean(z > zc))
        if pw >= target:
            return pts
    return None

def halfwidth(n, d, k=1):
    return 1.96 * math.sqrt(d / k / n) * 100

def p_equiv(n, d, delta, margin, k=1, sims=3000):
    x = sim_contrast(n, d, delta if delta >= 0 else 0, k, sims)
    if delta < 0:  # negative effect: losses more likely
        pg, pl = d / 2, d / 2 - delta
        x = rng.choice([1, -1, 0], p=[pg, pl, 1 - pg - pl], size=(sims, n, k)).mean(axis=2)
    m = x.mean(1); se = x.std(1, ddof=1) / math.sqrt(n)
    return float(np.mean((m - 1.96 * se > -margin) & (m + 1.96 * se < margin)))

def p_noninf(n, d, harm, margin, k=1, sims=3000):
    pg, pl = d / 2, d / 2 + harm
    x = rng.choice([1, -1, 0], p=[pg, pl, 1 - pg - pl], size=(sims, n, k)).mean(axis=2)
    m = x.mean(1); se = x.std(1, ddof=1) / math.sqrt(n)
    return float(np.mean(m - 1.645 * se > -margin))

D = [0.10, 0.20, 0.30]
out["mde_h1"] = {}
for d in D:
    for k in (1, 2, 3):
        out["mde_h1"][f"d{d}_k{k}"] = {"alpha05": mde(256, d, 0.05, k), "alpha0167": mde(256, d, 0.05 / 3, k)}
out["halfwidth_256"] = {f"d{d}_k{k}": round(halfwidth(256, d, k), 1) for d in D for k in (1, 2, 3)}
out["halfwidth_188"] = {f"d{d}_k{k}": round(halfwidth(188, d, k), 1) for d in D for k in (1, 2, 3)}
out["halfwidth_51"] = {f"d{d}": round(halfwidth(51, d), 1) for d in D}
out["p_equiv_h2_true0"] = {f"d{d}_k{k}": p_equiv(256, d, 0.0, 0.05, k) for d in D for k in (1, 3)}
out["p_equiv_h2_true_minus3"] = {f"d{d}_k{k}": p_equiv(256, d, -0.03, 0.05, k) for d in D for k in (1, 3)}
out["p_noninf_h4"] = {f"d{d}_k{k}": p_noninf(188, d, 0.006, 0.03, k) for d in D for k in (1, 2, 3)}
# power of H1 at the predicted upper value (if all reach the gate)
pred_hi = INC_SHARE * F_INC * C_VERDICT_7
out["power_h1_at_pred_hi"] = {f"d{d}": power_mcnemar(256, d, pred_hi, 0.05 / 3, 3000) for d in D}
# pilot: OV vs A on 51 tasks, and the A-vs-A repeat to measure d
out["pilot_power_ov_at_pred_hi"] = {f"d{d}": power_mcnemar(51, d, INC_SHARE * C_VERDICT_7, 0.05, 3000) for d in D}
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("design.json", "w"), indent=1, default=float)
