# Failure policy of bbsolver

Status: 2026-12-07. Scope: what bbsolver does when a block is invalid, degenerate or numerically degraded,
with thresholds derived from the stress benchmark benchmark, the fix of the 6 valid blocks that stress benchmark found refused, and a
test of a per-state drift threshold. This document is the base of the "diagnostics and failure policy"
section of a paper on bbsolver. Every statement is measured here (with the script that produces it) or
marked *inference*.

**Outcome.**
- The policy is now explicit: raise / status "warning" with a list of issues / status "ok", plus an
  error indicator.
- Two thresholds are revised from stress-benchmark data: the flow gap was never reached, and the imaginary residue
  gave 473 false alarms.
- The 6 refused blocks are solved, to |ΔP| ≤ 10⁻¹⁴.
- A per-state drift threshold 10·√eps·λ_ij beats the absolute 10⁻⁸ on the worst case on every data set,
  including a pre-registered hold-out (worst |ΔP| 7.1·10⁻⁹ vs 1.3·10⁻⁷). Decision: it is an option
  (`DRIFT_RULE = "rate"`); the default stays the absolute 10⁻⁸ (§5). **Superseded by the exact-deflation fix (§5.1):** with the
  repaired solver the default reaches 8.3·10⁻¹⁰ on the hold-out and the per-state rule 7.2·10⁻⁹.
- Validation suites 1–10 were unchanged with either rule, and the test suite passed with either rule (the option
  has since been removed, §5.1).

## 1. The policy

`bbsolver.solve_block` (docstring, "Failure policy"):

| outcome | when | what the caller gets |
|---|---|---|
| `BBsolverError` | invalid input (shapes, negative rates, N ≤ 0); no filling or no draining state even with exact classification (no steady state as posed); a Z block or a boundary process that cannot be left; a singular linear system | exception with a message naming the cause |
| status `"warning"` | solved, but a diagnostic is out of tolerance | the result, `diag["issues"]` (list), `diag["status"]`; a `NumericalWarning` if `warn=True` |
| status `"ok"` | all diagnostics within tolerance | the result |

Always present: `diag["err_indicator"]` = 20·eps·cond(closure) and `diag["n_requalified"]` (§3). Nothing is
clipped or corrected (no silent clipping). Before failure-policy study the diagnostics were only emitted as warnings, so the
decomposition, which solves with `warn=False`, had no way to see that a block was degraded; it can now read
`diag["status"]`.

## 2. Thresholds

The thresholds are a choice, made from the stress-benchmark data (12 320 solved blocks, 718 with a trusted oracle). Criteria
(*inference*): (a) no block produced by the decomposition raises an issue; (b) the stress-benchmark blocks with the largest
errors raise one; (c) few alarms on accurate blocks.

| issue | before the failure-policy study | failure-policy study | stress-benchmark blocks in warning (random / decomposition) | note |
|---|---|---|---|---|
| \|TH_up − TH_down\| > · scale | 10⁻⁵ | **10⁻⁷** | 24 / 0 | 10⁻⁵ was never reached in the stress benchmark, not even by the worst block (gap 2.4·10⁻⁷, \|ΔP\| = 1.2·10⁻⁷) |
| imaginary residue > | 10⁻⁹ | **10⁻⁶** | 40 / 0 | at 10⁻⁹: 473 blocks, of which the 19 in the oracle subset had median \|ΔP\| 5·10⁻¹¹; at 10⁻⁶ the 2 oracle-subset hits are the two least accurate blocks |
| \|mass − 1\| > | 10⁻⁸ | 10⁻⁸ | 11 / 0 | |
| probability < | −10⁻⁹ | −10⁻⁹ | 2 / 0 | |
| cond(closure) > | 10¹⁰ | 10¹⁰ | 8 / 0 | |

With these thresholds 64 of 9 994 random stress-benchmark blocks (0.64 %; an upper bound, the flow gap was not scaled in this
count) and none of the 2 326 decomposition blocks are in warning.

**With the repaired solver** (rerun of the diagnostic status, 2026-12-08): 4 of the 10 000 random blocks (0.04 %),
all for the imaginary residue, and none of the decomposition blocks are in warning. The counts in the table above
are those of the first run.

**What the diagnostics can and cannot tell.** On the trusted stress benchmark subset only one block has |ΔP| > 10⁻⁸; below
10⁻⁹ no diagnostic separates accurate from less accurate blocks (the errors are at the oracle's floor). The flow
gap and the imaginary residue both isolate the worst block without false alarms. The indicator
20·eps·cond(closure) bounded |mass − 1| on every stress benchmark block (median ratio 0.07) but does not bound the error on P
(ratio up to 3.5·10⁴). **Known limit**: an error of a few 10⁻⁸ on P can stay in status "ok". Stress block balance/1792 has
|ΔP| = 4.7·10⁻⁸ against the oracle and no issue (a kept drift of 2.2·10⁻⁷).

## 3. Requalification: the 6 refused blocks

In the stress benchmark, 6 of 10 000 random blocks were refused with "degenerate block": their only filling states had a drift
below the threshold, became Z, and Υ was left empty. The exact model is well defined. New rule (*inference*):
the threshold must not remove every filling (or every draining) state; if it would, the nearly balanced states
of that sign keep their exact drift (`diag["n_requalified"]`). The boundary classification used is exported
(`diag["S0"]`, `diag["SN"]`) and `pseudo.py` now reads it instead of recomputing the threshold.

| block | δ | N | \|ΔP\| vs oracle | status |
|---|---|---|---|---|
| balance/229 | −8.3·10⁻¹¹ | 0.21 | 2.8·10⁻¹⁶ | ok |
| balance/1323 | −1.7·10⁻¹⁴ | 403 | 3.3·10⁻¹⁶ | ok |
| balance/1333 | −1.0·10⁻¹¹ | 182 | 1.6·10⁻¹⁷ | ok |
| balance/1560 | −1.5·10⁻¹⁰ | 17 | 5.1·10⁻¹⁵ | ok |
| balance/1619 | −2.2·10⁻¹¹ | 11 | 1.3·10⁻¹⁵ | ok |
| balance/1911 | −2.3·10⁻¹² | 35 | 1.4·10⁻¹⁸ | ok |

All six are solved to the oracle's resolution. (Before the exact-deflation fix they were in warning, because the
unscaled closure system was ill-conditioned, §5.1.)
A block with no filling state even under exact
classification is still refused (test `test_truly_degenerate_block_is_still_refused`).

## 4. Per-state drift threshold

stress benchmark §4.5 found that no absolute threshold is best on blocks with different rate scales. Rules tested
([`run_failure_policy.py`](run_failure_policy.py)): absolute 10⁻⁶ and 10⁻⁸ (default); per state k·√eps·λ_ij·N (k = 0.1, 1, 10) and
k·√eps·λ_ij (k = 1, 10, 100), with λ_ij the total exit rate of joint state (i, j).

*Rationale (inference).* Keeping a drift d puts entries λ/d in Λ, so the rounding error grows like eps·λ/|d|;
treating it as Z costs about |d| (heuristics study). The crossover is at |d| ~ √(eps·λ·c), so a threshold that scales with λ
should follow it better than an absolute one.

**In-sample** (heuristics-study drift blocks: 4 blocks × 29 δ; stress-benchmark balance subset: 114 blocks with a trusted oracle). Results
first run, before the exact-deflation fix ([`results/SUMMARY.md`](results/SUMMARY.md) now holds the rerun):

| rule | heuristics study: max \|ΔP\| | heuristics study: max \|Δn̄\|/N | stress-benchmark balance: max \|ΔP\| | worst on P over both |
|---|---|---|---|---|
| absolute 10⁻⁸ (default) | 5.9·10⁻⁹ | 7.1·10⁻⁸ | 1.2·10⁻⁷ | 1.2·10⁻⁷ |
| absolute 10⁻⁶ | 1.2·10⁻⁷ | 4.2·10⁻⁶ | 1.8·10⁻⁸ | 1.2·10⁻⁷ |
| 1·√eps·λN | 5.9·10⁻⁹ | 1.9·10⁻⁸ | 1.4·10⁻⁵ | 1.4·10⁻⁵ |
| 10·√eps·λN | 3.2·10⁻⁹ | 6.5·10⁻⁸ | 1.3·10⁻³ | 1.3·10⁻³ |
| 1·√eps·λ | 5.3·10⁻⁸ | 1.0·10⁻⁷ | 6.1·10⁻⁹ | 5.3·10⁻⁸ |
| **10·√eps·λ** | **5.9·10⁻⁹** | **1.9·10⁻⁸** | **1.8·10⁻⁸** | **1.8·10⁻⁸** |
| 100·√eps·λ | 3.2·10⁻⁹ | 6.5·10⁻⁸ | 2.7·10⁻⁷ | 2.7·10⁻⁷ |

- The λN hypothesis of the stress benchmark is **rejected**: with N up to 10⁴ and λ up to 10² the threshold reaches ~15 and
  large drifts become Z (up to 1.3·10⁻³ on P).
- 10·√eps·λ (≈ 1.5·10⁻⁷·λ_ij) has the smallest worst case on both sets. It was chosen among 9 rules on these
  same data, hence the hold-out below.

**Hold-out** ([`holdout.py`](holdout.py), pre-registered in its docstring before running): 120 new balance
blocks (seeds 2000–2119), trusted oracle on 113, three rules only. Numbers before the exact-deflation fix; `results/HOLDOUT.md` now
holds the rerun with the repaired solver (§5.1).

| rule | max \|ΔP\| | p95 \|ΔP\| | max \|Δn̄\|/N | warnings |
|---|---|---|---|---|
| absolute 10⁻⁸ (default) | 1.3·10⁻⁷ | 1.7·10⁻⁹ | 2.9·10⁻¹⁰ | 0 |
| absolute 10⁻⁶ | 7.1·10⁻⁹ | 4.8·10⁻¹⁰ | 2.9·10⁻¹⁰ | 0 |
| 10·√eps·λ | 7.1·10⁻⁹ | 7.1·10⁻¹⁰ | 2.9·10⁻¹⁰ | 0 |

The selection holds out of sample: the per-state rule cuts the worst error on P by 18×. Absolute 10⁻⁶ is equally
good here but 60× worse on n̄/N on the heuristics-study blocks; the per-state rule is the only one that is good on all three
sets.

**Regression with the per-state rule** (set `bbsolver.DRIFT_RULE = "rate"`): validation suites 1–10 identical at
the printed precision; test suite of the decomposition project 301 passed, 1 xfailed (same as with the default).

**Caveats.** The factor 10 is fitted on balance-type blocks (one nearly balanced pair) and on the 4 heuristics-study blocks;
the hold-out is from the same family. λ_ij is the *interior* exit rate; the boundary rates ψ are not used.

## 5. Decision (2026-12-07): absolute default, per-state rule as an option

**Default**: `DRIFT_RULE = "absolute"`, `DRIFT_TOL = 1e-8` (× max(1, μ)). **Option**: `DRIFT_RULE = "rate"`, or
`solve_block(..., drift_tol=rate_drift_tol(lam_u, lam_d))` for a single call, or any array of Iu·Id absolute
thresholds.

Why the per-state rule exists (rationale, *inference* supported by §4):
- a nearly balanced state can be handled in two ways, and each has an error. Treated as Z, the buffer is
  frozen where it really moves at speed d: error ≈ c·|d| (model error, independent of the arithmetic).
  Kept with its drift, Λ gets entries λ/d: error ≈ eps·λ/|d| (rounding error);
- the two errors cross at |d| ~ √(eps·λ/c). The crossover depends on the transition rates λ of the state, so a
  threshold proportional to λ follows it on blocks of any rate scale, while an absolute threshold is right only
  for blocks whose rates are of order one (heuristics study) and off on stiff blocks (stress benchmark);
- 10·√eps·λ_ij had the smallest worst case among 9 rules, and kept it on a pre-registered hold-out.

Why it is not the default:
- the evidence covers balance-type blocks (one nearly balanced pair) and 4 hand-picked blocks; the factor 10 is
  fitted on them;
- the gain is on errors that are already far below any use of the results (worst |ΔP| 1.3·10⁻⁷ → 7.1·10⁻⁹);
- the absolute threshold is the simpler rule to state and to reproduce in another implementation, and it is the
  one under which every validation table of the decomposition project was produced (both rules give identical tables).

When to switch to `"rate"`: blocks with transition rates far from one (stiff machines, fast phase-type
chains) and nearly balanced capacities, where a relative error of 10⁻⁷ on P matters.

### 5.1 Update after the exact-deflation fix (2026-12-07): the measured advantage of `"rate"` is gone

exact-deflation fix (`../ablation/README.md` §4) repaired the zero eigenvalue of flow conservation, which a kept tiny drift
made inaccurate (error of order eps‖Λ‖). A large part of the default's error on stiff blocks was that defect, not the
kept-drift rounding error the per-state rule is designed to avoid. Rerun with the repaired solver:

| set | default `abs 1e-8` before → after | `rate 10·√eps·λ` after |
|---|---|---|
| pre-registered hold-out, worst \|ΔP\| (113 blocks) | 1.3·10⁻⁷ → **8.3·10⁻¹⁰** | 7.2·10⁻⁹ |
| stress-benchmark balance, worst \|ΔP\| (114 blocks) | 1.2·10⁻⁷ → **3.8·10⁻⁹** | 1.8·10⁻⁸ |
| heuristics-study blocks, worst \|ΔP\| (116 runs) | 5.9·10⁻⁹ → 4.1·10⁻⁹ | 3.9·10⁻⁹ |

The absolute default is now better than the per-state rule on the hold-out (by a factor 9) and on the stress-benchmark balance set,
and equal on the heuristics study. No experiment shows the per-state rule helping any more.

**Decision 2026-12-08: the option is removed from bbsolver** (`DRIFT_RULE`, `DRIFT_RATE_FACTOR` and
`rate_drift_tol` no longer exist). The crossover argument above remains a model of the two errors. The rules
compared here are still computed by `run_failure_policy.py` and `holdout.py`, which pass explicit per-state arrays to
`solve_block(drift_tol=...)`, so this study stays reproducible. §5 and the references to `DRIFT_RULE` above describe
the state before this decision.

## 6. Reproduce

```bash
python validation/bbsolver/failure_policy/build_oracle_cache.py   # oracle refs, ~6 min on 2 cores
python validation/bbsolver/failure_policy/run_failure_policy.py               # refused blocks + rules, seconds
python validation/bbsolver/failure_policy/holdout.py              # pre-registered hold-out, ~6 min
python -m pytest tests/test_failure_policy.py            # 13 tests
```

## 7. Draft text for the paper

> *Diagnostics and failure policy.* The solver raises an error only for inputs without a steady state as posed
> or for singular systems; otherwise it returns the solution with a status and the list of diagnostics outside
> tolerance (flow imbalance, probability mass, negative probabilities, imaginary residue, conditioning), and never
> clips a result. Thresholds were set on 12 320 benchmark blocks so that none of the blocks produced by the
> decomposition, and the least accurate random blocks, are flagged; with the final solver 4 of 10 000 random blocks are. The
> conditioning-based indicator 20·ε·cond of the (column-equilibrated) closure bounded the mass defect on
> all but 3 of 12 326 blocks, where the defect stayed below 1.1·10⁻¹². A rule keeps nearly balanced
> states with their exact drift when the threshold would leave no state that fills (or drains) the buffer; this
> solved, to 10⁻¹⁴, the six valid blocks that were rejected before. Nearly balanced states are treated as
> zero-drift below an absolute threshold of 10⁻⁸; with the zero eigenvalue of flow conservation deflated exactly,
> the worst production-rate error on 113 pre-registered hold-out blocks is 8.3·10⁻¹⁰. A per-joint-state
> threshold proportional to the exit rate of the state, suggested by the crossover between model and rounding
> error, gave no further gain (7.2·10⁻⁹).
