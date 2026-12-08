# Failure policy of bbsolver

Status: 2026-12-08. Scope: what bbsolver does when a block is invalid, degenerate or numerically degraded,
with thresholds derived from the stress benchmark, the rule that solves 6 valid blocks with only tiny drifts, and a
test of a per-state drift threshold. This document is the base of the "diagnostics and failure policy"
section of a paper on bbsolver. Every statement is measured here (with the script that produces it) or
marked *inference*.

All numbers are those of the current solver (stored in `results/`).

**Outcome.**
- The policy is explicit: raise / status "warning" with a list of issues / status "ok", plus an error indicator.
- On the 12 326 stress blocks, 4 random blocks (0.04 % of the random ones) and no decomposition block are in
  warning.
- "ok" is not a certificate: the least accurate block checked (|ΔP| = 4.7·10⁻⁸) is "ok".
- 6 blocks whose only filling states have a drift below the threshold are solved, to |ΔP| ≤ 10⁻¹⁴.
- A drift threshold proportional to the exit rate of each state gives no gain on P over the absolute 10⁻⁸ and is
  not offered by the solver.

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

The thresholds are a choice. They were set on the stress benchmark with an earlier version of the solver, so that no
block produced by the decomposition raises an issue and few accurate blocks do (*inference*). Counts with the
current solver, on the 10 000 random blocks and the 2 326 decomposition blocks:

| issue | threshold | blocks in warning (random / decomposition) | note |
|---|---|---|---|
| \|TH_up − TH_down\| > · scale | 10⁻⁷ | 0 / 0 | largest gap on the benchmark 1.2·10⁻⁷ (unscaled) |
| imaginary residue > | 10⁻⁶ | 4 / 0 | at 10⁻⁹ it would be 180 blocks; the 7 of them with a trusted oracle have \|ΔP\| ≤ 1.5·10⁻¹⁰ |
| \|mass − 1\| > | 10⁻⁸ | 0 / 0 | |
| probability < | −10⁻⁹ | 0 / 0 | |
| cond(closure) > | 10¹⁰ | 0 / 0 | |

**What the diagnostics can and cannot tell.** On the trusted stress subset only one block has |ΔP| > 10⁻⁸
(balance 1792, 4.7·10⁻⁸, a kept drift of 2.2·10⁻⁷), and it raises no issue. Below that level no diagnostic separates
accurate from less accurate blocks. The indicator 20·eps·cond(closure) bounds |mass − 1| on all but 3 of the 12 326
blocks (defect there below 1.2·10⁻¹²) but does not bound the error on P (ratio up to 6·10⁴).

## 3. Requalification: blocks with only tiny drifts

In 6 of the 10 000 random stress blocks the only filling states have a drift below the threshold: as Z states they
would leave Υ empty and the block would be refused as degenerate, although the exact model is well defined. Rule (*inference*):
the threshold must not remove every filling (or every draining) state; if it would, the nearly balanced states
of that sign keep their exact drift (`diag["n_requalified"]`). The boundary classification used is exported
(`diag["S0"]`, `diag["SN"]`) and `pseudo.py` reads it instead of recomputing the threshold.

| block | δ | N | \|ΔP\| vs oracle | status |
|---|---|---|---|---|
| balance/229 | −8.3·10⁻¹¹ | 0.21 | 2.8·10⁻¹⁶ | ok |
| balance/1323 | −1.7·10⁻¹⁴ | 403 | 3.3·10⁻¹⁶ | ok |
| balance/1333 | −1.0·10⁻¹¹ | 182 | 1.6·10⁻¹⁷ | ok |
| balance/1560 | −1.5·10⁻¹⁰ | 17 | 5.1·10⁻¹⁵ | ok |
| balance/1619 | −2.2·10⁻¹¹ | 11 | 1.3·10⁻¹⁵ | ok |
| balance/1911 | −2.3·10⁻¹² | 35 | 1.4·10⁻¹⁸ | ok |

All six are solved to the oracle's resolution.
A block with no filling state even under exact
classification is still refused (test `test_truly_degenerate_block_is_still_refused`).

## 4. Per-state drift threshold

The stress benchmark (§4.5) shows that no absolute threshold is best on blocks with different rate scales. Rules
tested ([`run_failure_policy.py`](run_failure_policy.py)): absolute 10⁻⁶ and 10⁻⁸ (default); per state
k·√eps·λ_ij·N (k = 0.1, 1, 10) and k·√eps·λ_ij (k = 1, 10, 100), with λ_ij the total exit rate of joint state (i, j).

*Rationale (inference).* Keeping a drift d puts entries λ/d in Λ, so the rounding error grows like eps·λ/|d|;
treating it as Z costs about |d| (heuristics study). The crossover is at |d| ~ √(eps·λ·c), so a threshold that
scales with λ should follow it better than an absolute one.

**In-sample** (heuristics-study drift blocks: 4 blocks × 29 δ; stress-benchmark balance blocks: 114 with a trusted
oracle; [`results/SUMMARY.md`](results/SUMMARY.md)):

| rule | heuristics study: max \|ΔP\| | heuristics study: max \|Δn̄\|/N | stress balance: max \|ΔP\| | worst on P over both |
|---|---|---|---|---|
| **absolute 10⁻⁸ (default)** | **4.1·10⁻⁹** | **4.2·10⁻⁸** | **3.8·10⁻⁹** | **4.1·10⁻⁹** |
| absolute 10⁻⁶ | 1.2·10⁻⁷ | 4.2·10⁻⁶ | 1.8·10⁻⁸ | 1.2·10⁻⁷ |
| 1·√eps·λN | 3.9·10⁻⁹ | 1.1·10⁻⁸ | 1.4·10⁻⁵ | 1.4·10⁻⁵ |
| 10·√eps·λN | 3.2·10⁻⁹ | 6.5·10⁻⁸ | 1.3·10⁻³ | 1.3·10⁻³ |
| 1·√eps·λ | 3.1·10⁻⁸ | 3.1·10⁻⁷ | 3.8·10⁻⁹ | 3.1·10⁻⁸ |
| 10·√eps·λ | 3.9·10⁻⁹ | 1.1·10⁻⁸ | 1.8·10⁻⁸ | 1.8·10⁻⁸ |
| 100·√eps·λ | 3.2·10⁻⁹ | 6.5·10⁻⁸ | 2.7·10⁻⁷ | 2.7·10⁻⁷ |

- Rules with a factor N are **rejected**: with N up to 10⁴ and λ up to 10² the threshold reaches ~15 and large
  drifts become Z (up to 1.3·10⁻³ on P).

**Hold-out** ([`holdout.py`](holdout.py), three rules, listed in its docstring before the first run): 120 new balance
blocks (seeds 2000–2119), trusted oracle on 113 ([`results/HOLDOUT.md`](results/HOLDOUT.md)):

| rule | max \|ΔP\| | p95 \|ΔP\| | max \|Δn̄\|/N | warnings |
|---|---|---|---|---|
| **absolute 10⁻⁸ (default)** | **8.3·10⁻¹⁰** | 2.0·10⁻¹⁰ | 2.9·10⁻¹⁰ | 0 |
| absolute 10⁻⁶ | 7.2·10⁻⁹ | 3.1·10⁻¹⁰ | 2.9·10⁻¹⁰ | 0 |
| 10·√eps·λ | 7.2·10⁻⁹ | 3.4·10⁻¹⁰ | 2.9·10⁻¹⁰ | 0 |

## 5. Decision (2026-12-08): absolute threshold only

`DRIFT_TOL = 1e-8` (× max(1, μ)). On P the absolute threshold has the smallest worst case on every set above. The
per-state rule 10·√eps·λ_ij is better only on n̄/N of the heuristics-study blocks (1.1·10⁻⁸ against 4.2·10⁻⁸), a
difference of no practical use, and the absolute threshold is simpler to state and to reproduce. The solver
therefore has no per-state option. Any array of Iu·Id absolute thresholds can still be passed as
`solve_block(drift_tol=...)`, which is how `run_failure_policy.py` and `holdout.py` test the rules.

An earlier version of this study, made before the zero eigenvalue of flow conservation was deflated exactly
(`../ablation/README.md` §4), favoured the per-state rule: most of the default's error on stiff blocks was that
defect. Its numbers are in the git history.

## 6. Reproduce

```bash
python validation/bbsolver/failure_policy/build_oracle_cache.py   # oracle refs, ~6 min on 2 cores
python validation/bbsolver/failure_policy/run_failure_policy.py               # tiny-drift blocks + rules, seconds
python validation/bbsolver/failure_policy/holdout.py              # pre-registered hold-out, ~6 min
python -m pytest tests/test_failure_policy.py            # 13 tests
```

## 7. Draft text for the paper

> *Diagnostics and failure policy.* The solver raises an error only for inputs without a steady state as posed
> or for singular systems; otherwise it returns the solution with a status and the list of diagnostics outside
> tolerance (flow imbalance, probability mass, negative probabilities, imaginary residue, conditioning), and never
> clips a result. On 12 326 benchmark blocks none of those produced by the decomposition and 4 of the 10 000 random
> ones are flagged; a block without flags is not certified, and the least accurate one checked (4.7·10⁻⁸ on the
> production rate) had none. The
> conditioning-based indicator 20·ε·cond of the (column-equilibrated) closure bounded the mass defect on
> all but 3 of 12 326 blocks, where the defect stayed below 1.2·10⁻¹². A rule keeps nearly balanced
> states with their exact drift when the threshold would leave no state that fills (or drains) the buffer; this
> solved, to 10⁻¹⁴, six valid blocks that the threshold alone would reject. Nearly balanced states are treated as
> zero-drift below an absolute threshold of 10⁻⁸; with the zero eigenvalue of flow conservation deflated exactly,
> the worst production-rate error on 113 pre-registered hold-out blocks is 8.3·10⁻¹⁰. A per-joint-state
> threshold proportional to the exit rate of the state, suggested by the crossover between model and rounding
> error, gave no further gain (7.2·10⁻⁹).
