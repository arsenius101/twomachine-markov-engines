# Sensitivity of bbsolver's two heuristics: drift threshold and spectral cut

Status: 2026-12-07. Scope: the two choices of bbsolver that are not in Tan & Gershwin (TG,
ORC-381-07) and are not forced by the mathematics: the drift threshold that turns nearly balanced
states into zero-drift (Z) states, and the spectral cut τ of the dichotomic form. Both are measured
against the deterministic oracle (`../fd_oracle`). This document is the base of the "heuristics and their
cost" section of a paper on bbsolver. Every statement is measured here (with the script that produces
it) or marked *inference*.

**Rerun after the exact-deflation fix (2026-12-08).** `results/` holds the rerun with the repaired solver
(`../ablation/README.md` §4).
- At the default threshold 10⁻⁸ the worst error moved from 5.9·10⁻⁹ to 4.1·10⁻⁹ on P and from 7.1·10⁻⁸ to
  4.2·10⁻⁸ on n̄/N.
- 10⁻⁸ remains the minimax choice: 10⁻⁹ gives 4.1·10⁻⁹ and 4.5·10⁻⁸.
- The τ study leads to the same conclusion. Its table, bullets and draft text (§4, §7) give the rerun values.

Apart from §4 and §7, numbers in the text below are those of the first run.

**Outcome.** The default drift threshold was changed from 10⁻⁶ to 10⁻⁸ (≈ √eps): the worst error over
the test blocks drops from 4.2·10⁻⁶ to 7.1·10⁻⁸ on n̄/N and from 1.2·10⁻⁷ to 5.9·10⁻⁹ on P. No validation
result of the decomposition project changed at the printed precision. The τ rule is kept: inside it the choice of τ
changes P by at most 1·10⁻¹³, and it prevents the two failures a badly placed cut causes.

## 1. The two heuristics

**Drift threshold** (`bbsolver.DRIFT_TOL`, *inference* introduced in v5). A joint state with
|μu_i − μd_j| ≤ DRIFT_TOL · max(1, μ) is put in Z: its density is eliminated algebraically (TG eq. 9) and
it may hold mass at both boundaries. TG classify by exact equality. Two errors compete:

- *Z treatment of a small drift δ* (model change): the buffer is taken as constant where it actually moves
  at speed δ;
- *Υ/Δ treatment of a small drift* (rounding): Λ = diag(1/d)(…) gets entries of order λ/δ, so the small
  eigenvalues of Λ, including the zero mode of flow conservation, carry an absolute error of order
  eps·‖Λ‖ ≈ eps·λ/δ.

The first grows with δ, the second with 1/δ; *inference*: the worst case is minimised where they cross,
near δ ≈ √eps ≈ 1.5·10⁻⁸ if the two constants are of order one. §3 measures it.

**Spectral cut τ** (*inference*, v4). The ordered Schur form of Λ is split at Re z = τ: modes with
Re z ≤ τ are anchored at x = 0, the others at x = N, so no exponential larger than e^{τN} is evaluated.
τ is the one of 50 candidates in [0.25/N, 2/N] that is farthest from every Re z. The block-diagonalising
Sylvester equation is well conditioned only if no pair of eigenvalues straddles τ closely.

## 2. Experiments

[`run_drift_tau.py`](run_drift_tau.py), reference = oracle (`validation/bbsolver/fd_oracle`, two Richardson steps; cached in
`results/oracle_cache.pkl`, so the bbsolver variants can be re-run in seconds).

| study | blocks | varied |
|---|---|---|
| drift | TG example (N = 17), two-state machines (N = 10), three-state block whose *partial* rates 0.6 / 0.6(1 − δ) are nearly balanced (N = 8), Erlang 3×3 phases (N = 10) | δ = ±10⁻¹ … ±10⁻¹⁴ and 0 (29 values); DRIFT_TOL ∈ {10⁻⁴, 10⁻⁵, 10⁻⁶, 10⁻⁷, 10⁻⁸, 10⁻⁹, 10⁻¹⁰, 10⁻¹², 0} |
| τ | the 110 blocks of the literal-TG N and size sweeps (N = 1 … 10⁴, S = 4 … 400) | 9 candidate sets (§4) |

1044 + 990 bbsolver runs. To make τ selectable, `solve_block` got an optional argument `tau_candidates`
(default = the existing rule; the 36 bbsolver tests are unchanged).

## 3. Drift threshold

![drift](results/drift.png)

|Δn̄|/N versus |δ| (worse of ±δ) for five thresholds. Two branches are visible in every block:

- left of the threshold (Z treatment): error ≈ c·|δ|, with c ≈ 4.2 for the TG, two-state and Erlang blocks
  (dotted line) and c ≈ 0.08 for the three-state block, where the nearly balanced state is a partial-rate
  state with small probability;
- right of the threshold (drift kept): error decreasing with |δ|, from 0.3–24 % at |δ| = 10⁻¹⁴ to the oracle's
  floor (10⁻¹²–10⁻⁹) for |δ| ≳ 10⁻⁷.

![minimax](results/minimax.png)

Worst error over the 4 blocks × 29 values of δ (from [`results/SUMMARY.md`](results/SUMMARY.md)):

| DRIFT_TOL | max \|ΔP\| | max \|Δn̄\|/N | max \|Δπ\| | max cond(closure) |
|---|---|---|---|---|
| 10⁻⁴ | 3.2·10⁻⁵ | 6.5·10⁻⁴ | 4.7·10⁻⁶ | 6.7·10³ |
| 10⁻⁵ | 3.2·10⁻⁶ | 6.5·10⁻⁵ | 4.7·10⁻⁷ | 6.7·10⁴ |
| **10⁻⁶ (former default)** | 1.2·10⁻⁷ | 4.2·10⁻⁶ | 3.7·10⁻⁸ | 5.7·10⁶ |
| 10⁻⁷ | 3.2·10⁻⁸ | 6.5·10⁻⁷ | 4.7·10⁻⁹ | 6.7·10⁶ |
| **10⁻⁸ (new default)** | **5.9·10⁻⁹** | **7.1·10⁻⁸** | 1.7·10⁻⁸ | 5.7·10⁸ |
| 10⁻⁹ | 2.7·10⁻⁸ | 7.1·10⁻⁸ | 1.9·10⁻⁸ | 6.7·10⁹ |
| 10⁻¹⁰ | 1.0·10⁻⁶ | 1.9·10⁻⁶ | 5.7·10⁻⁷ | 6.7·10¹⁰ |
| 10⁻¹² | 1.1·10⁻⁵ | 2.6·10⁻⁵ | 1.1·10⁻⁵ | 6.7·10¹² |
| 0 (TG: exact classification) | 0.26 | 0.24 | 0.096 | 6.8·10¹⁴ |

- The minimum is flat between 10⁻⁹ and 10⁻⁸ on n̄/N; 10⁻⁸ is best on P. Choice: **10⁻⁸**.
- No threshold at all (TG's exact classification) gives errors up to 24 % at |δ| = 10⁻¹⁴: a threshold is
  necessary, not a convenience. No run raised an exception: the failure is silent unless the diagnostics
  are read (cond(closure) up to 7·10¹⁴).
- Which sign of δ fails at zero threshold depends on the block (two-state: δ = −10⁻¹⁴; TG: +10⁻¹⁴).

**The flow gap measures the Z-treatment error.** bbsolver's docstring claimed that the model error of the
threshold is measured by |TH_up − TH_down|. Over the 142 quasi-Z runs whose error is above the oracle's floor
(10⁻⁹): |ΔP| ≤ 0.39·gap and |Δn̄|/N = (2.4 … 8.7)·gap. The claim holds as an order-of-magnitude estimate,
and as a bound on P; these factors are now in the docstring.

**Regression.** With DRIFT_TOL = 10⁻⁸ every validation table of the decomposition project (suites 1–10, see `../README.md`: TG blocks, serial
CG/Levantesi, Erlang lines, split/merge cases of the thesis, random trees, multi-material) is identical at
the printed precision (5 significant digits). *Inference*: the decomposition creates remote states whose
μ is copied from the causing state, so their drifts are exactly 0 or large; no pseudo-machine state lies in
(10⁻⁸, 10⁻⁶]. `pseudo.py` imports the same constant, so the boundary classification stays consistent. The
full test suite passes (the test of quasi-Z reporting was moved from δ = 10⁻⁷ to 10⁻⁹).

**Caveat.** The constants of both branches depend on the block (c ≈ 0.08 … 4.2 on the left; the right
branch scales with λ and with the conditioning of the boundary equations). Four blocks show the crossover
at 10⁻⁹ … 10⁻⁸; the random set of the stress benchmark should confirm that no block family moves it by orders of
magnitude. A threshold relative to the transition rates (λ) instead of the processing rates (μ) was not
tried.

## 4. Spectral cut τ

| τ candidates | runs | exceptions | max ΔP vs oracle | max Δn̄/N | max cond(W) | max \|P − P_default\| |
|---|---|---|---|---|---|---|
| default: 50 in [0.25, 2]/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 1.4·10² | 0 |
| 5 in [0.25, 2]/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 1.4·10² | 6.7·10⁻¹⁶ |
| 500 in [0.25, 2]/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 1.4·10² | 1.4·10⁻¹⁶ |
| 50 in [0.05, 0.5]/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 1.4·10² | 1.1·10⁻¹⁴ |
| 50 in [1, 10]/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 1.4·10² | 1.0·10⁻¹³ |
| fixed τ = 1/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 1.4·10² | 2.0·10⁻¹⁵ |
| fixed τ = 0 | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 2.2·10³ | 1.1·10⁻¹⁴ |
| τ on the eigenvalue nearest 1/N | 110 | 0 | 7.5·10⁻¹⁰ | 1.1·10⁻⁸ | 3.2·10³ | 1.1·10⁻¹⁴ |
| τ between the two closest eigenvalues (adversarial) | 110 | 10 | 0.91 | 1.3 | 2.0·10²² | 0.91 |

- Any reasonable choice gives the same result to 1·10⁻¹³. Even a cut exactly on an eigenvalue is harmless:
  the eigenvalue simply falls on one side.
- The adversarial cut (halfway between the two closest real parts) fails in 29 of 110 blocks (10 exceptions,
  19 results off by more than 10⁻⁶). Two mechanisms are visible, both excluded by the default rule:
  1. *growing mode on the wrong side*: when the closest pair lies at Re z > 0 far above 2/N, a growing mode is
     anchored at x = 0 and e^{zN} reappears (three-state block from N ≈ 56, TG example with μu = 0.9 or 1.2 from
     N of a few hundred: |ΔP| up to 0.91). The interval [0.25/N, 2/N] bounds every evaluated exponential by e²
     (*inference*: any interval of width O(1/N) would do, as the variants show);
  2. *ill-conditioned Sylvester equation*: Erlang blocks with many phases have nearly coincident eigenvalues;
     a cut between them gives cond(W) up to 2·10²² and |ΔP| = 0.41 (k = 10). Maximising the distance to the
     spectrum keeps cond(W) ≤ 140 on all 110 blocks.

## 5. What this shows, and what it does not

Shows:
- the drift threshold is necessary (TG's exact classification loses up to 24 %), its cost has two branches
  that cross near √eps, and the former default sat on the wrong side of the crossover by two decades;
- with 10⁻⁸ the threshold contributes at most 7·10⁻⁸ on n̄/N on these blocks, and the flow gap estimates it;
- the τ rule matters only through its two constraints (interval O(1/N), distance from the spectrum); inside
  them τ is irrelevant.

Does not show:
- that the crossover stays near √eps for every block family (stress benchmark);
- a proof of the error constants (*inference* from measurements on 4 + 110 blocks).

## 6. Reproduce

```bash
python validation/bbsolver/drift_tau/run_drift_tau.py              # both studies; ~6 min the first time (oracle), seconds after
python validation/bbsolver/drift_tau/summarize_drift_tau.py        # figures and SUMMARY.md
python -m pytest tests/test_drift_tau.py           # 9 tests, ~8 s
```

## 7. Draft text for the paper

> *Heuristics.* Two choices of the solver are not dictated by the method. First, joint states whose drift
> |μu − μd| does not exceed a threshold are treated as zero-drift states. Without a threshold, as in the exact
> classification of Tan and Gershwin, a drift δ puts entries of order λ/δ in Λ and the error grows as ε/|δ|:
> on our test blocks it reached 24 % of the buffer size for |δ| = 10⁻¹⁴. Treating the state as zero-drift
> instead costs about 4|δ| on the normalised mean level. The two errors cross near δ ≈ √ε; with a threshold of
> 10⁻⁸ the worst error over four blocks and 29 values of δ is 7·10⁻⁸ on n̄/N and 6·10⁻⁹ on the production rate,
> 60 and 20 times smaller than with 10⁻⁶ (Fig. A). The residual flow imbalance |TH_up − TH_down| estimates this
> error (|ΔP| ≤ 0.4 times the imbalance). Second, the spectral cut τ that separates the modes anchored at the two
> boundaries is chosen in [0.25/N, 2/N], as far as possible from the spectrum of Λ. On 110 blocks every
> admissible choice gives the same result to 1·10⁻¹³; a cut placed between the two closest eigenvalues instead
> failed in 29 cases, either by leaving a growing mode anchored at x = 0 or through an ill-conditioned
> Sylvester equation (cond(W) up to 2·10²²), which are precisely the two situations the rule excludes.

## 8. Follow-up

- Crossover on block families with rates over several decades: stress benchmark (`../stress`, §4.5).
- Ablation (single anchor vs dichotomic, eig vs Schur, inverse vs Van Loan, square solve vs least squares):
  `../ablation`.
- A threshold relative to the transition rates λ: tested in the failure-policy study (`../failure_policy`, §4),
  not adopted.

## References

- Tan, B., Gershwin, S. B. (2007). ORC-381-07, MIT Operations Research Center (TG).
- Deterministic reference: `../fd_oracle/README.md` (oracle study); literal TG transcription:
  `../naive_tg/README.md` (literal-TG study).
