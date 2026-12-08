# Random stress benchmark of bbsolver

Status: 2026-12-07. Scope: bbsolver on 12 326 blocks, from random families designed to break it and
from the decomposition of every validation line of the decomposition project (`../README.md`), checked by its own diagnostics on all
blocks and against the deterministic oracle on a stratified subset. This document is the base
of the "robustness" section of a paper on bbsolver. Every statement is measured here (with the script that
produces it) or marked *inference*. All runs use the default drift threshold 10⁻⁸.

**Rerun after the exact-deflation fix (2026-12-08).** `results/` holds the rerun with the repaired solver (exact deflation of
the conservation zero, equilibrated closure; `../ablation/README.md` §4). Changes against the outcome
below:
- **Phase A.**
  - Clean blocks: 11 323 → 11 826 of 12 326.
  - Exceptions: 6 → 0.
  - Worst flow gap: 6.6·10⁻⁶ → 1.2·10⁻⁷.
  - Worst |mass − 1|: 1.7·10⁻⁶ → 1.9·10⁻¹⁰.
  - Most negative probability: −5.1·10⁻⁹ → −1.7·10⁻¹².
- **Phase B, balance family.**
  - Worst |ΔP|: 1.2·10⁻⁷ → 4.7·10⁻⁸, now on 116 instead of 114 trusted blocks.
  - The new worst case, block 1792, entered the trusted subset only in this run. Its kept drift is 2.2·10⁻⁷ with
    rates up to 125, so the kept-drift bound eps·λ/|δ| of the heuristics study is about 10⁻⁷. The old solver was 8·10⁻⁸ further off
    on it.
- **Decomposition blocks.** Unchanged (old and new differ by ≤ 5.6·10⁻¹⁴ on P).
- **Error indicator.** 20·eps·cond now uses the column-equilibrated closure. It bounds |mass − 1| on 12 323 of
  12 326 blocks; the 3 others (well-conditioned closures) stay below 1.1·10⁻¹².

Numbers in the text below are those of the first run.

**Outcome (first run).**
- The 2 326 blocks the decomposition actually solves are all clean; on the 179 with a trusted oracle
  |ΔP| ≤ 9.1·10⁻¹¹.
- On 718 random and decomposition blocks with a trusted oracle, |ΔP| has median ~10⁻¹², p95 ≤ 9·10⁻¹⁰
  and max 1.2·10⁻⁷, with no run above 10⁻⁶.
- 6 valid blocks were refused (drift threshold, §4.4); fixed in the failure-policy study (solved to |ΔP| ≤ 10⁻¹⁴).
- On very stiff random blocks the diagnostics flag a loss of digits; the mass defect stays below
  20·eps·cond(closure).
- The drift-threshold crossover of the heuristics study depends on the block: on stiff blocks 10⁻⁶ and 10⁻⁸ are equivalent
  overall (§4.5).

## 1. Question

literal-TG study and heuristics study used hand-picked families. A referee will ask how bbsolver behaves on blocks nobody chose, over
wide ranges of size, buffer length and rates, and on the blocks that the decomposition produces in practice.

## 2. Block families

[`families.py`](families.py): each block is a deterministic function of (family, seed).

| family | blocks | construction | purpose |
|---|---|---|---|
| dense | 4 000 | 2–12 states per machine; transition rates log-uniform over 6 decades (10⁻⁴…10²), random sparsity + a cycle (irreducible); processing rates log-uniform in [0.1, 10] with 30 % zero; N log-uniform in [0.1, 10⁴] | general stiffness, long buffers |
| balance | 2 000 | as dense, plus one pair with μd = μu(1 + δ), δ = ±10^U(−14, −2) or 0 | near-balanced capacities (heuristics study) |
| zheavy | 1 500 | processing rates from {0, 0.5, 1, 1.5}: many exact Z states | algebraic elimination of Z |
| erlang | 1 500 | Erlang up/down times, 1–10 phases each (S up to 361), MTTF 10^U(1, 4), MTTR 10^U(0, 2.5) | near-coincident eigenvalues |
| identical | 1 000 | Md = Mu | balanced machines, defective Λ (silent error of the literal method) |
| decomposition | 2 326 | every distinct block solved by the CG decomposition (serial and split/merge) on suites 4, 5, 6, 8, 9, 10 of the decomposition project, with explicit boundary rates ψ; stored in `results/decomp_blocks.npz`, loaded by [`decomp_blocks.py`](decomp_blocks.py); S = 6…165, N = 2…20 | what a decomposition actually solves |

The oracle was extended to accept explicit ψ (`fd_oracle.solve_fd(…, psi_u, psi_d)`); with the CG eq. 1 rates
passed explicitly it reproduces the default path exactly.

## 3. Method

[`run_stress.py`](run_stress.py).

**Phase A, all 12 326 blocks.** bbsolver with default settings. Flags (fixed before the run):
exception; flow gap |TH_up − TH_down| > 10⁻⁸·max(1, μ); |mass − 1| > 10⁻¹⁰; a probability or density below
−10⁻¹²; imaginary residue > 10⁻¹⁰; cond(closure) > 10¹² (warning level). Runtime per block.

**Phase B, stratified subset.** 120 random blocks per family and 200 decomposition blocks (seed 7): bbsolver
against the oracle (two Richardson steps on M0…8M0 cells, h0 = min(N/200, 0.2/max|Re z|), at most 8·10⁵
states). The oracle is *trusted* when its error estimate on P is below 10⁻⁸ and the measured order after one
Richardson step is within 0.5 of 2 (or the estimate is below 10⁻¹²). Levels n̄ and marginals π are compared
only when the oracle grid was not capped (§4.3). The balance blocks are also solved with drift_tol = 10⁻⁶ and
10⁻¹⁰.

## 4. Results

Full tables: [`results/SUMMARY.md`](results/SUMMARY.md); data: `results/bbsolver.csv`,
`results/oracle.csv`.

### 4.1 Phase A: diagnostics

| family | blocks | clean | exception | flow gap | mass | negative | imag | median / p95 time (ms) |
|---|---|---|---|---|---|---|---|---|
| dense | 4 000 | 3 665 | 0 | 0 | 11 | 10 | 329 | 6.5 / 78 |
| balance | 2 000 | 1 708 | 6 | 34 | 50 | 34 | 248 | 5.9 / 80 |
| zheavy | 1 500 | 1 359 | 0 | 0 | 2 | 0 | 141 | 5.4 / 47 |
| erlang | 1 500 | 1 475 | 0 | 0 | 0 | 0 | 25 | 42 / 370 |
| identical | 1 000 | 790 | 0 | 0 | 6 | 0 | 208 | 5.0 / 81 |
| **decomposition** | **2 326** | **2 326** | 0 | 0 | 0 | 0 | 0 | 2.2 / 10 |

(A block can carry several flags; no block exceeded cond(closure) = 10¹².)

Over all solved blocks: |TH_up − TH_down| median 3·10⁻¹⁵, max 6.6·10⁻⁶; |mass − 1| median 2·10⁻¹⁵, max
1.7·10⁻⁶; most negative probability −5.1·10⁻⁹; cond(closure) median 160, max 2.9·10¹¹. The growth exponent
z⁺N that the literal method would have to evaluate has median 1.8·10³ and max 5·10¹³ (literal-TG study: the literal method
fails from z⁺N ≈ 36).

**Where the flags come from: stiffness.** The flagged fraction grows with the fastest mode max|Re z(Λ)|:

| max\|Re z(Λ)\| | blocks | imaginary residue > 10⁻¹⁰ | mass or negative flag |
|---|---|---|---|
| < 10 | 3 866 | 0.8 % | 0 % |
| 10 – 10² | 574 | 5.4 % | 0 % |
| 10² – 10³ | 3 680 | 8.4 % | 0.2 % |
| 10³ – 10⁴ | 2 733 | 12.5 % | 0.7 % |
| > 10⁴ | 1 467 | 16.4 % | 5.5 % |

Stiffness comes from fast transition rates (up to 10² here) divided by small drifts. The mass defect is
predicted by the conditioning of the closure system that bbsolver already reports: over the 750 blocks with
|mass − 1| > 10⁻¹², |mass − 1| / (eps·cond) has median 0.07, p95 0.46, max 20. *Inference*: this gives an
a-posteriori error indicator, |mass − 1| ≲ 20·eps·cond(closure), to be used by the failure policy (failure-policy study). It does
not bound the error on P: |ΔP| / (eps·cond) reaches 3.5·10⁴ on the trusted subset.

### 4.2 Phase B: bbsolver vs the oracle

![errors](results/errors.png)

| family | picked | oracle trusted | median \|ΔP\| | p95 | max \|ΔP\| | grids not capped | max \|Δn̄\|/N | max \|Δπ\| |
|---|---|---|---|---|---|---|---|---|
| dense | 120 | 117 | 1.7·10⁻¹³ | 5.8·10⁻¹¹ | 1.8·10⁻⁹ | 19 | 2.8·10⁻¹⁰ | 2.1·10⁻⁹ |
| balance | 120 | 114 | 1.4·10⁻¹² | 5.7·10⁻¹⁰ | 1.2·10⁻⁷ | 15 | 1.7·10⁻¹¹ | 7.6·10⁻¹⁰ |
| zheavy | 120 | 113 | 2.0·10⁻¹³ | 3.1·10⁻¹¹ | 1.2·10⁻¹⁰ | 28 | 2.9·10⁻⁹ | 7.4·10⁻⁹ |
| erlang | 120 | 115 | 2.3·10⁻¹⁴ | 2.2·10⁻¹¹ | 1.3·10⁻¹⁰ | 67 | 2.0·10⁻⁹ | 9.7·10⁻⁸ |
| identical | 120 | 80 | 3.3·10⁻¹² | 8.8·10⁻¹⁰ | 3.8·10⁻⁹ | 23 | 3.6·10⁻¹⁰ | 8.0·10⁻¹⁰ |
| decomposition | 200 | 179 | 2.6·10⁻¹² | 2.4·10⁻¹¹ | 9.1·10⁻¹¹ | 177 | 5.0·10⁻⁹ | 6.7·10⁻⁹ |

- No trusted block has |ΔP| > 10⁻⁶. The 94 blocks without a trusted oracle are stiff blocks that the
  oracle cannot resolve within its state cap; they are covered by phase A only. A part of the *identical*
  family is among them (40 of 120).
- **The flags are informative.** On trusted blocks flagged in phase A, |ΔP| has median 9·10⁻¹² and max
  1.2·10⁻⁷; on clean blocks median 4·10⁻¹³ and max 3.9·10⁻⁹.
- The not-capped subset, used for n̄ and π, is biased towards short buffers (all decomposition blocks, few
  dense blocks).

### 4.3 Caution: the oracle on long buffers

With N of thousands and the state cap, the oracle cells are several units wide. Its Richardson estimate on P
is then at round-off (P converges fast), but n̄ and the marginals are not resolved: up to 2.3·10⁻⁵ on n̄/N and
0.15 on a marginal against bbsolver. Refining the oracle on two such blocks (dense 1182, 3876) reduces the
difference with every refinement: n̄/N 4.7, 2.4, 1.1·10⁻⁹ and 6.4, 3.4·10⁻⁶; marginal 0.15, 0.12, 0.08. A
finer grid did not fit in memory. *Inference*: the difference belongs to the oracle (same pattern as literal-TG study §4.6).
Hence §4.2 compares n̄ and π only on non-capped grids.

### 4.4 Six valid blocks refused

All 6 exceptions are `BBsolverError: degenerate block`, in the balance family. In each, the only states that
fill the buffer have a drift below the threshold; treated as Z, they leave Υ empty and bbsolver refuses the
block ("the buffer can never fill"). The exact model is well defined (the buffer fills at speed ~δ), so these
are refusals of valid inputs: 6 of 12 326. The message is explicit, nothing is returned silently.
**Fixed in the failure-policy study** (`validation/bbsolver/failure_policy`): a state is not reclassified as Z when that would empty Υ or
Δ; the six blocks are now solved to |ΔP| ≤ 10⁻¹⁴ against the oracle.

### 4.5 The drift threshold on random stiff blocks (heuristics follow-up)

| drift_tol | trusted balance blocks | max \|ΔP\| | p95 \|Δn̄\|/N |
|---|---|---|---|
| 10⁻⁶ (former default) | 113 | 1.8·10⁻⁸ | 4.3·10⁻⁷ |
| 10⁻⁸ (default) | 114 | 1.2·10⁻⁷ | 4.3·10⁻⁷ |
| 10⁻¹⁰ | 114 | 1.1·10⁻⁵ | 7.7·10⁻⁷ |

Block by block, 10⁻⁸ is better than 10⁻⁶ in 6 blocks, worse in 9, equal in 98. The largest differences are at
δ between 10⁻⁷ and 5·10⁻⁶: on stiff blocks the kept-drift error is about 200 times larger than on the heuristics study
blocks, which moves the crossover up (e.g. δ = 8·10⁻⁸: 5.8·10⁻⁷ kept vs 1.3·10⁻¹⁰ as Z). 10⁻¹⁰ is clearly
worse. **Conclusion**: no absolute threshold is optimal across blocks with different rate scales; 10⁻⁶ and
10⁻⁸ are equivalent overall on this family (both ≤ 1.2·10⁻⁷ on P), while 10⁻⁸ is much better on the moderate
blocks of the heuristics study. *Inference* at the time: the natural scale of a drift is λN, suggesting |d_ij| ≤ √eps·λ_ij·N. The failure-policy study tested it
and rejected it (errors up to 1.3·10⁻³ on long buffers); the per-state rule 10·√eps·λ_ij (without N) is the one
that holds in-sample and on a hold-out (`../failure_policy/README.md`).

### 4.6 Runtime

![runtime](results/runtime.png)

Median 2–6 ms for S ≤ 144 (42 ms for the Erlang family, S up to 361); maximum 1 s at S = 361. Growth is
roughly cubic beyond S ≈ 50 (*inference*: dense Schur and solves). The dependence on N is not separated
here. The decomposition blocks take 2.2 ms median.

## 5. What this shows, and what it does not

Shows:
- every block the CG decomposition produced on the validation lines (2 326) is solved cleanly, and on the
  179 checked against the oracle to |ΔP| ≤ 10⁻¹⁰;
- on random blocks over 6 decades of rates, N from 0.1 to 10⁴ and up to 361 joint states, bbsolver never
  produced |ΔP| > 10⁻⁶ where the oracle could judge, and its diagnostics flag the blocks where digits are lost;
- the conditioning of the closure system predicts the mass defect within a factor 20.

Does not show:
- accuracy on the 94 stiff blocks the oracle could not resolve (diagnostics only);
- a per-state drift threshold (hypothesis of §4.5);
- the 6 refusals were fixed afterwards (failure-policy study).

## 6. Reproduce

```bash
python validation/bbsolver/stress/run_stress.py A B              # phase A ~6 min, phase B ~45 min on 2 cores
python validation/bbsolver/stress/summarize_stress.py            # tables and figures
python -m pytest tests/test_stress.py               # 8 tests, a few seconds
```

## 7. Draft text for the paper

> *Robustness.* We solved 12 326 blocks: 10 000 random blocks in five families designed to stress the
> method (transition rates over six decades, buffers from 0.1 to 10⁴, up to 361 joint states, nearly balanced
> and identical machines, Erlang phases) and the 2 326 distinct blocks produced by the decomposition of all
> validation lines. All decomposition blocks were solved without any diagnostic flag. On a stratified subset
> of 718 blocks with a converged deterministic reference, the error on the production rate had median 10⁻¹²
> and never exceeded 1.2·10⁻⁷ (Fig. B). Flags were raised only on stiff random blocks (fast transitions with
> small drifts); there the probability-mass defect stayed below 20·ε·cond of the closure system, which the
> solver reports, and the flagged blocks were the less accurate ones. Six valid blocks were rejected with an
> explicit message because the drift threshold removed all states that fill the buffer.

## 8. Follow-up

- Failure policy, using cond(closure) as error indicator and fixing the 6 refusals (§4.4): `../failure_policy`.
- Per-state drift threshold |d| ≤ √eps·λ·N (§4.5): tested in `../failure_policy` §4, not adopted.
- Ablation: `../ablation`.
- Scalability study (runtime vs S and N): not done yet.

## References

- Tan, B., Gershwin, S. B. (2007). ORC-381-07, MIT Operations Research Center (TG).
- Deterministic reference: `../fd_oracle/README.md` (oracle study); literal TG: `../naive_tg/README.md`
  (literal-TG study); heuristics: `../drift_tau/README.md` (heuristics study).
