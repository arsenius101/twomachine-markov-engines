# Random stress benchmark of bbsolver

Status: 2026-12-08. Scope: bbsolver on 12 326 blocks, from random families designed to break it and
from the decomposition of every validation line of the decomposition project (`../README.md`), checked by its own diagnostics on all
blocks and against the deterministic oracle on a stratified subset. This document is the base
of the "robustness" section of a paper on bbsolver. Every statement is measured here (with the script that
produces it) or marked *inference*. All runs use the default drift threshold 10⁻⁸.

All numbers are those of the current solver (stored in `results/`).

**Outcome.**
- No block is refused. 11 826 of 12 326 raise no benchmark flag; 499 of the other 500 carry a small imaginary residue.
- The 2 326 blocks the decomposition actually solves raise no flag; on the 179 with a trusted oracle
  |ΔP| ≤ 9.1·10⁻¹¹.
- On 720 random and decomposition blocks with a trusted oracle, |ΔP| has median 2·10⁻¹³, p95 ≤ 9·10⁻¹⁰ in every
  family and max 4.7·10⁻⁸, with no run above 10⁻⁶.
- The flags do not locate the least accurate blocks: the worst one (4.7·10⁻⁸) raises none (§4.2).
- The best drift threshold depends on the block: on this family 10⁻⁶ and 10⁻⁸ are comparable (§4.5).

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
| dense | 4 000 | 3 806 | 0 | 0 | 2 | 0 | 194 | 8.0 / 92 |
| balance | 2 000 | 1 847 | 0 | 1 | 2 | 1 | 152 | 7.4 / 94 |
| zheavy | 1 500 | 1 402 | 0 | 0 | 0 | 0 | 98 | 6.7 / 58 |
| erlang | 1 500 | 1 495 | 0 | 0 | 0 | 0 | 5 | 53 / 453 |
| identical | 1 000 | 950 | 0 | 0 | 0 | 0 | 50 | 6.8 / 113 |
| **decomposition** | **2 326** | **2 326** | 0 | 0 | 0 | 0 | 0 | 2.2 / 14 |

(A block can carry several flags; no block exceeded cond(closure) = 10¹².)

Over all blocks: |TH_up − TH_down| median 2·10⁻¹⁶, max 1.2·10⁻⁷; |mass − 1| median 9·10⁻¹⁶, max 1.9·10⁻¹⁰;
most negative probability −1.7·10⁻¹²; cond(closure) median 29, max 4.9·10⁷. The growth exponent z⁺N that the
literal method would have to evaluate has median 1.8·10³ and max 5·10¹³ (literal-TG study: the literal method
fails from z⁺N ≈ 36).

**Where the flags come from: stiffness.** The flagged fraction grows with the fastest mode max|Re z(Λ)|:

| max\|Re z(Λ)\| | blocks | imaginary residue > 10⁻¹⁰ | mass or negative flag |
|---|---|---|---|
| < 10 | 3 866 | 0.05 % | 0 % |
| 10 – 10² | 574 | 1.2 % | 0 % |
| 10² – 10³ | 3 680 | 4.7 % | 0 % |
| 10³ – 10⁴ | 2 733 | 6.4 % | 0.04 % |
| > 10⁴ | 1 473 | 9.8 % | 0.27 % |

Stiffness comes from fast transition rates (up to 10² here) divided by small drifts. The mass defect follows the
conditioning of the closure system that bbsolver reports: over the 262 blocks with |mass − 1| > 10⁻¹²,
|mass − 1| / (eps·cond) has median 0.09 and p95 0.45. It exceeds 20 on 3 of the 12 326 blocks, all with a defect
below 1.2·10⁻¹². *Inference*: 20·eps·cond(closure) is a usable a-posteriori indicator of the mass defect
(failure-policy study). It does not bound the error on P: |ΔP| / (eps·cond) reaches 6·10⁴ on the trusted subset.

## 4.2 Phase B: bbsolver vs the oracle

![errors](results/errors.png)

| family | picked | oracle trusted | median \|ΔP\| | p95 | max \|ΔP\| | grids not capped | max \|Δn̄\|/N | max \|Δπ\| |
|---|---|---|---|---|---|---|---|---|
| dense | 120 | 117 | 3.1·10⁻¹⁴ | 8.8·10⁻¹² | 6.0·10⁻¹⁰ | 19 | 2.8·10⁻¹⁰ | 2.1·10⁻⁹ |
| balance | 120 | 116 | 9.0·10⁻¹⁴ | 6.5·10⁻¹¹ | 4.7·10⁻⁸ | 7 | 3.4·10⁻¹⁰ | 4.9·10⁻¹⁰ |
| zheavy | 120 | 113 | 8.6·10⁻¹⁴ | 3.1·10⁻¹¹ | 1.2·10⁻¹⁰ | 28 | 2.9·10⁻⁹ | 7.4·10⁻⁹ |
| erlang | 120 | 115 | 8.9·10⁻¹⁵ | 2.2·10⁻¹¹ | 1.3·10⁻¹⁰ | 67 | 2.0·10⁻⁹ | 9.7·10⁻⁸ |
| identical | 120 | 80 | 2.8·10⁻¹² | 8.8·10⁻¹⁰ | 3.8·10⁻⁹ | 23 | 3.6·10⁻¹⁰ | 8.0·10⁻¹⁰ |
| decomposition | 200 | 179 | 2.6·10⁻¹² | 2.4·10⁻¹¹ | 9.1·10⁻¹¹ | 177 | 5.0·10⁻⁹ | 6.7·10⁻⁹ |

- No trusted block has |ΔP| > 10⁻⁶. The 80 picked blocks without a trusted oracle are stiff blocks that the
  oracle cannot resolve within its state cap; they are covered by phase A only. Half of them are in the
  *identical* family (40 of 120).
- **A clean block is not a certificate.** On the 30 trusted blocks flagged in phase A, |ΔP| has median
  1·10⁻¹² and max 5·10⁻¹⁰; the largest error, 4.7·10⁻⁸, is on a block with no flag (balance 1792).
- The not-capped subset, used for n̄ and π, is biased towards short buffers (all decomposition blocks, few
  dense blocks).

## 4.3 Caution: the oracle on long buffers

With N of thousands and the state cap, the oracle cells are several units wide. Its Richardson estimate on P
is then at round-off (P converges fast), but n̄ and the marginals are not resolved: up to 1.3·10⁻⁵ on n̄/N and
0.15 on a marginal against bbsolver. Refining the oracle on two such blocks (dense 1182, 3876) reduces the
difference with every refinement: n̄/N 4.7, 2.4, 1.1·10⁻⁹ and 6.4, 3.4·10⁻⁶; marginal 0.15, 0.12, 0.08. A
finer grid did not fit in memory. *Inference*: the difference belongs to the oracle (same pattern as literal-TG study §4.6).
Hence §4.2 compares n̄ and π only on non-capped grids.

### 4.4 Blocks with a drift below the threshold only

In 6 balance blocks the only states that fill the buffer have a drift below the threshold. Treated as Z they would
leave no filling state, although the exact model is well defined (the buffer fills at speed ~δ). bbsolver keeps
their exact drift in that case (requalification), and solves them to |ΔP| ≤ 10⁻¹⁴ against the oracle
(`../failure_policy`, §3).

### 4.5 The drift threshold on random stiff blocks (heuristics follow-up)

| drift_tol | trusted balance blocks | max \|ΔP\| |
|---|---|---|
| 10⁻⁶ | 116 | 1.8·10⁻⁸ |
| 10⁻⁸ (default) | 116 | 4.7·10⁻⁸ |
| 10⁻¹⁰ | 116 | 1.5·10⁻⁶ |

Block by block, counting differences above a factor 2 (and above 10⁻¹²), 10⁻⁸ is better than 10⁻⁶ on 8 blocks,
worse on 4 and equivalent on 104. Its worst case is block 1792 (δ = 2.2·10⁻⁷, rates up to 125): 4.7·10⁻⁸ with the
drift kept, 3.8·10⁻⁹ with the state treated as Z. The kept-drift error eps·λ/|δ| of the heuristics study explains
its size. **Conclusion**: no absolute threshold is optimal across blocks with different rate scales; 10⁻⁶ and
10⁻⁸ are both below 5·10⁻⁸ on P here, while 10⁻⁸ is much better on the moderate blocks of the heuristics study.
A threshold proportional to the exit rate of the state was tested in `../failure_policy` and not adopted.

### 4.6 Runtime

![runtime](results/runtime.png)

Median 2–8 ms on the families with S ≤ 165 and 53 ms on the Erlang family (S up to 361); slowest block 1.4 s.
Growth is roughly cubic beyond S ≈ 50 (*inference*: dense Schur and solves). Larger blocks are timed in
`../large_state`. The dependence on N is not separated here.

## 5. What this shows, and what it does not

Shows:
- every block the CG decomposition produced on the validation lines (2 326) is solved cleanly, and on the
  179 checked against the oracle to |ΔP| ≤ 10⁻¹⁰;
- on random blocks over 6 decades of rates, N from 0.1 to 10⁴ and up to 361 joint states, bbsolver never
  produced |ΔP| > 10⁻⁶ where the oracle could judge;
- the conditioning of the closure system bounds the mass defect (factor 20) on all but 3 blocks.

Does not show:
- accuracy on the 80 stiff blocks the oracle could not resolve (diagnostics only);
- that the diagnostics find every loss of digits (§4.2);
- anything about a per-state drift threshold (tested in `../failure_policy`, §4.5).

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
> validation lines. No block was rejected, 11 826 raised no benchmark flag, and all decomposition blocks were
> among them. On a stratified subset of 720 blocks with a converged deterministic reference, the error on the
> production rate had median 2·10⁻¹³ and never exceeded 4.7·10⁻⁸ (Fig. B). Most flags are small imaginary residues
> on stiff random blocks (fast transitions with small drifts). The probability-mass defect stayed below
> 20·ε·cond of the closure system, which the solver reports, on all but 3 blocks.

## 8. Follow-up

- Failure policy, using cond(closure) as error indicator: `../failure_policy`.
- Per-state drift thresholds (§4.5): `../failure_policy` §4.
- Ablation: `../ablation`.
- Run time against S, up to 1690 joint states: `../large_state`. The dependence on N is not separated.

## References

- Tan, B., Gershwin, S. B. (2007). ORC-381-07, MIT Operations Research Center (TG).
- Deterministic reference: `../fd_oracle/README.md` (oracle study); literal TG: `../naive_tg/README.md`
  (literal-TG study); heuristics: `../drift_tau/README.md` (heuristics study).
