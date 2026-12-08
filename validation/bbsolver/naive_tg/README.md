# Literal TG transcription versus bbsolver

Status: 2026-12-07. Scope: show, with measurements, where the Tan & Gershwin formulas evaluated
as written lose accuracy or fail, and that bbsolver does not.

**Rerun after the exact-deflation fix (2026-12-08).** `results/` holds the rerun with the repaired solver (exact deflation of
the conservation zero, equilibrated closure; `../ablation/README.md` §4). bbsolver stays 160/160 ok. Over
all sweeps the worst error moved from 1.5·10⁻⁹ to 4.1·10⁻⁹ on P and from 7.1·10⁻⁸ to 4.2·10⁻⁸ on n̄/N. Both worst cases
are the balance block δ = −10⁻⁸ (kept drift at the threshold, cond 3·10⁷), where either value is at the cond·eps
level. The literal-method columns are unchanged. Numbers in the text below are those of the first run. This document is the base of the
"why a reformulation is needed" section of a paper on bbsolver. Every statement is measured here
(with the script that produces it) or marked *inference*.

## 1. Question

A direct implementation of TG (ORC-381-07) is expected to be fragile for three reasons: exponential blow-up of e^{ΛN}, singular or defective matrix integrals, and the small-drift
singularity near balanced capacities. The literal-TG study implements the literal method,
runs it next to bbsolver on the same blocks, and measures both against the deterministic oracle of
the oracle study (`../fd_oracle`).

## 2. What is transcribed

[`naive_tg.py`](naive_tg.py), TG Sec. 4, equation by equation:

| step | TG | literal choice |
|---|---|---|
| classification Υ / Δ / Z | Sec. 3 | exact comparison μu_i = μd_j (no threshold) |
| Z elimination | (9), (10) | Ω = −A4⁻¹A3, Λ = A1 − A2A4⁻¹A3 |
| interior density | (11), (12) | f(x) = e^{Λx} w, one anchor at x = 0 |
| empty / full buffer | (17)–(28), (30)–(41) | A0, B0, AN, BN; E[T0] = −A0⁻¹, G0 = −B0A0⁻¹ (columns Δ), same at N |
| closure | (25), (38), (44), (46) | (25) and (38) without their **last** row (*inference*: TG says I_Υ − 1 and I_Δ − 1 rows are independent but not which to drop), square system, `numpy.linalg.solve` |
| outputs | (28), (29), (41), (42), (47), (48) | as written |

TG does not say how to evaluate e^{ΛN}, ∫₀ᴺ e^{Λx}dx and ∫₀ᴺ x e^{Λx}dx. Two variants:

- **naive-eig**: Λ = V diag(z) V⁻¹ and closed forms on each eigenvalue (series only where |zN| < 10⁻⁸,
  i.e. for the zero eigenvalue of flow conservation). This is the form Σ c_k v_k e^{z_k x} of the classical
  two-machine papers.
- **naive-expm**: `scipy.linalg.expm` for e^{ΛN}, and the two integrals from one block-matrix exponential
  (Van Loan 1978). This is a strong baseline: robust matrix functions, but still the paper's single anchor.

The model construction (joint generators, operation-dependent ψ) is imported from bbsolver, so every
difference comes from the linear algebra.

**Fidelity check.** On well-conditioned blocks both variants equal bbsolver to round-off: 10 of the 12 blocks
of the oracle study (eig) and 11 of 12 (expm) agree to |ΔP| ≤ 2·10⁻¹¹ (`tests/test_naive_tg.py` asserts it on three of them to 10⁻¹²). The
failures below therefore belong to the formulas as written, not to a coding error.

## 3. Experiments

[`run_naive.py`](run_naive.py), three sweeps, 160 blocks, 480 solver runs:

| sweep | blocks | varied |
|---|---|---|
| N | TG example μu = 0.9 and 1.2; Erlang 5-phase failures vs exponential (equal μ); three-state block with partial rates | N = 1 … 10⁴, 17 values per block |
| size | Erlang k×k phases, k = 1 … 10 (S = 4 … 400), balanced and unbalanced; random blocks with m = 2 … 12 states per machine (S = 4 … 144) | state-space size, N = 10 |
| balance | TG example (N = 17), two-state machines (N = 10) | μu = μd(1 + δ), δ = ±10⁻¹ … ±10⁻¹², and δ = 0 |

**Reference.** The oracle in all 480 rows (two Richardson steps on M0 … 8M0 lattice cells, M0 set by
h0 = min(N/200, 0.2/max|Re z(Λ)|), capped at 1.5·10⁶ states). Largest oracle error estimate on P: 3.5·10⁻⁸.
Where the cap binds (N ≥ 3000, or a boundary layer of width ~|δ|/λ) the oracle is under-resolved on
state probabilities; see §4.6.

**Status of a run**: ok if |ΔP| ≤ 10⁻⁶; *detected error* if wrong and the method's own checks flag it
(|TH_up − TH_down| > 10⁻⁸, |mass − 1| > 10⁻⁸ or a negative probability); *silent error* if wrong with
clean checks; *exception* if the system overflows or is singular.

## 4. Results

Generated table: [`results/SUMMARY.md`](results/SUMMARY.md); data: `results/{N,size,balance}.csv`.

### 4.1 Summary

| sweep | method | runs | ok | detected error | silent error | exception |
|---|---|---|---|---|---|---|
| N | bbsolver | 68 | 68 | 0 | 0 | 0 |
| N | naive-eig / naive-expm | 68 | 39 / 39 | 14 / 14 | 0 / 0 | 15 / 15 |
| size | bbsolver | 42 | 42 | 0 | 0 | 0 |
| size | naive-eig / naive-expm | 42 | 28 / 28 | 14 / 14 | 0 / 0 | 0 / 0 |
| balance | bbsolver | 50 | 50 | 0 | 0 | 0 |
| balance | naive-eig / naive-expm | 50 | 27 / 28 | 2 / 3 | 1 / 0 | 20 / 19 |

bbsolver: 160/160 correct. |ΔP| ≤ 7.5·10⁻¹⁰ and |Δn̄|/N ≤ 1.1·10⁻⁸ in the N and size sweeps (up to N = 10⁴
and S = 400); in the balance sweep |ΔP| ≤ 1.5·10⁻⁹ and |Δn̄|/N ≤ 7.1·10⁻⁸, at the edge of the drift-threshold
band (§4.5). These are the numbers with the drift threshold chosen in the heuristics study (10⁻⁸); with the former 10⁻⁶ the
balance sweep gave 4.4·10⁻⁸ and 4.2·10⁻⁶.

### 4.2 Failure mode 1: the growing mode (both variants)

![growth](results/growth.png)

Error versus the growth exponent z⁺N, z⁺ = max(Re z(Λ), 0), for the N and size sweeps. Below about 10⁻⁹ the
three methods coincide and the points measure the oracle's own error (10⁻¹⁴–10⁻⁸, growing with N). Above that
floor, the error of the literal method follows the envelope **eps · e^{z⁺N}** (dashed line; eps = 2.2·10⁻¹⁶) in
most blocks, and these blocks fail once e^{z⁺N} reaches 1/eps, i.e. z⁺N ≈ ln(1/eps) ≈ 36 (dotted line). The
smallest exponent with a failure is 30 (size sweep) and 39 (N sweep); every run with z⁺N > 709 = ln(largest
double) overflows. One block is an exception: the Erlang block with equal capacities stays accurate up to
z⁺N = 507 and fails only by overflow (N = 10⁴, z⁺N = 902). *Inference, not investigated*: there the growing
mode enters the closure weakly, so the envelope is not reached. Examples:

| block | z⁺ | first N with |ΔP| > 10⁻⁶ |
|---|---|---|
| TG example, μu = 0.9 | 2.19 | 17.8 (z⁺N = 39) |
| TG example, μu = 1.2 | 0.157 | 562 (z⁺N = 89) |
| three-state block | 0.92 | 56 (z⁺N = 52; at N = 31.6 already |ΔP| = 4·10⁻⁸) |
| random block, 5×5 states | 4.2 | 10 (the only N tested; z⁺N = 42, |ΔP| = 0.33) |
| Erlang 5-phase failures, equal μ | 0.09 | 10⁴ (overflow, z⁺N = 902) |

*Inference from the measurements*: the scale is set by z⁺N, not by N or by the size of the state space. A block
with fast upstream dynamics fails at buffer sizes common in practice (N ≈ 10–20). The expm variant fails at the
same exponents as the eigenvector variant: **better matrix functions do not help**; what helps is not to
evaluate e^{z⁺N} at all, which is what the dichotomic form of bbsolver does (growing modes anchored at x = N,
so every exponential is bounded by about e^{τN} ≤ e²). This anchoring is known for fluid queues (Akar &
Sohraby 2004; Kankaya & Akar 2008; see `docs/positioning-bbsolver.md`).

Note: z⁺ can be large even when capacities are well separated (TG example, μu = 0.9: Λ has entries
λ/|μu − μd| = λ/0.1).

### 4.3 Failure mode 2: defective Λ (eigenvector variant only), a silent error

Two-state machines with equal capacities (μu = μd = 1, N = 10): Λ is 2×2 with a double zero eigenvalue and
one eigenvector (cond(V) = 1.3·10¹⁶). naive-eig gives |ΔP| = 1.6·10⁻⁴ and |Δn̄|/N = 2.2·10⁻³, while its mass
and flow balance are exact. It is the only silent error of the 480 runs, and it sits in the most common case
of practice (identical machines). naive-expm and bbsolver (Van Loan integrals, no eigenvectors) are exact there.

### 4.4 Failure mode 3: near-balanced capacities, with the upstream machine slightly slower

![balance](results/balance.png)

μu = μd(1 + δ). For δ < 0 the states with μu < μd by |δ| enter Δ and Λ gets an eigenvalue of order
λ/|δ| > 0: e^{ΛN} overflows. On the TG example both variants fail for every δ < 0 tested, δ = −10⁻¹ included
(there z⁺N ≈ 37, the mechanism of §4.2); on the two-state block they fail for |δ| ≤ 10⁻³ (naive-eig:
|ΔP| = 0.86 at δ = −10⁻³, exceptions from 10⁻⁴). For δ > 0 the same
eigenvalue is negative (a fast decaying mode) and the literal method stays accurate down to δ = 10⁻¹²
(expm loses up to 2·10⁻⁶ on n̄/N because the block exponential becomes stiff).

The sign asymmetry is the growing-mode mechanism of §4.2 again, not a separate defect. bbsolver is correct
on both sides; at δ = −10⁻⁶ it solves a Δ state with an eigenvalue of 2.2·10⁵ (`tests/test_naive_tg.py`) to
|ΔP| = 4·10⁻¹¹: the dichotomic form, not the drift threshold, is what handles the overflow.

### 4.5 The price of bbsolver's drift threshold

For |δ| ≤ `DRIFT_TOL` (scaled by the largest rate) bbsolver treats the states as Z. This is a model change,
and it is measured: |Δn̄|/N ≈ 4.2·|δ| on both blocks and |ΔP| ≈ 0.01–0.04·|δ|. With the former threshold
10⁻⁶ this was the largest error of bbsolver in all the literal-TG study runs (4.2·10⁻⁶ on n̄/N at |δ| = 10⁻⁶), and in that
band, for δ > 0, the literal method was *more* accurate (10⁻¹¹). The heuristics study (`../drift_tau`) measured the
competing error of keeping tiny drifts (≈ eps/|δ|) and moved the threshold to 10⁻⁸ ≈ √eps; the balance sweep now
gives at most 7.1·10⁻⁸ on n̄/N and 1.5·10⁻⁹ on P, both at |δ| = 10⁻⁸ (the edge of the band).

### 4.6 Two cautions on the reference

1. **Per-state boundary probabilities are discontinuous at δ = 0.** In TG a state with drift δ ≠ 0 has
   p0 = 0 (or pN = 0) exactly; its mass lives in a layer of width ~|δ|/λ inside the buffer. At δ = 0 the
   state is in Z and the same mass is counted in p0. The oracle, with cells wider than the layer, puts it in
   the boundary cell. Hence differences up to 0.3 on single p0/pN entries for 10⁻⁸ ≤ |δ| ≤ 10⁻⁴, while the
   marginal state probabilities π_u, π_d (boundary + interior) agree to 1.3·10⁻⁸ over the whole balance sweep
   (6·10⁻¹¹ away from the threshold edge). The comparison therefore
   uses P, n̄ and the marginals; p0, pN per state are reported but not used as a criterion near Z.
2. **Large N.** With the state cap, the oracle grid is coarse for N ≥ 3000 (h up to 0.5). Marginals then
   differ by up to 3·10⁻⁷ (three-state block, N = 10⁴). Refining the oracle reduces this by ~7× per halving of h
   (1.5·10⁻⁵, 2.4·10⁻⁶, 3.5·10⁻⁷, 4.8·10⁻⁸ for h0 = 2, 1, 0.5, 0.25): the residual is the oracle's.

## 5. What this shows, and what it does not

Shows:
- the formulas of TG, evaluated as written, lose digits as eps·e^{z⁺N} in most blocks and in most blocks fail once
  z⁺N ≈ 30–40, always once z⁺N > 709; the failure is often detected by mass or flow checks, but not always
  (§4.3);
- robust matrix functions (expm, Van Loan) cure the defective case but not the growth;
- bbsolver is correct on all 160 blocks, including N = 10⁴, S = 400, δ = ±10⁻¹²; its largest error,
  7.1·10⁻⁸ on n̄/N at |δ| = 10⁻⁸, comes from the drift threshold (after the heuristics study).

Does not show:
- that *every* direct implementation fails: a careful implementer could rescale the unknowns (w_k e^{z_k N}
  for growing modes), which is in substance the dichotomic form. Which stabilisation prevents which failure,
  one at a time, is the ablation (ablation);
- behaviour on larger state spaces (S > 400, see `../large_state`) or on random blocks drawn over many orders of
  magnitude of rates (see `../stress`).

## 6. Reproduce

```bash
python validation/bbsolver/naive_tg/run_naive.py              # three sweeps, ~7 min on 2 cores
python validation/bbsolver/naive_tg/summarize_naive.py        # figures and SUMMARY.md, seconds
python -m pytest tests/test_naive_tg.py           # 11 tests, < 1 s
```

## 7. Draft text for the paper

> *Why the closed-form solution must be reformulated.* We implemented the method of Tan and Gershwin
> literally (exact Υ/Δ/Z classification, f(x) = e^{Λx}w, closure equations (25), (38), (44), (46)) with two
> evaluations of the matrix functions, eigendecomposition and scaling-and-squaring exponentials, and compared
> both with the proposed solver and with a deterministic reference on 160 blocks. Where the problem is well
> conditioned the literal method agrees with the proposed solver to round-off, which validates the
> transcription. Its error, however, grows in most blocks as ε·e^{z⁺N}, where z⁺ is the largest positive real part of the
> eigenvalues of Λ, and in most blocks the method fails once z⁺N reaches ln(1/ε) ≈ 36; this happened at buffer sizes as small
> as N = 10 for a 25-state block and N ≈ 18 for the example of Tan and Gershwin with μu = 0.9. Exponentials
> computed by scaling and squaring fail at the same point, so the cure is the anchoring of the growing modes
> at the full-buffer boundary, not more accurate matrix functions. With equal capacities the eigendecomposition
> variant also returned a production rate wrong by 1.6·10⁻⁴ with exact mass and flow balance, an error that
> internal checks cannot reveal. The proposed solver was correct on all blocks (|ΔP| ≤ 7.5·10⁻¹⁰ up to
> N = 10⁴ and 400 joint states); its largest error, 7.1·10⁻⁸ on the normalised mean level for relative capacity
> differences of 10⁻⁸, comes from treating nearly balanced states as zero-drift states, with a threshold chosen to
> balance this error against the loss of accuracy of very small drifts (Section W).

## 8. Follow-up

- Ablation, one stabilisation at a time, on these sweeps: `../ablation`.
- Heuristics study (`../drift_tau/README.md`): drift threshold moved from 10⁻⁶ to 10⁻⁸; spectral cut τ shown
  irrelevant inside the default rule.
- Random stress set, with the oracle on a subset: `../stress`.

## References

- Tan, B., Gershwin, S. B. (2007). ORC-381-07, MIT Operations Research Center (TG).
- Van Loan, C. F. (1978). Computing integrals involving the matrix exponential. *IEEE Trans. Automatic
  Control* 23, 395–404.
- Deterministic reference: `../fd_oracle/README.md`.
