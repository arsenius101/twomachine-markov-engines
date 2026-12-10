# trsolver: numerics for the Tolio–Ratti threshold model

Status: 2026-12-08. Scope: `tm_markov_engines/trsolver.py`, the two-machine line with generalised thresholds of Tolio & Ratti (2018,
"TR", IJPR, doi 10.1080/00207543.2017.1420922). The document covers the solver in its first version and the
numerics carried over from `tm_markov_engines/bbsolver.py`. Tests: `tests/test_tr.py`. Closure comparison:
`validation/closure_comparison.py` (output in `validation/closure_comparison.txt`).

**Validation status.** The results below rest on exact references:
- model identities and symmetries;
- `bbsolver`;
- two values from a deterministic discretised-level oracle.

A dedicated oracle for threshold models, a random stress benchmark and an ablation study for TR are still to be
done (Sec. 5). Independent validation is welcome.

## 1. Starting point

The first version of `tm_markov_engines/trsolver.py` (first commit of this repository) already used, inside each range, the
interior numerics of `bbsolver`:
- ordered Schur + Sylvester;
- dichotomic form;
- Van Loan integrals.

For the closure it used TR's own App. 1: remove one row of B₃, fix one constant, solve. Its drift threshold was
10⁻⁶. It had the defect that a component-by-component study of `bbsolver` had exposed: the zero eigenvalue of
flow conservation was computed numerically. All numbers below are exact references, with no simulation:
- **Identical machines** (n̄ = N/2 exactly, by the symmetry x → N − x with the machines exchanged).
  |n̄/N − 1/2| was up to 4.7·10⁻⁴, with mass and flow checks clean. Two valid models with thresholds were refused
  as "solution not unique".
- **Kept drift.** On balance blocks 221 and 349 (`validation/bbsolver/stress/families.py`) with the drift threshold at 10⁻⁸, |ΔP|
  against the oracle was up to 8.8·10⁻⁶.
- **Tiny drifts.** Six blocks whose only filling state has a drift of 10⁻¹⁴–10⁻¹⁰ were refused: with that drift
  set to zero, nothing fills the buffer and the boundary chain at 0 is closed.

## 2. What was carried over

1. **Exact zeros of each range** (`numerics.conservation_vectors`, `numerics.deflated_modes`). In each range the
   interior generator Q_h has zero row sums. For every y with Q_h y = 0, the vector u = ν_Ψ ∘ y_Ψ satisfies
   uᵀL_h = 0.
   - *Proof.* uᵀL_h = y_Ψᵀ(Qᵀ_ΨΨ + Qᵀ_ΨΦ Ω). Since Qy = 0, this equals −y_Φᵀ(Qᵀ_ΦΨ + Qᵀ_ΦΦ Ω), which is 0 by the
     definition of Ω.
   - *Status.* Inference: TR do not discuss the zero eigenvalue. The single-class case, y = 1, is flow
     conservation.
   - *How many zeros.* {y : Q_h y = 0} has one dimension per closed class of the interior chain, with the
     absorption probabilities into each class as basis. A range therefore has as many exact zeros as closed
     classes. Example: range 2 of the restart model holds the "on" and "off" classes and has two exact zeros (test
     `test_one_exact_zero_per_closed_class`).
   - *Deflation.* All k zeros are removed by Gauss–Jordan with complete pivoting before the ordered Schur form.
     The row operations change only the pivot rows and subtract bounded multiples of the pivot columns, so a
     graded L_h stays graded. For k = 1 the result is bit-identical to `bbsolver.dichotomic_modes` (test
     `test_single_zero_deflation_is_bbsolver_bit_for_bit`).
2. **Drift threshold 10⁻⁸** (as in `bbsolver`), with **requalification** (`classify_drift`). If a range has no
   filling state (or no draining state) while nearly balanced states of that sign exist, those states keep their
   exact drift. One classification serves both the layout and the builders.
3. **Closure** (`_closure_null_mass`, default; inference).
   - B₃ C = 0 has exactly one dependency (TR p. 10). The constants are the null vector of B₃/cs from the SVD,
     then normalised (TR Sec. 2.4.3). TR's own route instead fixes one constant and drops one row.
   - Column scales: cs_c = max(‖B₃,c‖, (max‖B₃‖/max|m|)·|m_c|), where m_c is the probability mass carried by
     constant c. This handles two cases differently:
     - a column of B₃ that is zero in exact arithmetic but carries mass (a mode that satisfies the threshold
       equations by itself) keeps its mass scale;
     - a column small in both (the boundary-layer mode of a tiny kept drift) is equilibrated.

`solve_tr(..., legacy_basis=True)` with `drift_tol=1e-6` in the builders reproduces the first version. The
exception is requalification, which is always applied.

## 3. Why this closure: comparison on exact references

Worst deviation, and the number of refused valid models in brackets. Columns:
- **identical:** identical machines with 0, 1 and 2 thresholds, |n̄/N − 1/2|, 21 models;
- **repairman:** TR Sec. 3.2, three parameter sets, t = 0..100, |ΔTH| against the first version, which is exact on
  these small models;
- **balance:** blocks 221 and 349 with and without a threshold, |ΔP| against the oracle;
- **tiny drift:** the 6 blocks of Sec. 1, |ΔP| against `bbsolver`;
- **families:** 5 families × 40 blocks with and without a threshold, max(|ΔP|, |Δn̄|/N) against `bbsolver`.

| solver / closure | identical | repairman | balance | tiny drift | families |
|---|---|---|---|---|---|
| first version (drift 10⁻⁶) | 4.7·10⁻⁴ (2) | — | 2.5·10⁻¹⁰ | (6) | 1.3·10⁻⁷ |
| first version (drift 10⁻⁸) | 4.7·10⁻⁴ (2) | — | 8.8·10⁻⁶ | (6) | 1.8·10⁻⁷ |
| deflation + least squares (bbsolver's closure) | 3.7·10⁻⁷ | 4.4·10⁻¹⁶ | 4.2·10⁻¹⁰ | 1.3·10⁻¹⁵ | 6.2·10⁻⁸ |
| deflation + App. 1 on equilibrated B₃ | 2.2·10⁻¹⁰ | 6.7·10⁻¹⁶ (2) | 4.3·10⁻¹⁰ | 1.1·10⁻¹⁵ | 6.2·10⁻⁸ (8) |
| deflation + null vector, own column norms | 1.6·10⁻¹⁰ | 5.6·10⁻¹⁶ (2) | 4.3·10⁻¹⁰ | 2.2·10⁻¹⁶ | 6.2·10⁻⁸ (8) |
| **deflation + null vector, mass-aware scales (default)** | **1.7·10⁻¹⁰** | **5.6·10⁻¹⁶** | **4.3·10⁻¹⁰** | **2.2·10⁻¹⁶** | **6.2·10⁻⁸** |

How to read the table:
- **First-version rows.** They include the requalification rule. The "(6)" is the first version measured before
  that rule was added.
- **Families column.** Its worst case, 6.2·10⁻⁸, is balance block 26, with a kept drift of 8.1·10⁻⁸. There the
  oracle gives |ΔP| = 6.2·10⁻⁸ for `trsolver` and 1.2·10⁻⁷ for `bbsolver`. This is the rounding error of a kept
  tiny drift (about eps·λ/|δ|), not a defect.
- **Why bbsolver's least-squares closure loses here.** With thresholds the normalisation row dominates the column
  of the linear (Jordan) mode of each range. In `bbsolver`, without thresholds, it does not.

## 4. Checkable results

- **Zero mean drift with thresholds.**
  - Identical machines: |n̄/N − 1/2| ≤ 1.7·10⁻¹⁰ with 0, 1 or 2 thresholds.
  - Shared repairman with identical machines: TH(t) = TH(N − t) within 10⁻¹³ and n̄(t) + n̄(N − t) = N within 10⁻¹¹.
    The model is a zero-mean-drift case that TR's eigenvector method cannot represent.
- **TR's figures.** TR Figs. 2–4 (shared repairman) are reproduced within reading accuracy:
  - Fig. 2: optimum 0.5965 at t = 50;
  - Fig. 3: 0.5915 at t = 33;
  - Fig. 4: 0.5641 at t = 68.
- **The TG model as a TR model** (with or without transparent thresholds) equals `bbsolver` within 2·10⁻⁷ on 5
  random families. It is exact (≤ 2·10⁻¹⁶) on the six tiny-drift blocks.
- **The gap model** equals the TG line shortened by the gap within 10⁻⁹.
- **Scrap and restart policies** conserve flow (TH_up − TH_down + J = 0) within 10⁻¹⁰.

## 5. Open validation work

- **A deterministic oracle for threshold and jump models.** The discretised-level oracle of `validation/bbsolver/fd_oracle` covers the one-range
  model only.
- **TR Sec. 3.1.** The Weibull cases use 10-phase PH fits whose parameters are not published, so they cannot be
  reproduced. The "Ph = 1" column of TR Tables 2–4 can be reproduced if the machine speeds are known: they are not
  stated in the text. A fit to the published throughput and level gives μu = 1.05 and μd = 1 (inference).
- **TR Sec. 3.3, tool wear.** It has an unbounded backlog range (−∞, 0), which `trsolver` does not support.
- **A random stress benchmark and a component ablation for TR.**
