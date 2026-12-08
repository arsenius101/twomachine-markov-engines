# T16 — The bbsolver numerics ported to the Tolio–Ratti threshold model

Status: 2026-12-08. Scope: `trsolver.py` (Tolio & Ratti 2018, "TR", IJPR, doi 10.1080/00207543.2017.1420922)
before and after porting the numerics that fixed bbsolver in split-merge-flowline (its tasks T9 and T15; theory
note `docs/bbsolver-theory.md` there). Tests: `tests/test_tr.py`. Closure comparison:
`validation/closure_comparison.py` (output in `validation/closure_comparison.txt`).

## 1. Starting point

The `trsolver.py` received (first commit of this repository) already used the bbsolver v5 numerics inside each
range:
- ordered Schur + Sylvester;
- dichotomic form;
- Van Loan integrals;
- TR's own closure, App. 1: remove one row of B₃, fix one constant, solve.

Its drift threshold was 10⁻⁶. It had the same defect that the bbsolver ablation exposed. All the numbers below
are exact references (no simulation):
- **Identical machines** (n̄ = N/2 exactly, by the symmetry x → N − x with the machines exchanged).
  |n̄/N − 1/2| was up to 4.7·10⁻⁴, with mass and flow checks clean. Two valid models with thresholds were refused
  as "solution not unique".
- **Kept drift.** On balance blocks 221 and 349 with the drift threshold at 10⁻⁸, |ΔP| against the oracle was up
  to 8.8·10⁻⁶.
- **Requalified blocks.** The 6 blocks that bbsolver T9 requalified were refused: with the tiny drift zeroed,
  nothing fills the buffer and the boundary chain at 0 is closed.

## 2. What was ported

1. **Exact zeros of each range** (`numerics.conservation_vectors`, `numerics.deflated_modes`). In each range the
   interior generator Q_h has zero row sums. For every y with Q_h y = 0, the vector u = ν_Ψ ∘ y_Ψ satisfies
   uᵀL_h = 0.
   - The proof is P1 of the bbsolver theory note with 1 replaced by y. Inference: the generalisation is ours; TR
     do not discuss the zero eigenvalue.
   - {y : Q_h y = 0} has one dimension per closed class of the interior chain, with the absorption probabilities
     into each class as basis. A range therefore has as many exact zeros as closed classes. Example: range 2 of
     the restart model holds the "on" and "off" classes and has two exact zeros (test
     `test_one_exact_zero_per_closed_class`).
   - All k zeros are deflated by Gauss–Jordan with complete pivoting before the ordered Schur form.
   - For k = 1 the result is bit-identical to `bbsolver.dichotomic_modes` (test
     `test_single_zero_deflation_is_bbsolver_bit_for_bit`).
2. **Drift threshold 10⁻⁸** (bbsolver T7), with **requalification** (bbsolver T9, `classify_drift`). If a range
   has no filling state (or no draining state) while nearly balanced states of that sign exist, those states keep
   their exact drift. One classification serves both the layout and the builders.
3. **Closure** (`_closure_null_mass`, default; inference).
   - B₃ C = 0 has exactly one dependency (TR p. 10). The constants are the null vector of B₃/cs from the SVD,
     then normalised (TR Sec. 2.4.3). TR's own route instead fixes one constant and drops one row.
   - Column scales: cs_c = max(‖B₃,c‖, (max‖B₃‖/max|m|)·|m_c|), where m_c is the probability mass carried by
     constant c. This handles two cases differently:
     - a column of B₃ that is zero in exact arithmetic but carries mass (a mode that satisfies the threshold
       equations by itself) keeps its mass scale;
     - a column small in both (the boundary-layer mode of a tiny kept drift) is equilibrated.

`solve_tr(..., legacy_basis=True)` with `drift_tol=1e-6` in the builders reproduces the solver as received.
The exception is requalification, which is always applied.

## 3. Why this closure: comparison on exact references

Worst deviation, and the number of refused valid models in brackets. Columns:
- **identical:** identical machines with 0, 1 and 2 thresholds, |n̄/N − 1/2|, 21 models;
- **repairman:** TR Sec. 3.2, three parameter sets, t = 0..100, |ΔTH| against the legacy solver, which is exact on
  these small models;
- **balance:** blocks 221 and 349 with and without a threshold, |ΔP| against the oracle;
- **requalified:** the 6 blocks, |ΔP| against bbsolver;
- **families:** 5 families × 40 blocks with and without a threshold, max(|ΔP|, |Δn̄|/N) against bbsolver.

| solver / closure | identical | repairman | balance | requalified | families |
|---|---|---|---|---|---|
| as received (legacy, drift 10⁻⁶) | 4.7·10⁻⁴ (2) | — | 2.5·10⁻¹⁰ | (6) | 1.3·10⁻⁷ |
| as received (legacy, drift 10⁻⁸) | 4.7·10⁻⁴ (2) | — | 8.8·10⁻⁶ | (6) | 1.8·10⁻⁷ |
| deflation + `lstsq` (bbsolver's closure) | 3.7·10⁻⁷ | 4.4·10⁻¹⁶ | 4.2·10⁻¹⁰ | 1.3·10⁻¹⁵ | 6.2·10⁻⁸ |
| deflation + App. 1 on equilibrated B₃ | 2.2·10⁻¹⁰ | 6.7·10⁻¹⁶ (2) | 4.3·10⁻¹⁰ | 1.1·10⁻¹⁵ | 6.2·10⁻⁸ (8) |
| deflation + null vector, own column norms | 1.6·10⁻¹⁰ | 5.6·10⁻¹⁶ (2) | 4.3·10⁻¹⁰ | 2.2·10⁻¹⁶ | 6.2·10⁻⁸ (8) |
| **deflation + null vector, mass-aware scales (default)** | **1.7·10⁻¹⁰** | **5.6·10⁻¹⁶** | **4.3·10⁻¹⁰** | **2.2·10⁻¹⁶** | **6.2·10⁻⁸** |

How to read the table:
- **Legacy rows.** They include the requalification rule. The "(6)" is the solver as received, measured before
  that rule was added.
- **Families column.** Its worst case, 6.2·10⁻⁸, is block balance/26, with a kept drift of 8.1·10⁻⁸. There the
  oracle gives |ΔP| = 6.2·10⁻⁸ for trsolver and 1.2·10⁻⁷ for bbsolver: this is the kept-drift rounding bound of
  bbsolver T7, not a defect.
- **Why bbsolver's least-squares closure loses here.** With thresholds the mass row dominates the column of the
  linear (Jordan) mode of each range. In bbsolver, without thresholds, it does not.

## 4. Results that a referee can check

- **Zero mean drift with thresholds.**
  - Identical machines: |n̄/N − 1/2| ≤ 1.7·10⁻¹⁰ with 0, 1 or 2 thresholds.
  - Shared repairman with identical machines: TH(t) = TH(N − t) within 10⁻¹³ and n̄(t) + n̄(N − t) = N within 10⁻¹¹.
    The model is a zero-mean-drift case that TR's eigenvector method cannot represent.
- **TR's figures.** TR Figs. 2–4 (shared repairman) are reproduced within reading accuracy:
  - Fig. 2: optimum 0.5965 at t = 50;
  - Fig. 3: 0.5915 at t = 33;
  - Fig. 4: 0.5641 at t = 68.
- **The TG model as a TR model** (with or without transparent thresholds) equals bbsolver within 2·10⁻⁷ on 5
  families. It is exact (≤ 2·10⁻¹⁶) on the requalified blocks.
- **The gap model** equals the TG line shortened by the gap within 10⁻⁹.
- **Scrap and restart policies** conserve flow (TH_up − TH_down + J = 0) within 10⁻¹⁰.

## 5. Not done yet

- A deterministic oracle for threshold models. The `fd_oracle` of split-merge-flowline covers one range; the
  references above are exact identities, bbsolver and two oracle values.
- TR Sec. 3.1 (Weibull fitted by 10-phase PH, Tables 2–4): the PH parameters are not given in the paper, so these
  cases cannot be reproduced.
- The tool-wear example (TR Sec. 3.3) has an unbounded backlog range (−∞, 0), which `trsolver` does not support.
- A stress benchmark and ablation for TR, as T2 and T6 did for bbsolver.
- split-merge-flowline still carries its own copy of `bbsolver.py`; making this repository its dependency is part
  of packaging (split-merge-flowline T11).
