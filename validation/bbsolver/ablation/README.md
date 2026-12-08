# ablation — Ablation of bbsolver, and the repair it led to (exact-deflation fix)

Status: 2026-12-07. Base for the "ablation" and "numerical design" sections of a paper on bbsolver.

**How to reproduce.**
- Run, in order:
  - `python validation/bbsolver/ablation/run_ablation.py` (≈ 5 min, 2 cores);
  - `adjudicate.py` (≈ 25 min);
  - `summarize_ablation.py`.
- Outputs:
  - tables: `results/SUMMARY.md` and `results/adjudication.csv`;
  - raw rows: `results/ablation.csv` (7 MB, not versioned; regenerate it).
- Tests: `tests/test_ablation.py`.

**Two runs.** The first run, on bbsolver before the exact-deflation fix, found a defect. exact-deflation fix diagnosed and repaired it (§4). The tables in
`results/` are those of the second run, on the repaired solver. The numbers of the first run are kept in §3, because
the finding is part of the evidence.

## 1. Question

bbsolver solves the Tan–Gershwin two-machine block (TG, ORC-381-07; published as Tan & Gershwin 2009, IJPE) with
numerical choices that are not in the paper. Two of them are known for fluid queues:
- the dichotomic form (Akar & Sohraby 2004);
- the ordered Schur + Sylvester engine (Kankaya & Akar 2008).

See `docs/positioning-bbsolver.md`. For each choice, the ablation asks three things:
- whether removing it alone changes the result;
- on which blocks;
- whether the damage is visible to the solver's own checks.

## 2. Method

`ablate.py` re-implements `bbsolver.solve_block` with each component switchable. With the default switches it is the
same computation: P, n̄, p0 and pN are bit-identical (test `test_default_switches_are_bbsolver`). Each configuration
differs from bbsolver in exactly one switch.

| configuration | component replaced | literature counterpart |
|---|---|---|
| `full` | none (bbsolver) | — |
| `single` | dichotomic form → every mode anchored at x = 0 (TG eq. 11 form) | TG |
| `eig` | Schur basis → eigenvectors, each mode anchored at its own end | per-mode scaling, Tolio & Ratti 2018, App. 1 |
| `closed` | Van Loan integrals → A⁻¹ closed forms, simple zero eigenvalue split off | Akar & Sohraby 2004; Kankaya & Akar 2008 (our reading) |
| `square` | least squares on every boundary row → TG square system (eq. 24, 37 minus their last row; 44; 46), LU | TG |
| `lstsq44` | least squares plus eq. 44 as an explicit row | diagnostic |
| `exact` | drift threshold 10⁻⁸ → exact classification | TG |

Switch `deflate` (exact-deflation fix): False gives bbsolver before the exact-deflation fix.

**Instance sets** (4 606 blocks):
- the three literal-TG sweeps (in N, in balance, in size);
- the first 400 blocks of each stress family (dense, balance, zheavy, erlang, identical);
- the 2 326 blocks solved by the decomposition on the validation lines;
- the 120 balance blocks with a trusted oracle (failure-policy study cache).

**References:**
- **the oracle** (`validation/bbsolver/fd_oracle`), where cached;
- **n̄ = N/2 exactly** for identical machines. Inference: the model is invariant under x → N − x with the machines
  exchanged. The oracle agrees where it resolves n̄, see §3;
- **full bbsolver** elsewhere.

A disagreement with full does not say which is wrong. Every disagreement of `eig`, `closed`, `square` or `lstsq44` on
the balance family, and a sample of 6 for erlang and identical, is settled with the oracle (`adjudicate.py`).

**Failure criteria.** A configuration fails on a block when |ΔP| > 10⁻⁶ or |Δn̄|/N > 10⁻⁶, or when it raises. A failure
is *silent* when its own diagnostics are clean:
- flow gap < 10⁻⁸·scale;
- |mass − 1| < 10⁻⁸;
- minimum probability > −10⁻⁹;
- imaginary part < 10⁻⁶.

## 3. First run (bbsolver before the exact-deflation fix): the defect

- **Identical machines** (n̄ = N/2 exact). bbsolver had |n̄/N − 1/2| up to 5.3·10⁻⁴. It exceeded 10⁻⁶ on 7 of 400 blocks
  (3 of them silent) and on 20 of 1 000 in a larger check. P was right (≤ 4·10⁻¹¹).
- **Balance blocks.** The oracle (error estimate ≤ 10⁻¹⁴) showed bbsolver off on P by 8.2·10⁻⁷ and 1.4·10⁻⁶ (blocks
  221, 349) and by 4.5·10⁻⁷ (227). On the oracle set the worst |ΔP| was 1.2·10⁻⁷: this was stress benchmark's reported worst case.
- **The square closure looked better.** It gave ≤ 2.3·10⁻⁸ on n̄/N and 3.8·10⁻⁹ on the oracle set. Adding eq. 44 to the
  least squares only halved the error. Column equilibration alone did not help on these blocks (condition 10⁵–10⁶
  either way).

The other components behaved as in §5.

## 4. Exact-deflation fix: diagnosis and repair

**Cause 1 — the zero eigenvalue of flow conservation.**
- *The exact structure.* u = (μu − μd) restricted to the UD states is an exact left null vector of Λ: uᵀΛ = 0. This
  follows from the zero row sums of Q and the definition of Ω (TG eqs. 9–10); it is the statement that Σ_s d_s f_s(x)
  is constant.
- *How the old solver broke it.* The Schur form of the whole Λ computes this zero with an error:
  - of order √(eps‖Λ‖) when the zero is double and defective (zero mean drift: identical machines). On identical/373
    the double zero came out as ±1.3·10⁻⁶ i;
  - of order eps‖Λ‖ when it is simple but ‖Λ‖ is huge. A drift of 10⁻⁶ kept in Υ/Δ gives entries λ/δ, so ‖Λ‖ ≈ 4·10⁸
    on balance/221, and |z₀|N reached 4·10⁻⁴.
- *Why it costs n̄ and P.* Over the buffer the conservation law then fails by about (zN)², and the coefficient of the
  slow modes is wrong by the same order. n̄ weights the linear (Jordan) mode with ~N³.
- *Evidence.*
  - On 400 identical blocks, log |n̄/N − 1/2| correlates with log (z₁N)² (r = 0.82).
  - The closure matrix had σ_min ≈ 1.9·10⁻⁶ ≈ |z₁|.
  - The square closure happened to drop the rows that carry the inconsistency. With the repaired basis it brings
    nothing (§5).
- *Repair* (`bbsolver.dichotomic_modes`). Change coordinates with a pivoted Gauss transform whose row p is uᵀ/u_p,
  p = argmax |u|. The new row p of EΛE⁻¹ is zero in exact arithmetic; it is set to zero and its size is reported as
  `diag["conservation_residual"]` (at most 8.9·10⁻¹⁶ relative on 1 500 family blocks and 2.0·10⁻¹⁶ on the 2 326 decomposition blocks). The Schur form is computed on the
  remaining (n−1)×(n−1) block, so the zero of Λ is exact and the second zero (zero mean drift) is simple. The exact zero
  joins the decaying group through one triangular solve.
- *Why not an orthogonal reflector.* A Householder reflector was tried first. Because it is dense, it spreads an
  absolute error eps‖Λ‖ over every entry. With ‖Λ‖ = 3·10¹⁵ (kept drift 1.6·10⁻¹⁴, block balance/1323) that destroyed
  the slow modes. The Gauss transform changes one row and subtracts bounded multiples (|a| ≤ 1) of one column, so a
  graded Λ stays graded.

**Cause 2 — scale-dependent rank cut of least squares.**
- *The problem.* `scipy.linalg.lstsq` drops singular values below eps·s_max. That cut depends on the scaling of the
  columns.
- *Where it bites.* A boundary-layer mode (eigenvalue −5·10¹¹ on balance/1323) has a tiny column and a huge
  coefficient. On the six blocks that failure-policy study requalified, the unscaled closure has cond 10¹¹–10¹⁶. With equilibrated
  columns it is 2–6.
- *Effect.* With the new basis, lstsq cut that direction on balance/1323 and lost part of the normalisation (mass error
  0.54). The old basis survived by an accident of orientation: residual 5·10⁻²⁰ against 3·10⁻⁵.
- *Repair.* Equilibrate the columns before lstsq.
- *Reporting.* `diag["cond_sys"]` is now the condition number of the system actually solved; the raw value is in
  `cond_sys_raw`. The six requalified blocks, flagged "cond" in the failure-policy study, are now exact with status ok.

**A step that was tried and removed.** Splitting fast from slow modes before the matrix exponentials (Bavely–Stewart
style; reference from memory, not checked) did not change balance/1323. It was removed, because the code keeps no step
without a case that needs it.

`legacy_basis=True` in `solve_block` reproduces the solver before the exact-deflation fix. Tests:
`test_bbsolver_symmetric_nbar_for_identical_machines`, `test_deflation_fixes_kept_drift_blocks`,
`test_column_equilibration_on_requalified_blocks`.

## 5. Second run (bbsolver after the exact-deflation fix)

Failures per configuration (`results/SUMMARY.md`; adjudicated as in §2):

| set | blocks | full | single | eig | closed | square | exact |
|---|---:|---|---|---|---|---|---|
| literal-TG sweeps | 160 | 0 | 64 | 1 | 13 | 0 | 5 |
| dense, zheavy | 800 | 0 | 774 | 0 | 0 | 0 | 0 |
| balance | 400 | 0 | 384 | 4 | 0 | 0 | 78 (38 silent) |
| erlang | 400 | 0 | 189 | **117** | 0 | 0 | 0 |
| identical | 400 | **0** | 344 | 21 | **400** (undefined) | 0 | 0 |
| decomposition | 2 326 | 0 | 144 | 0 | 0 | 0 | 0 |
| oracle balance | 120 | 0 | 114 | 0 | 2 | 0 | 18 (10 silent) |

Identical machines, |n̄/N − 1/2|: 3.7·10⁻⁹ at most for full. Oracle set, worst |ΔP|: full 3.8·10⁻⁹ (was 1.2·10⁻⁷),
equal to the square closure. Decomposition blocks: the repaired and the old solver differ by at most 5.6·10⁻¹⁴ on P and
2.4·10⁻¹³ on n̄/N.

What each component buys:

- **Dichotomic form.**
  - Without it, e^{ΛN} overflows or the closure loses all accuracy once the largest growing exponent times N exceeds a
    few tens: 1 412 exceptions, and errors on many more blocks, including 144 decomposition blocks.
  - Never silent.
  - Known: Akar & Sohraby 2004; Kankaya & Akar 2008.
- **Schur basis.**
  - Eigenvectors with per-mode anchoring fail on 117 of 400 Erlang blocks and 21 of 400 identical blocks. In the
    two oracle-adjudicated samples (first and second run), the errors on P reach 0.13 (Erlang) and 6.5 (identical),
    with cond(V) up to 7·10¹⁹. On the same blocks full is within 1.5·10⁻⁹. That worst case is identical/304, where the
    oracle's own estimate is 4·10⁻⁷.
  - Λ is defective, or numerically so, for phase-type machines with repeated phase rates as well as for zero mean
    drift.
  - Tolio & Ratti 2018 require independent eigenvectors.
- **Van Loan integrals.**
  - With the exact double zero of zero mean drift, A⁻¹ closed forms are undefined on all 400 identical blocks.
  - Kankaya & Akar exclude this case (assumption A6).
- **Drift threshold.**
  - Exact classification fails on 78 balance blocks and 18 of the 120 oracle blocks.
  - After exact-deflation fix the kept-drift error (eps·λ/|δ|, heuristics study) is mostly *silent*: 38 of 78 and 10 of 18. The mass and flow checks
    no longer reveal it.
- **Closure.**
  - With the repaired basis, least squares, square and lstsq44 agree on every set.
  - The choice of closure no longer matters.

## 6. Consequences

1. **Contribution claims.**
   - The dichotomic form and the Schur–Sylvester engine are necessary but published.
   - What the ablation and exact-deflation fix add:
     - the exact deflation of the conservation zero, which makes zero mean drift and stiff kept drifts accurate (n̄ to
       10⁻⁹·N, P to 10⁻⁹);
     - the Van Loan integrals, which make the defective case defined;
     - the drift threshold, without which the error is silent;
     - the scale-invariant closure.
   - **Correction (2026-12-08).** The deflation is not our invention. Akar & Sohraby 2004 (App. B) separate the
     conservation zero of the finite-buffer pencil exactly, by orthogonal transforms, under non-zero mean drift. The
     shift technique of the Riccati / QBD literature uses the same null vectors in the critical case. What is
     specific here:
     - the TG D⁻¹ formulation, where only a grading-preserving (Gauss) deflation works;
     - the zero-mean-drift finite-buffer case, which Akar & Sohraby exclude.

     See `docs/bbsolver-theory.md` §6.
2. **Earlier reported numbers that changed.**
   - stress benchmark's worst |ΔP| 1.2·10⁻⁷ was this defect.
   - failure-policy study's case for the per-state drift rule rested partly on it. Both are re-run in the exact-deflation fix regression; see those
     READMEs.

## 7. Limits

- The reference is full bbsolver on most sets. Disagreements were adjudicated with the oracle for the balance family
  (all of them) and for a sample of 6 in erlang and identical.
- An error that full and every variant share is invisible to the ablation. The oracle sets bound it on the blocks they
  cover.
- `closed` is our reading of the Akar–Sohraby / Kankaya–Akar treatment of the zero eigenvalue, not their code.
- `eig` reproduces the per-mode scaling of Tolio & Ratti, not their threshold regions or lumping.
