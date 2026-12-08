# bbsolver: theory note

Status: 2026-12-08. Scope: the mathematical facts behind each numerical choice of `bbsolver.solve_block`, with proofs
where they are short, the measurement that supports them where they are not, and their status:
- TG (in Tan & Gershwin);
- literature (published elsewhere, cited);
- ours (stated here, with the extent of our search).

Checks: `tests/test_theory.py` (propositions P1–P4) and the validation studies in `validation/bbsolver/` cited in each section. Study names (literal-TG study, heuristics study, stress benchmark, failure-policy study, ablation) refer to the folders listed in `validation/bbsolver/README.md`.

Notation (TG, ORC-381-07, published as [Tan 2009](https://doi.org/10.1016/j.ijpe.2008.05.022)):
- **Machines.** Joint state s = (i, j) of the upstream and downstream machines, with speeds μu_i, μd_j and drift
  d_s = μu_i − μd_j. Interior generator Q (rates λu, λd).
- **State classes.** Υ = {d > 0}, Δ = {d < 0}, Z = {d = 0}; UD = Υ ∪ Δ, n = |UD|.
- **Interior density.** f_UD' = Λ f_UD (TG eq. 11), f_Z = Ω f_UD, with
  Λ = D⁻¹ (Qᵀ_UD,UD + Qᵀ_UD,Z Ω), Ω = −(Qᵀ_Z,Z)⁻¹ Qᵀ_Z,UD and D = diag(d_UD).
- **Stationary law.** π = πu ⊗ πd is the stationary law of the two free machines (Qᵀπ = 0). The mean drift is
  m = Σ_s π_s d_s.

## 1. The zero eigenvalue of flow conservation

**P1 (exact left null vector).** With u = d_UD, uᵀΛ = 0.

*Proof.*
1. uᵀΛ = 1ᵀ(Qᵀ_UD,UD + Qᵀ_UD,Z Ω).
2. The columns of Qᵀ sum to zero, so 1ᵀ_UD Qᵀ_UD,UD = −1ᵀ_Z Qᵀ_Z,UD and 1ᵀ_UD Qᵀ_UD,Z = −1ᵀ_Z Qᵀ_Z,Z.
3. Substituting, uᵀΛ = −1ᵀ_Z (Qᵀ_Z,UD + Qᵀ_Z,Z Ω), which is 0 by the definition of Ω. ∎

The identity says that Σ_s d_s f_s(x), the net flow across level x, is the same at every level.

**P2 (right null vector).** Λ r = 0 for r = π_UD, and uᵀr = m.

*Proof.*
1. (π_UD, π_Z) solves Qᵀπ = 0.
2. Its Z block gives π_Z = Ω π_UD; the UD block then gives (Qᵀ_UD,UD + Qᵀ_UD,Z Ω) π_UD = 0.
3. uᵀr = Σ_UD d_s π_s = m, since d = 0 on Z. ∎

**P3 (zero mean drift).** If m = 0, the zero eigenvalue of Λ is not simple. Λ w = r has a solution, and the solution
has a linear term (a + b x) r + b w.
- *Proof.* A simple eigenvalue has uᵀr ≠ 0. Moreover u spans the left null space, so range(Λ) = u^⊥ ∋ r. ∎
- *Status.* That the Jordan block has size exactly two, for an irreducible free process, we do not prove here. It
  agrees with the two-sided reflection literature, where the zero-drift case of the free process is the delicate one
  and the spectrum may be non-semi-simple ([D'Auria 2012](https://doi.org/10.1080/15326349.2012.672285); not read in
  full).

Identical machines always have m = 0.

**Why the computed zero is inaccurate.** A backward-stable eigensolver returns the eigenvalues of Λ + E with
‖E‖ ≈ eps‖Λ‖. To first order a simple eigenvalue moves by uᵀEr / uᵀr. This is the standard eigenvalue perturbation
result (Golub & Van Loan, *Matrix Computations*, ch. 7; textbook, cited from memory). So:
- **Simple zero.** |z₀| ≲ eps‖Λ‖κ with κ = ‖u‖‖r‖/|m|. Two things make κ‖Λ‖ large:
  - a small mean drift (large κ);
  - a kept small drift δ in Υ/Δ, which puts entries λ/δ in Λ (large ‖Λ‖).
- **Measured** (240 random blocks, Schur of the whole Λ): |z₀| ≤ 1.4·eps‖Λ‖κ on 239, median ratio 0.012. The one
  exception, balance/41, has a kept drift of 4.7·10⁻⁷ and a ratio of 50. Its smallest eigenvalues are 1.4·10⁻⁶ and
  1.9·10⁻², so it is not a near-Jordan case, and the cause of the excess is not established.
- **Double zero** (m = 0). The perturbation is of order √(eps‖Λ‖); the pair comes out as ±i·O(√eps). On identical/373
  the computed pair was ±1.3·10⁻⁶ i.

**What the error costs.** The solution is built from e^{zx} on [0, N]. A spurious z₀ bends the constant (or linear)
mode by a relative amount of order z₀N. n̄ = ∫x f weights the linear mode with ~N³ against ~N² for P. Measured (ablation
§3):
- on 400 identical blocks, log |n̄/N − 1/2| correlates with log (z₁N)², r = 0.82;
- errors reached 5.3·10⁻⁴ on n̄/N (identical machines) and 1.4·10⁻⁶ on P (kept drift 1.6·10⁻⁶).

## 2. Exact deflation

**Construction** (`bbsolver.dichotomic_modes`).
1. Take p = argmax_j |u_j|, a = u/u_p − e_p (so |a_j| ≤ 1) and E = I + e_p aᵀ. Row p of E is uᵀ/u_p.
2. In the new coordinates, EΛE⁻¹ (E⁻¹ = I − e_p aᵀ) has row p equal to (uᵀΛ/u_p)E⁻¹, which is 0 by P1. It is set to
   zero; its computed size is reported as `conservation_residual` (≤ 8.9·10⁻¹⁶ relative on 3 826 blocks).
3. With coordinate p last, EΛE⁻¹ = [[L₂, g], [0, 0]]. The ordered Schur form is computed for L₂ only, so the zero of Λ
   is exact. When m = 0 the second zero is a simple eigenvalue of L₂, computed to O(eps‖L₂‖κ₂) instead of O(√eps).
4. In coordinates [L-group, R-group, 0], one triangular solve y = −T_RR⁻¹ q_R moves the exact zero into the decaying
   group: T₁₁ = [[T_LL, q_L'], [0, 0]].

**Why a Gauss transform and not an orthogonal one.**
- E changes only row p, and it subtracts from each row r the multiple Λ_rp aᵀ, with |a| ≤ 1. A row of moderate size
  stays moderate up to Λ_rp, so a graded Λ (one huge row from a tiny kept drift) stays graded.
- A Householder reflector H with H u ∝ e_n is dense. Its rounding error eps‖Λ‖ lands on every entry.
- Measured on balance/1323 (kept drift 1.6·10⁻¹⁴, ‖Λ‖ = 3·10¹⁵): the reflector produced a mass error of 0.54; the
  Gauss transform is exact to 10⁻¹⁶.
- The Gauss transform with pivoting on the largest |u_j| is the textbook stability device of elimination. We have not
  analysed its row-wise error formally; this is evidence, not a theorem.

**Effect** (second ablation run, the stress benchmark, failure-policy study). Results:
- identical machines: |n̄/N − 1/2| ≤ 3.7·10⁻⁹;
- oracle set: worst |ΔP| from 1.2·10⁻⁷ to 3.8·10⁻⁹;
- pre-registered hold-out: worst |ΔP| from 1.3·10⁻⁷ to 8.3·10⁻¹⁰;
- validation suites 1–10 of the decomposition project (`validation/bbsolver/README.md`): unchanged within 10⁻¹⁴.

## 3. The dichotomic form and the integrals

**Bounded exponents** (literature: [Akar 2004](https://doi.org/10.1239/jap/1082999086),
[Kankaya 2008](https://doi.org/10.1080/15326340802232285)).
- The decaying group (Re z ≤ τ) is written e^{T₁₁x} and the growing group (Re z > τ) e^{T₂₂(x−N)}, so every exponent
  is bounded by τN.
- τ ∈ [0.25/N, 2/N] is chosen at the largest spectral gap, so τN ≤ 2 and no factor exceeds e² ≈ 7.4.
- In TG's form e^{Λx}w the factors span e^{±z⁺N}. The literal method fails once z⁺N reaches 30–40 (literal-TG study).
- In bbsolver the cut τ is a heuristic (heuristics study: inside the rule the choice of τ changes results by less than 10⁻¹²).

**Integrals** (literature: [Van Loan 1978](https://doi.org/10.1109/tac.1978.1101743)).
- What is computed: ∫₀ᴺ e^{As} ds, ∫₀ᴺ s e^{As} ds and ∫₀ᴺ (N−s) e^{As} ds, read off the exponential of a 3×3 block
  matrix.
- Why this route: it needs no inverse of A, so it holds when A contains the exact zero of §2 and when the zero is
  defective (m = 0).
- What fails without it: closed forms A⁻¹(e^{AN} − I) are undefined on all 400 identical-machine blocks (ablation).
  [Kankaya 2008](https://doi.org/10.1080/15326340802232285) exclude m = 0 by assumption (A6).

**Schur basis instead of eigenvectors** (literature: Kankaya 2008).
- Eigenvectors require Λ diagonalisable ([Tolio 2018](https://doi.org/10.1080/00207543.2017.1420922)).
- Λ is defective, or numerically so, at m = 0 (P3) and also for phase-type machines with repeated phase rates.
- Measured (ablation): the eigenvector variant with per-mode scaling fails on 117 of 400 Erlang blocks and 21 of 400
  identical blocks, with cond(V) up to 7·10¹⁹. The Schur basis has cond ≤ 1.5·10⁷ on the same blocks.

## 4. The closure

**P4 (one exact dependency).**
- *Claim.* The rows of TG's boundary conditions (24) and (37) satisfy one exact dependency: their sum vanishes
  identically in the coefficients.
- *Proof.*
  - Summing (24) over Υ gives the net flow K = Σ_UD d_s f_s(0). This uses the boundary chain at 0: its exits to Υ
    equal its entries from Δ, because the rows of Q₀ sum to zero.
  - Summing (37) gives −Σ d_s f_s(N) = −K, the same K by P1.
  - Hence Σ(24) + Σ(37) ≡ 0. ∎
- *Consequences.*
  - TG's remark that the boundary conditions have I_Υ − 1 and I_Δ − 1 independent equations is consistent with this;
    TG then add eq. (44).
  - The boundary rows have rank n − 1 (checked: `test_P4`), and the normalisation (46) completes the system.

**Scale-invariant least squares (exact-deflation fix).**
- *Problem.* `lstsq` cuts singular values below eps·s_max, and that cut is not invariant to column scaling.
- *Where it bites.* A boundary-layer mode (an eigenvalue of size λ/δ) has a tiny column and a huge coefficient. On the
  six requalified blocks of the failure-policy study the unscaled closure has cond 10¹¹–10¹⁶; with equilibrated columns it is 2–6. Unscaled,
  the cut discarded part of the normalisation on balance/1323.
- *Repair and reporting.* Columns are equilibrated before `lstsq`. `cond_sys` reports the condition of the solved
  system. 20·eps·cond_sys bounds |mass − 1| on 12 323 of 12 326 stress blocks; the other three stay below
  1.2·10⁻¹².
- *What the closure choice no longer changes.* With the deflated basis, least squares, TG's square system and least
  squares plus eq. (44) agree on every ablation set. The closure choice no longer matters for accuracy.

## 5. The drift threshold

A joint state with |d_s| ≤ 10⁻⁸·max(1, μ) is put in Z. Two errors compete (heuristics study):
- **Z treatment.** Freezing a state that moves at speed δ is a model error of about c|δ|; measured c ≈ 4 on n̄/N.
- **Kept drift.** Keeping δ puts λ/δ in Λ, a rounding error of about eps·λ/|δ| (the κ‖Λ‖ term of §1 and stress benchmark's block
  1792: δ = 2.2·10⁻⁷, λ ≤ 125, |ΔP| = 4.7·10⁻⁸).

The crossover sits near |δ| ≈ √(eps·λ/c); 10⁻⁸ ≈ √eps is the minimax choice on the heuristics-study blocks. A per-state threshold
proportional to λ was removed on 2026-12-08: after the exact-deflation fix it gave no gain on P (failure_policy README §5). Without the
threshold the kept-drift error is mostly silent after the exact-deflation fix (ablation: 38 of 78 failures on balance blocks pass every
diagnostic), so the threshold is needed for accuracy, not only for stability.

## 6. What is new, and what is not

**Deflating the conservation zero is not new in the fluid-queue literature.**
- *Akar & Sohraby.* For the finite buffer they separate the zero of the pencil λE − A before computing the stable and
  antistable parts: orthogonal matrices with Q e₁ = Ee and Z e₁ = e reduce the problem to an (M − 1)-dimensional
  pencil ([Akar 2004](https://doi.org/10.1239/jap/1082999086), App. B). For the infinite buffer they shift the zero
  away instead. They assume d_s ≠ 0 in every state and do not study m = 0.
- *Shift technique.* In the matrix-analytic and Riccati literature the known null vectors (Q1 = 0, πQ = 0) are used to
  move the critical eigenvalue in the null-recurrent / zero-drift case:
  - QBDs: [He 2002](https://doi.org/10.1137/s0895479800371955) (not read in full);
  - fluid-queue Riccati equations: [Bini 2006](https://doi.org/10.1016/j.laa.2005.04.019),
    [Guo 2007](https://doi.org/10.1137/060660837) and [Iannazzo 2012](https://doi.org/10.1002/nla.1836) (all not
    read in full);
  - with attention to componentwise accuracy: [Nguyen 2014](https://doi.org/10.1007/s00211-014-0675-4) (not read in
    full).
- *The two settings differ.* These are infinite-buffer, Riccati-based methods; Akar and Sohraby's finite-buffer method
  avoids D⁻¹ altogether by working on the pencil.
- *Survey and theory.* The survey of [Latouche & Nguyen 2018](https://arxiv.org/abs/1802.04355) (arXiv) describes
  algorithms for μ = 0 as much slower and uses group inverses for the zero eigenvalue in the theory. The zero-drift
  finite-buffer case is treated theoretically by [Ivanovs 2010](https://doi.org/10.1239/jap/1294170517) (not read in
  full).

**In the manufacturing literature we found no such step.**
- TG write the solution as e^{Λx}w and do not discuss the zero eigenvalue numerically.
- Tolio & Ratti solve by eigenvectors and leave dependent eigenvectors to future work.
- The recent Politecnico di Milano work that builds on them ([Magnanini 2023](https://doi.org/10.1016/j.jmsy.2023.04.006),
  read through a summary of its full text) reports no discussion of zero eigenvalues, balanced lines or conditioning
  of the building block.

**What can be claimed:**
1. **A transfer of known ideas to the manufacturing block.** Exact deflation of the conservation zero and the dichotomic
   Schur–Sylvester form are taken to the Tan–Gershwin block with operation-dependent boundary rates, where they are not
   used.
2. **The zero-mean-drift finite-buffer case, solved numerically.**
   - The deflated zero plus the Schur basis plus Van Loan integrals give n̄ to 4·10⁻⁹·N on identical machines.
   - This is the case that Akar & Sohraby and Kankaya & Akar exclude and that Tolio & Ratti's eigenvector method
     cannot represent.
   - We found no published finite-buffer algorithm that treats it numerically. That is an absence in our search, not a
     proof: the matrix-analytic finite-buffer methods (da Silva Soares & Latouche 2006) were not checked for it.
3. **The D⁻¹ (TG) formulation.** The deflation must preserve grading, and a pivoted Gauss transform does while an
   orthogonal one does not. This is a point about this formulation, which the pencil formulation avoids.
4. **The measured error model** of §1 and §5, and the verification suite.

**Not claimed:**
- the deflation as such;
- the dichotomic form;
- the Schur–Sylvester engine;
- the use of null vectors for the critical case.

## 7. Open points

- Size of the Jordan block at m = 0 (P3): stated, not proved here.
- Row-wise error analysis of the pivoted deflation (§2): evidence only.
- The excess on balance/41 (§1): first-order estimate exceeded by 50, cause not established.
- Whether the matrix-analytic finite-buffer methods handle m = 0 accurately: not checked.
- Extension to Tolio & Ratti's threshold model (several ranges, each with its own Λ_k). Inference: each range has its
  own conservation identity only if its generator conserves probability within the range. The instantaneous
  transitions at thresholds may break the per-range identity; to be checked before porting.
