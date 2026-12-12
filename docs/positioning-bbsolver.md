# Positioning of bbsolver in the literature

Status: 2026-12-07. Scope: which published methods solve the two-machine, one-buffer Markovian
continuous-flow (fluid) model, how they handle the numerical difficulties that bbsolver addresses, and
what remains specific to bbsolver. Base of the "related work" section of a paper and of the claims that
the bbsolver documentation may make.

## Main conclusion

The numerical core of bbsolver is not new. Writing the finite-buffer solution with the decaying modes
anchored at the empty boundary and the growing modes anchored at the full boundary, so that only
exponentials of stable matrices are evaluated, was published for Markov fluid queues by
[Akar 2004](https://doi.org/10.1239/jap/1082999086). Computing that split by an ordered Schur factorisation
and block-diagonalising with a Sylvester equation, with boundary generators allowed to differ from the
interior one and zero-drift states eliminated algebraically, was published by
[Kankaya 2008](https://doi.org/10.1080/15326340802232285) for fluid queues with several thresholds. That is
the structure of bbsolver. What we did not find in the manufacturing papers on the Tan and Gershwin model
that we read, and what the queueing papers we read exclude by assumption, is the case of **zero mean drift**
(balanced capacities, identical machines), where Λ has a double zero eigenvalue and is defective; bbsolver
handles it, and the literal-TG and failure-policy studies quantify it.

## Manufacturing literature: the Tan–Gershwin model and its successors

The general two-stage Markovian continuous-flow model with operation-dependent boundary rates is
[Tan 2009](https://doi.org/10.1016/j.ijpe.2008.05.022), with the modelling of a range of systems
(phase-type, multiple up/down states, machines in series and parallel) in
[Tan 2009](https://doi.org/10.1007/s10479-009-0612-6), printed in Annals of OR 182 (2011). The methodology
paper writes the interior density as e^{Λx}w and gives the closure equations, but says nothing of how
e^{ΛN} or the integrals are evaluated, of numerical stability, or of the equal-rate case beyond "the
submatrices can be written similarly"; its author manuscript keeps the equation numbers of the working paper
ORC-381-07 (eqs. 11, 25, 38, 44, 46, 47, 48), so the references in `tm_markov_engines/bbsolver.py` (and in `pseudo.py` of
[decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines)) hold for the published version. One apparent misprint (to be checked against the published version of Tan 2009
before it is stated elsewhere): the full-buffer rate ψ^u is written with λ^d where λ^u seems to be meant; bbsolver
uses λ^u.

[Tolio 2018](https://doi.org/10.1080/00207543.2017.1420922) generalise the block to buffer ranges separated
by thresholds, with instantaneous state changes at a threshold and operation- or time-dependent transitions,
and solve each range by eigenvectors of the same matrix Λ. Their Appendix 1 scales each mode by its own
largest exponent over the range, which anchors each mode at the end where its exponential is at most one:
the anchoring idea in eigenvector form. They state that the method is numerically more accurate than earlier
ones and handles 400 joint states in under 4 s, but it requires independent eigenvectors, and they regard
dependent eigenvectors as rare, leaving generalised eigenvectors or state lumping as possibilities to be
studied. They do not cite the queueing papers below. Other two-machine continuous-flow methods in this
community take different routes: homotopy continuation (Tolio 2011, SMMSO proceedings, not checked here),
matrix-analytic techniques for the subsystems of a decomposition
([Bierbooms 2012](https://doi.org/10.1080/0740817X.2012.668263) (not read in full)), and models with both
operation- and time-dependent failure modes ([Matta 2015](https://doi.org/10.1080/00207543.2015.1085654)
(not read in full)). The decomposition that uses these engines
([decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines)) builds on
[Colledani 2011](https://doi.org/10.1007/s10479-011-0961-9), which uses the Tan–Gershwin block.

## Queueing literature: stable solutions for finite-buffer fluid queues

Spectral expansions with one anchor are known to be ill-conditioned for finite buffers. The classical
manufacturing-oriented model of [Mitra 1988](https://doi.org/10.2307/1427040) (not read in full) solves
producers and consumers coupled by a buffer by spectral expansion, and the finite-buffer extension of the
telecom model by [Tucker 1988](https://doi.org/10.1109/26.2773) (not read in full) is the one whose
coefficient system [Akar 2004](https://doi.org/10.1239/jap/1082999086) call ill-conditioned because it mixes
growing and decaying terms.

Akar and Sohraby replace it by an additive decomposition into a zero, a stable and an antistable part and
write the solution as a constant term plus a stable part anchored at 0 and an antistable part anchored at B
(their eq. 12). Their forward–backward closure stays near machine precision for B up to 10⁴ and up to 861
states, whereas a forward-only scheme similar to Tucker's degrades with B and fails at B = 10⁴. Their model
uses one generator everywhere (no boundary-dependent rates), assumes every state has nonzero drift and does
not study zero mean drift; repeated or defective eigenvalues are not discussed, and no software is released.

[Kankaya 2008](https://doi.org/10.1080/15326340802232285) extend this to several regimes with thresholds.
Generators at the thresholds and at the terminal boundaries may differ from the interior ones, which covers
operation-dependent boundary rates as a special case; zero-drift states are eliminated as
f_z = −f_n Q_nz Q_zz⁻¹ (as in Tan and Gershwin); the numerical engine is the ordered real Schur form followed
by block-diagonalisation through Sylvester equations, with each regime's solution written with stable
exponentials only, anchored at the regime's two ends. They exclude zero mean drift (their assumption A6,
because it gives a double zero eigenvalue) and treat it only as a limit in an example. MATLAB programs are
stated to be publicly available.

The matrix-analytic school gives another family of stable algorithms for finite buffers:
[da Silva Soares 2006](https://doi.org/10.1016/j.peva.2005.02.002) (not read in full) through the
connection with quasi-birth-and-death processes, and
[Ahn 2005](https://doi.org/10.1007/s11134-005-6966-9) (not read in full) through finite QBDs obtained by a
stochastic discretisation that converges to the fluid model, a construction close in spirit to the
deterministic oracle of `validation/bbsolver/fd_oracle`. [Sericola 2001](https://doi.org/10.1023/a:1010962516045)
(not read in full) treats a finite buffer driven by a Markovian queue. Whether these methods handle zero mean
drift and boundary-dependent generators in their finite-buffer form was not checked here. One theoretical
paper does treat the null-drift case with transitions that differ at the empty and full buffer,
[Sakuma 2010](https://doi.org/10.1007/s11134-010-9169-y) (not read in full), in matrix-exponential form for
the asymptotics of the loss rate; it is not a numerical method. A public toolbox of fluid-queue solvers exists
in [Horvath 2017](https://doi.org/10.4108/eai.25-10-2016.2266400) (not read in full); whether it covers
finite buffers with boundary-dependent rates was not checked.

## What survives as contribution

| element of bbsolver | status in the literature | claim that holds |
|---|---|---|
| dichotomic form (growing modes anchored at N, only stable exponentials) | Akar 2004; Kankaya 2008; per-mode scaling in Tolio 2018 | none as a method; cite them |
| ordered Schur + Sylvester block-diagonalisation | Kankaya 2008 | none as a method; cite it |
| boundary-dependent rates (operation-dependent ψ) | Tan 2009; boundary generators in Kankaya 2008 | none |
| zero-drift states eliminated algebraically | Tan 2009; Kankaya 2008 | none |
| **defective Λ: zero mean drift (identical or balanced machines) and repeated phase rates (Erlang)** | excluded by Kankaya 2008 (A6) and not studied by Akar 2004; Tolio 2018 requires independent eigenvectors; not discussed by Tan 2009 (in the versions read in full, see Coverage) | solved and verified (the literal-TG study, the stress benchmark, ablation): the eigenvector variant fails on 30 % of Erlang blocks, bbsolver on none; identical machines n̄ = N/2 within 3.7·10⁻⁹ N after the exact-deflation fix |
| exact deflation of the zero eigenvalue of flow conservation (left null vector u = μu − μd, pivoted Gauss transform) | published for the finite-buffer pencil by Akar 2004 (App. B, orthogonal transforms, m ≠ 0 assumed); shift technique for the critical case in the Riccati / QBD literature (Guo 2007; Bini 2006; He 2002); not found in the manufacturing papers we searched (see Coverage; an absence of results, not a proof) | transfer to the TG block; the grading-preserving (Gauss) variant is specific to the D⁻¹ formulation; see `docs/bbsolver-theory.md` §6 |
| Van Loan integrals for singular / defective blocks | Van Loan 1978 (method); not found used in this setting in the papers we searched | shown necessary by the ablation: the A⁻¹ closed forms are undefined on all 400 identical-machine blocks |
| least-squares closure on all boundary rows, columns equilibrated | ours (inference) | an implementation choice; after the exact-deflation fix it agrees with TG's square closure on every set (ablation) |
| nearly-zero drifts: threshold with a measured two-branch error, requalification (a per-state threshold was tested and dropped) | not found in the papers we searched | the analysis appears new to us (the heuristics study, failure-policy study); not established beyond our search |
| verification: deterministic oracle, literal baseline, 12 326-block stress test incl. decomposition blocks, failure policy | the queueing papers read in full verify by residuals or simulation on a few cases | the evidence here covers more cases than the verification reported in those papers; no claim about the papers we did not read in full |
| open, tested implementation for the manufacturing model | Kankaya–Akar MATLAB programs (telecom model); none found for the Tan–Gershwin model | this repository: an open reference implementation for the TG model |

## Consequences for the documentation and the paper

- Wherever the reformulation is presented, cite Akar 2004 and Kankaya 2008 for the dichotomic form and the
  Schur–Sylvester engine, and present bbsolver as their application to the Tan–Gershwin model, extended to zero
  mean drift (as the root README, the theory note and the ablation README do).
- A methods paper cannot rest on the reformulation. What can carry one: the zero-mean-drift case (common in
  manufacturing; excluded by the queueing papers we read), the treatment of nearly balanced capacities, and the verification
  methodology. The ablation therefore includes a Kankaya–Akar-style variant (Schur + Sylvester,
  closed-form integrals) and a Tolio–Ratti-style variant (eigenvectors with per-mode scaling), to show
  exactly which ingredient handles the zero-mean-drift case (`validation/bbsolver/ablation`): the Schur
  basis and the Van Loan integrals carry the defective case; the ablation also exposed an inaccurate zero
  eigenvalue of flow conservation, repaired by an exact deflation (exact-deflation fix).
- Bridging the two communities may be useful: the manufacturing papers we read (e.g. Tolio 2018) do not cite the queueing results; this was not checked for the other manufacturing papers.

## Coverage

Read in full: Akar 2004 (author copy), Kankaya 2008 (author copy), Tolio 2018, the author
manuscript of Tan 2009 (IJPE). The other papers are cited from their records and abstracts and are marked;
Tolio 2011 (SMMSO proceedings) and Tolio & Ratti 2013 were not found as records. Searches did not find a
manufacturing paper that uses the Schur-based methods; that is an absence in this search, not a proof.
