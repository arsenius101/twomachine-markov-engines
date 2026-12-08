# Deterministic oracle for the two-machine block

Status: 2026-12-07. Scope: numerical verification of `bbsolver.solve_block`.
This document is written to be the base of the "verification" section of a paper on
bbsolver. Every statement is either measured here (with the script that produces it) or
marked *inference*.

## 1. Why a deterministic oracle

bbsolver had been checked against two stochastic references: the DES of the decomposition project (pyDEScont,
5 replicates of 10^6 time units) and the event-driven simulation in `tests/oracle.py`. Both
can only show that the error is below their confidence half-width, about 5·10^-4 to 2·10^-3
on P and 10^-3 on the boundary probabilities (suites 1-3, 7 of the decomposition project, see `../README.md`). A
referee can correctly object that such tests do not distinguish an exact solver from one
with errors of 10^-4.

An *oracle*, in the software-testing sense, is an independent source of the correct answer.
The one built here is deterministic: it converges to the exact solution of the same model as
a discretisation parameter h goes to 0, and its own error is measured. The comparison then
has no statistical noise, and the tolerance is set by the measured accuracy of the oracle.

## 2. Model (shared with bbsolver)

Tan & Gershwin (TG, ORC-381-07, Sec. 3 and 5):

- Mu and Md are continuous-time Markov chains with generators λ_u, λ_d and processing rates
  μu_i ≥ 0, μd_j ≥ 0;
- for 0 < X < N the buffer level moves with slope d_ij = μu_i − μd_j;
- at X = 0 with d_ij < 0, Md is starved and produces at μu_i; at X = N with d_ij > 0, Mu
  is blocked and produces at μd_j;
- operation-dependent transitions (CG eq. 1, TG Sec. 5): a machine slowed by the factor
  f = (actual rate)/(maximum rate) has all its transition rates multiplied by f; f = 0
  freezes it. Option: time-dependent transitions (f ignored).

This definition is the only thing the oracle and bbsolver share.

## 3. The discretised chain

*Inference (standard construction, not in TG).* The level is restricted to the lattice
x_n = n h, n = 0..M, h = N/M. The state is (i, j, n), S·(M+1) states with S = I_u·I_d.

| transition | rate | where |
|---|---|---|
| (i,j,n) → (i,j,n+1) | d_ij / h | d_ij > 0, n < M |
| (i,j,n) → (i,j,n−1) | −d_ij / h | d_ij < 0, n > 0 |
| Mu: i → i' | λ_u[i,i'] | n < M |
| Mu: i → i' | λ_u[i,i'] · min(1, μd_j/μu_i) | n = M |
| Md: j → j' | λ_d[j,j'] | n > 0 |
| Md: j → j' | λ_d[j,j'] · min(1, μu_i/μd_j) | n = 0 |

The slow-down factor differs from 1 only where the machine is actually slowed, so it can be
applied to every state of the boundary cell. Throughput: rate out of the buffer = μd_j, except
μu_i at n = 0 when d_ij < 0; rate in = μu_i, except μd_j at n = M when d_ij > 0. Mean level:
Σ p(n) n h.

Properties (the first is exact, the others are *inference*, confirmed by the measurements in §5):

1. **Exact flow conservation.** In steady state the flux of up-jumps equals the flux of
   down-jumps, hence TH_up = TH_down in the discrete chain. Measured: |TH_up − TH_down| ≤
   8·10^-14, which is round-off of the linear solve.
2. **Same mean drift, vanishing diffusion.** Between machine transitions the level moves with
   mean speed d_ij, as in the fluid model, and a variance of order |d_ij| h per unit time. It
   is an upwind first-order discretisation of the transport term of the TG equations, so the
   error is expected O(h).
3. **Boundary layer O(h).** A boundary cell holds mass that the fluid model leaves at once
   (e.g. d_ij > 0 at n = 0 has probability 0 in TG, O(h) here). This is the slowest-converging
   part of the oracle (§5.3).

Solution: p Q = 0, Σ p = 1, by sparse LU (`scipy.sparse.linalg.spsolve`). One unknown (the
state with the largest exit rate) is fixed to 1 and its balance equation dropped, then p is
normalised; this keeps the matrix sparse (a normalisation row of ones would be dense and fill the
LU factors). Residuals ‖pQ‖_∞ ≤ 4·10^-14.

Code: [`fd_oracle.py`](fd_oracle.py). It imports nothing from bbsolver and re-implements the
joint generator and CG eq. 1.

## 4. Extrapolation

Each block is solved at M0, 2M0, 4M0, 8M0 (M0 = 200). *Assuming* an expansion
f(h) = f* + c1 h + c2 h² + O(h³), two Richardson steps are applied:

    R1(M)  = 2 f(2M) − f(M)               O(h) removed, three values
    R2     = (4 R1(4M) − R1(2M)) / 3      O(h²) removed

The assumption is checked, not taken for granted: for every block the measured order
q = log2(|f(2M0) − f(4M0)| / |f(4M0) − f(8M0)|) is reported for f (expected 1) and for R1
(expected 2). The error estimate of the oracle is |R2 − R1(4M0)|. It is conservative, because
it is the error of R1 rather than of R2.

## 5. Results

Blocks: the 11 distinct blocks already compared with the DES (TG example with μu = 0.9, 1.0
(Z states), 1.2; TG Fig. 12 corner cases with Erlang failures; three random 5×4 blocks with
partial rates and Z states; two-state block with equal rates; three-state block with partial
rates), plus the three-state block with time-dependent transitions. The definitions are in
`validation/cases.py` and `tests/test_bbsolver.py`.

Full table: [`results/fd_oracle_vs_bbsolver.md`](results/fd_oracle_vs_bbsolver.md) (CSV next to it).

### 5.1 Summary

| quantity | max \|bbsolver − oracle\| over 12 blocks | oracle error estimate | DES 95 % half-width (for comparison) |
|---|---|---|---|
| P | 3.5·10^-11 | 2·10^-9 – 2.5·10^-8 | 5·10^-4 – 2.4·10^-3 |
| n̄ / N | 9.0·10^-10 | | 2·10^-3 – 1.4·10^-2 |
| P(X = 0) | 1.8·10^-7 | | |
| P(X = N) | 5.3·10^-8 | | |
| any state probability (p0, pN, π_u, π_d) | 2.0·10^-7 | 5·10^-8 – 4·10^-6 | |

- Measured orders: 1.00 for f and 1.99–2.01 for R1 in all 12 blocks, i.e. the assumed
  expansion holds.
- In every block the largest state-probability difference is below the oracle's own error
  estimate (ratio ≤ 0.06).
- The agreement on P is 4–7 orders of magnitude tighter than the DES confidence intervals.

### 5.2 Convergence figure

![convergence](results/convergence.png)

`|P_oracle(M) − P_bbsolver|` versus h for four blocks. Left: raw oracle, slope 1. Right: after
one Richardson step, slope 2. The straight lines down to 10^-9 show that the oracle converges
*to bbsolver's value*: if bbsolver were off by δ, the right panel would flatten at δ.
Data: `results/convergence.csv`.

### 5.3 Where the residual difference sits

The largest residual (2·10^-7, `multistate_0`) is in p0 of a joint state with d > 0 at the
empty buffer. Its exact TG value is 0, and bbsolver returns 0. The oracle gives it an O(h)
boundary-layer mass, which shrinks by a factor of about 7 when M0 doubles (1.5·10^-6 at M0 = 100,
2.0·10^-7 at M0 = 200). The difference is therefore the oracle's error, not bbsolver's.

### 5.4 Cost

bbsolver: 1–10 ms per block. Oracle: 0.06–0.17 s for the four grids (up to 32 020 states on the
finest grid); the cost grows linearly with the number of states (256 020 states in 0.6 s,
0.3 GB). The oracle is a verification tool, not a replacement for bbsolver.

## 6. What this shows, and what it does not

Shows:
- bbsolver solves the TG model to at least 10^-10 on P and n̄/N, and to the oracle's
  resolution (≤ 2·10^-7) on boundary and state probabilities, on blocks that include Z states,
  partial rates, Erlang machines and both transition modes;
- the earlier DES agreement (21/22 values inside the CI) was not hiding a small systematic
  error.

Does not show:
- **model fidelity.** If bbsolver and the oracle both misread the TG model in the same way,
  the oracle cannot see it. The DES (a separately written simulator of the same physical
  system) and the reproduction of the TG figures remain the evidence for that;
- **robustness at extremes.** These 12 blocks have N ≤ 17 and well-separated capacities. Long
  buffers, nearly balanced capacities (the drift threshold `DRIFT_TOL`) and large state spaces
  are covered by the literal-TG study, the stress benchmark and the heuristics study, which use this
  oracle as ground truth. Expected difficulty there: the oracle needs h small compared with the
  slowest decay length of the interior solution, so very long buffers or stiff blocks
  need many cells;
- **convergence proof.** Convergence of the discretised chain is shown empirically (measured
  orders), not proved. I do not know a reference that proves it for finite-buffer fluid queues
  with operation-dependent boundary rates. A referee may ask for one: to be searched in the
  matrix-analytic literature (Soares & Latouche 2006, Perf. Eval. 63, is the closest
  reference I know).

## 7. Reproduce

```bash
python validation/bbsolver/fd_oracle/run_fd_oracle.py 200      # tables, ~2 s
python validation/bbsolver/fd_oracle/plot_convergence.py       # figure, ~5 s
python -m pytest tests/test_fd_oracle.py              # 11 tests, ~2 s (coarser grids, M0 = 50)
```

The tests assert |bbsolver − oracle limit| ≤ 10 × (oracle error estimate) + 10^-9, on all
scalar and per-state outputs, for every block of `tests/test_bbsolver.py`. They also assert
the measured orders (1 and 2), exact flow conservation and unit mass of the discrete chain.

## 8. Draft text for the paper (verification section)

> *Deterministic verification.* Statistical comparisons with simulation cannot resolve errors
> below the confidence half-width (here 10^-3). We therefore built an independent reference:
> the buffer level is discretised on a lattice of step h = N/M, which turns the block into a
> finite Markov chain with upwind level transitions and the operation-dependent boundary rates
> of the fluid model. The chain conserves flow exactly, and its stationary distribution
> converges to the fluid solution with order one in h. Two Richardson extrapolation steps over
> M = 200…1600 give a reference with estimated error 10^-8 on the production rate, and the
> measured orders (1.00 and 2.00) confirm the assumed error expansion. On twelve blocks with up
> to 20 joint states, Z states, partial processing rates and Erlang failure/repair times, the
> proposed solver agrees with the reference to 3.5·10^-11 on the production rate, 9·10^-10 on
> the normalised mean level, and within the reference's own error (≤ 2·10^-7) on every
> boundary and state probability (Table X, Fig. Y).

## 9. Open work

- Not pursued: a closed form of the two-state block with operation-dependent failures
  (Gershwin & Schick 1980; Wijngaard 1979), as a second, analytic reference.
- Done since: the oracle is the ground truth of the literal-TG study (`../naive_tg`), the stress
  benchmark (`../stress`) and the heuristics study (`../drift_tau`).

## References

- Tan, B., Gershwin, S. B. (2007). ORC-381-07, MIT Operations Research Center (TG).
- Colledani, M., Gershwin, S. B. (2011/2013). Annals of Operations Research (CG), eq. 1.
- Richardson, L. F. (1911). The approximate arithmetical solution by finite differences of
  physical problems. *Phil. Trans. R. Soc. A* 210 (extrapolation).
- da Silva Soares, A., Latouche, G. (2006). Matrix-analytic methods for fluid queues with
  finite buffers. *Performance Evaluation* 63, 295–314 (as cited in TG).
