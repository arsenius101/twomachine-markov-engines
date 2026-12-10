# twomachine-markov-engines

Exact, numerically robust solvers for the **two-machine, one-buffer continuous-flow Markov model**: the
building block of decomposition methods for production lines with unreliable machines and finite buffers.

Given two machines described as continuous-time Markov chains (one processing rate per state) and a buffer of
capacity N, the solvers return the throughput, the mean buffer level, the probabilities of empty and full buffer
and the full joint state distribution. The model is a finite-buffer Markov fluid queue.

**Who it is for:** researchers and students working on performance evaluation of manufacturing systems who
need a reliable two-machine block: to build or test a decomposition method, to check a simulator, or to see
where an analytical model is exact and fast and where simulation is the better tool.

This is a personal project, started to improve my skills with Python and LLMs (mostly Claude) on an academic
subject I know fairly well. Its spirit is practical, not academic: give researchers and students in this field
tools they can build on (with the help of LLMs too), and a clearer sense of how far analytical models can go and
what is better left to simulators.

[![tests](https://github.com/arsenius101/twomachine-markov-engines/actions/workflows/tests.yml/badge.svg)](https://github.com/arsenius101/twomachine-markov-engines/actions/workflows/tests.yml)

## Install

```
pip install twomachine-markov-engines
```

Python ≥ 3.12, NumPy ≥ 2.5, SciPy ≥ 1.18. The import name is `tm_markov_engines`.

```python
import numpy as np
from tm_markov_engines import solve_block, trsolver as tr

# two identical two-state machines: speed 1 when up, 0 when down; failure rate 0.05, repair rate 0.1
mu = np.array([1.0, 0.0])
lam = np.array([[0.0, 0.05], [0.1, 0.0]])

s = solve_block(mu, lam, mu, lam, N=20.0)              # Tan & Gershwin block
print(s.PR, s.nbar, s.p_empty, s.p_full)

print(tr.solve_tr(tr.tg_model(mu, lam, mu, lam, 20.0, thresholds=(8.0,))).PR)           # with a buffer threshold
print(tr.solve_tr(tr.shared_repairman_model(100.0, 50.0, 0.05, 0.1, 1.0, 0.05, 0.1, 1.0)).PR)
```

## Engines

| module | model | reference | validation status |
|---|---|---|---|
| `tm_markov_engines.bbsolver` | general Markovian machines, operation-dependent boundary rates | Tan & Gershwin (2009), IJPE 120, 327–339, doi 10.1016/j.ijpe.2008.05.022 (working paper ORC-381-07) | **Validated**: DES, paper figures, deterministic oracle, 12 326-block stress benchmark, ablation ([`validation/bbsolver`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/validation/bbsolver/README.md)) |
| `tm_markov_engines.trsolver` | general Markovian machines with generalised buffer thresholds (ranges, gaps, level jumps, control policies) | Tolio & Ratti (2018), IJPR 56, 926–949, doi 10.1080/00207543.2017.1420922 | **Partial**: exact references only (symmetries, agreement with `bbsolver`, paper Figs. 2–4); oracle and stress benchmark still missing ([Validation status](#validation-status)) |
| `tm_markov_engines.numerics` | shared numerics: exact zero eigenvalues of each range, deflated dichotomic modes | — | through the two engines |
| `tm_markov_engines.markovgen` | generators of continuous-time Markov chains | — | through the two engines |

The engines are used by [decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines), a
Colledani–Gershwin decomposition of serial and split/merge continuous-flow lines, validated against a
discrete-event simulator.

## Solver or simulation?

bbsolver gives the exact value of the model; a simulation gives an estimate with a confidence interval. On one
processor core, against a simulation of 5 runs of 10⁶ time units
([validation manual](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/bbsolver-validation-manual.md), Sec. 4.11):

| block | joint states | states where the level moves | bbsolver | simulation | CI of the simulation on P |
|---|---|---|---|---|---|
| failure modes | 100 | 19 | 0.04 s | 15 s | ± 0.11 % |
| failure modes | 1600 | 79 | 0.9 s | 15 s | ± 0.30 % |
| random | 400 | 287 | 1.0 s | 88 s | ± 0.82 % |
| random | 1600 | 1262 | 74 s | 177 s | ± 0.38 % |

The cost is driven by the number of joint states in which the buffer level moves (the two machines have
different speeds), not by the total number of states. With a few hundred moving states the solver is orders of
magnitude faster than a simulation of comparable precision; past about a thousand moving states the two become
comparable, and the simulation is the simpler tool if an estimate is enough.

## Numerics

Both engines solve the published equations; the numerics differ from the papers. Every deviation is marked
"inference" in the code.
A worked, step-by-step introduction to the dichotomic form is in
[`docs/dichotomic-form-lecture.md`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/dichotomic-form-lecture.md).
How bbsolver was tested, why, and what the results mean is explained for non-specialists in
[`docs/bbsolver-validation-manual.md`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/bbsolver-validation-manual.md).

- **Ordered Schur form + Sylvester equation, dichotomic form.** Decaying modes are anchored at the lower end of
  each range and growing modes at the upper end, so no exponential exceeds e² whatever the buffer size. No
  eigenvector matrix is formed, so defective dynamics are handled: identical or balanced machines, and
  phase-type machines with repeated rates. Known for Markov fluid queues: Akar & Sohraby (2004), J. Appl. Prob.
  41, 557–569; Kankaya & Akar (2008), Stoch. Models 24, 425–450.
- **Van Loan integrals.** Valid for singular and defective blocks (Van Loan 1978, IEEE TAC 23, 395–404).
- **Exact deflation of the zero eigenvalues of flow conservation.** Each closed class of the interior chain gives
  a known left null vector; these zeros are removed exactly before the Schur form, by a pivoted Gauss transform
  that keeps graded matrices graded. Computed numerically instead, a zero is off by √(eps‖Λ‖) at zero mean drift.
  The single-zero case is also in Akar & Sohraby (2004, App. B) for the finite-buffer fluid queue, which assumes a
  non-zero mean drift.
- **Drift threshold and requalification.** Nearly balanced states (|μu − μd| ≤ 10⁻⁸·scale) are treated as
  zero-drift, unless that would leave no filling (or no draining) state.
- **Closures.**
  - `bbsolver`: least squares with equilibrated columns.
  - `trsolver`: null vector of the threshold equations with mass-aware column scales.

  See [`docs/trsolver-numerics.md`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/trsolver-numerics.md)
  for why the two differ.

## Validation status

- **bbsolver** is validated in [`validation/bbsolver`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/validation/bbsolver/README.md) against:
  - a discrete-event simulation and the figures of the Tan & Gershwin paper;
  - a deterministic discretised-level oracle (|ΔP| ≤ 3.5·10⁻¹¹ on reference blocks);
  - a literal transcription of the paper's formulas;
  - a random benchmark of 12 326 blocks (five random families plus 2 326 blocks produced by a decomposition);
  - a component-by-component ablation;
  - exact large blocks (lumpable construction) up to 1690 joint states.

  On identical machines, where the mean level is N/2 exactly, it is exact to about 4·10⁻⁹·N. The theory behind
  the numerics is in [`docs/bbsolver-theory.md`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/bbsolver-theory.md),
  the comparison with the literature in
  [`docs/positioning-bbsolver.md`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/positioning-bbsolver.md).
- **trsolver** carries the same numerics, and its results so far rest on exact references:
  - symmetries and model identities;
  - agreement with `bbsolver`;
  - the shared-repairman example of Tolio & Ratti (Figs. 2–4 reproduced).

  On identical machines with thresholds the mean level is exact to 1.7·10⁻¹⁰·N, where the first version was off
  by up to 4.7·10⁻⁴·N. Further validation is needed and welcome:
  - an independent oracle for threshold and jump models;
  - a stress benchmark;
  - comparison on the paper's phase-type cases, whose fitted parameters are not published.

  See [`docs/trsolver-numerics.md`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/docs/trsolver-numerics.md),
  Sec. 5. Contributions from research groups working on these models are welcome.

## Development

```
git clone https://github.com/arsenius101/twomachine-markov-engines.git
cd twomachine-markov-engines
python -m pip install -e ".[test]"
python -m pytest            # warnings are errors
```

The validation studies (`validation/`) are not part of the installed package; they run from the repository.

## Citing

If you use the engines in your work, please cite the papers of the models (Tan & Gershwin 2009; Tolio & Ratti
2018) and this software; citation data are in
[`CITATION.cff`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/CITATION.cff)
("Cite this repository" on GitHub).

## Licence

BSD 3-Clause, see [`LICENSE`](https://github.com/arsenius101/twomachine-markov-engines/blob/main/LICENSE).
