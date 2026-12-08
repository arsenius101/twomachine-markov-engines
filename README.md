# twomachine-markov-engines

This is a personal project to improve my skills with Python and LLMs (mostly Claude), taking on an academic subject matter I know fairly well.

The purpose is to model numerical engines for the two-machine, one-buffer continuous-flow Markov models used as building blocks by
decomposition methods for manufacturing lines and networks: performance evaluation (throughput, buffer levels,
state probabilities) of production lines with unreliable machines and finite buffers, modelled as Markov fluid
queues.

These engines are used by [decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines), a
Colledani–Gershwin decomposition of serial and split/merge continuous-flow lines with general Markovian machines,
validated against a discrete-event simulator.

| module | model | reference | validation status |
|---|---|---|---|
| `bbsolver.py` | general Markovian machines, operation-dependent boundary rates | Tan & Gershwin (2009), IJPE 120, 327–339, doi 10.1016/j.ijpe.2008.05.022 (working paper ORC-381-07) | **Validated**: DES, paper figures, deterministic oracle, 12 326-block stress benchmark, ablation ([`validation/bbsolver`](validation/bbsolver/README.md)) |
| `trsolver.py` | general Markovian machines with generalised buffer thresholds (ranges, gaps, level jumps, control policies) | Tolio & Ratti (2018), IJPR 56, 926–949, doi 10.1080/00207543.2017.1420922 | **Partial**: exact references only (symmetries, agreement with `bbsolver`, paper Figs. 2–4); oracle and stress benchmark still missing ([Validation status](#validation-status)) |
| `numerics.py` | shared numerics: exact zero eigenvalues of each range, deflated dichotomic modes | — | through the two engines |

## Numerics

Both engines solve the published equations; the numerics differ from the papers. Every deviation is marked
"inference" in the code.
A worked, step-by-step introduction to the dichotomic form is in `docs/dichotomic-form-lecture.md`.
How bbsolver was tested, why, and what the results mean is explained for non-specialists in
`docs/bbsolver-validation-manual.md`.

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

  See `docs/trsolver-numerics.md` for why the two differ.

## Validation status

- **bbsolver** is validated in [`validation/bbsolver`](validation/bbsolver/README.md) against:
  - a discrete-event simulation and the figures of the Tan & Gershwin paper;
  - a deterministic discretised-level oracle (|ΔP| ≤ 3.5·10⁻¹¹ on reference blocks);
  - a literal transcription of the paper's formulas;
  - a random benchmark of 12 326 blocks (five random families plus 2 326 blocks produced by a decomposition);
  - a component-by-component ablation;
  - exact large blocks (lumpable construction) up to 1690 joint states.

  On identical machines, where the mean level is N/2 exactly, it is exact to about 4·10⁻⁹·N. The theory behind
  the numerics is in `docs/bbsolver-theory.md`, the comparison with the literature in
  `docs/positioning-bbsolver.md`.
- **trsolver** carries the same numerics, and its results so far rest on exact references:
  - symmetries and model identities;
  - agreement with `bbsolver`;
  - the shared-repairman example of Tolio & Ratti (Figs. 2–4 reproduced).

  On identical machines with thresholds the mean level is exact to 1.7·10⁻¹⁰·N, where the first version was off
  by up to 4.7·10⁻⁴·N. Further validation is needed and welcome:
  - an independent oracle for threshold and jump models;
  - a stress benchmark;
  - comparison on the paper's phase-type cases, whose fitted parameters are not published.

  See `docs/trsolver-numerics.md`, Sec. 5. Contributions from research groups working on these models are
  welcome.

## Use

Python ≥ 3.11, NumPy, SciPy. Tests: `python -m pytest` (warnings are errors).

Install as a dependency (top-level modules `bbsolver`, `trsolver`, `numerics`, `markovgen`):

```
pip install "twomachine-markov-engines @ git+https://github.com/arsenius101/twomachine-markov-engines@<commit>"
```

```python
import numpy as np
from bbsolver import solve_block
import trsolver as tr

mu_u, lam_u = np.array([1.0, 0.0]), np.array([[0, 0.05], [0.1, 0]])
mu_d, lam_d = np.array([1.0, 0.0]), np.array([[0, 0.05], [0.1, 0]])
print(solve_block(mu_u, lam_u, mu_d, lam_d, 20.0).PR)                           # Tan & Gershwin block
print(tr.solve_tr(tr.tg_model(mu_u, lam_u, mu_d, lam_d, 20.0, thresholds=(8.0,))).PR)
print(tr.solve_tr(tr.shared_repairman_model(100.0, 50.0, 0.05, 0.1, 1.0, 0.05, 0.1, 1.0)).PR)
```

## Licence

BSD 3-Clause, see `LICENSE`.
