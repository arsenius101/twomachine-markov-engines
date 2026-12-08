# Validation of bbsolver

Each folder is one study, with its own README (question, method, results, limits) and the scripts that
reproduce it. Results are committed under `results/`.

| folder | study | reference | main result |
|---|---|---|---|
| [`des_and_paper`](des_and_paper/README.md) | 14 blocks against a discrete-event simulation; 72 blocks against the figures of the TG paper | DES (stored estimates), paper figures | 27 of 28 estimates inside the DES 95 % interval; paper figures reproduced (2 reading notes) |
| [`des_power`](des_power/README.md) | detectable error of the simulation comparison: 100 runs on each of the 11 distinct blocks | DES | 5 runs detect (80 %) 0.2 – 1 % on P; with 100 runs no difference is significant, largest 0.04 % on P |
| [`large_state`](large_state/README.md) | accuracy and run time up to S = 1690 joint states | exact lumpable blocks | \|ΔP\| ≤ 8·10⁻¹⁵; at S = 1600 from 1 s to over a minute per block, set by the number of states that move the level |
| [`fd_oracle`](fd_oracle/README.md) | deterministic oracle: discretised buffer level + Richardson extrapolation | independent of bbsolver's method | \|ΔP\| ≤ 3.5·10⁻¹¹, \|Δn̄\|/N ≤ 9·10⁻¹⁰ on the reference blocks |
| [`naive_tg`](naive_tg/README.md) | literal transcription of the TG formulas (eigenvectors / expm), N = 1…10⁴, S = 4…400, near balance | oracle | bbsolver correct on 160/160 blocks; the literal method wrong or failing on 66/160 (eig), 65/160 (expm), some silently |
| [`drift_tau`](drift_tau/README.md) | the two heuristics: drift threshold and spectral cut τ | oracle | drift threshold 10⁻⁶ → 10⁻⁸; τ irrelevant inside the default rule |
| [`stress`](stress/README.md) | 10 000 random blocks (5 families, rates over 6 decades, N 0.1…10⁴, S up to 361) + 2 326 blocks produced by a decomposition | own diagnostics on all, oracle on 800 (720 with a trusted reference) | decomposition blocks all clean; on blocks with a trusted oracle \|ΔP\| has median ~10⁻¹² and max 4.7·10⁻⁸ (balance family) |
| [`failure_policy`](failure_policy/README.md) | when bbsolver warns or refuses; requalification of nearly balanced states; per-state drift threshold (in-sample + pre-registered hold-out) | oracle | formerly refused blocks solved to 10⁻¹⁴; per-state rule not adopted |
| [`ablation`](ablation/README.md) | bbsolver with one numerical component replaced at a time, on 4 606 blocks | full bbsolver, oracle | dichotomic form, Schur basis, Van Loan integrals and drift threshold each necessary; exposed and then verified the exact deflation of the conservation zero (n̄/N error on identical machines 5.3·10⁻⁴ → 3.7·10⁻⁹) |
| `../../tests/test_theory.py` | propositions of the theory note (`../../docs/bbsolver-theory.md`) | exact identities | hold to rounding on dense, Erlang, Z-heavy and identical-machine blocks |

Positioning against the literature: `../../docs/positioning-bbsolver.md`.

## Shared files

- `cases.py`: the TG example, the TG figure blocks, random multistate blocks, the blocks of
  `tests/test_bbsolver.py`; each a tuple (mu_u, lam_u, mu_d, lam_d, N).
- `stress/families.py`: the random block families; `stress/decomp_blocks.py` loads the 2 326 decomposition blocks
  (`stress/results/decomp_blocks.npz`).
- `fd_oracle/fd_oracle.py`: the oracle; `naive_tg/naive_tg.py`: the literal TG transcription;
  `ablation/ablate.py`: bbsolver with switchable components. None of these is used by bbsolver.
- Oracle results are cached in `drift_tau/results/oracle_cache.pkl` and `failure_policy/results/oracle_cache.pkl`
  (Python pickles written by the scripts here; delete them to recompute, about 6 minutes each).
- `ablation/results/ablation.csv` (7 MB) is not committed; `run_ablation.py` regenerates it.

Scripts are run from the repository root, e.g. `python validation/bbsolver/stress/run_stress.py A B`. Run times
are given in each README (from seconds to about an hour on 2 cores). The tests in `../../tests/` check the main findings in seconds,
for every study except `des_power` and `large_state`, which have no test file.

## Origin: the decomposition project

bbsolver was developed as the building block of a Colledani–Gershwin decomposition of serial and split/merge
continuous-flow lines (multi-material, with a discrete-event simulator, pyDEScont, as reference). That code is not
in this repository. Some READMEs refer to its validation suites, which were re-run after each change to bbsolver:

| suite | content |
|---|---|
| 1, 2, 3, 7 | two-machine blocks against the DES and the TG figures: here in `des_and_paper` |
| 4 | serial lines: Levantesi cases 1–6 (Colledani & Gershwin 2013, Tables 2–3), CG Sec. 8 lines 1–2 |
| 5 | a three-machine diagnostic line |
| 6 | Erlang (phase-type) lines, CG Table 8 |
| 8, 9 | split/merge trees from a master's thesis (Bolognesi & Laudi 2012) and 12 random trees |
| 10 | multi-material lines |

The blocks that the decomposition solved on suites 4, 5, 6, 8, 9, 10 are the 2 326 decomposition blocks of
`stress/results/decomp_blocks.npz`. "Unchanged on suites 1–10" in a README means that every table of those
suites was identical at the printed precision after the change.

Dates in the READMEs (2026-12) mark when a study was run or rerun. Two changes of bbsolver are referred to by
name: the drift threshold moving from 10⁻⁶ to 10⁻⁸ (`drift_tau`), and the exact-deflation fix, i.e. the exact
removal of the zero eigenvalue of flow conservation with equilibrated closure columns (`ablation` §4).
