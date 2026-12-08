# twomachine-markov-engines

Two-machine, one-buffer continuous-flow Markov building blocks, as used by decomposition methods for
manufacturing lines and networks:

- `bbsolver.py`: Tan & Gershwin two-machine block with general Markovian machines and operation-dependent
  boundary rates (Tan & Gershwin 2009, IJPE, doi 10.1016/j.ijpe.2008.05.022). Verified numerics developed and
  validated in `arsenius101/split-merge-flowline` (tasks T1-T15, theory note `docs/bbsolver-theory.md` there).
- `trsolver.py`: Tolio & Ratti two-machine line with generalised thresholds (Tolio & Ratti 2018, IJPR,
  doi 10.1080/00207543.2017.1420922).

Status: private, work in progress.

- Task T16 (done): the bbsolver numerics ported to the threshold model, see `docs/T16-trsolver.md`.
  Exact zeros of each range deflated (one per closed class of the interior chain), drift threshold 1e-8 with
  requalification, null-vector closure with mass-aware column scales. At zero mean drift with thresholds
  (identical machines, TR's shared-repairman example), n̄ is exact to 1.7e-10 N, where the solver as received
  was off by up to 4.7e-4 N and refused valid models.
- `numerics.py`: shared numerics (conservation vectors, deflated dichotomic modes).
- `validation/closure_comparison.py`: the closures compared on exact references.
- `docs/dichotomic-form-lecture.md`: worked introduction to the dichotomic form and the spectral cut, with small examples.
Requirements: Python >= 3.11, NumPy, SciPy; tests with pytest (`python -m pytest`).
