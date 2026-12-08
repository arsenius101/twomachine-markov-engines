# twomachine-markov-engines

Two-machine, one-buffer continuous-flow Markov building blocks, as used by decomposition methods for
manufacturing lines and networks:

- `bbsolver.py`: Tan & Gershwin two-machine block with general Markovian machines and operation-dependent
  boundary rates (Tan & Gershwin 2009, IJPE, doi 10.1016/j.ijpe.2008.05.022). Verified numerics developed and
  validated in `arsenius101/split-merge-flowline` (tasks T1-T15, theory note `docs/bbsolver-theory.md` there).
- `trsolver.py`: Tolio & Ratti two-machine line with generalised thresholds (Tolio & Ratti 2018, IJPR,
  doi 10.1080/00207543.2017.1420922).

Status: private, work in progress (task T16: port of the bbsolver numerics to the threshold model).
Requirements: Python >= 3.11, NumPy, SciPy; tests with pytest (`python -m pytest`).
