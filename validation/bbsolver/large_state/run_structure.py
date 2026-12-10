"""What makes a large block expensive: how the machines jump, or how often the level moves?

Two kinds of machine, each with n states:
- jumps "random": random generator, each state can reach many others (as family "moderate" of
  run_large_state.py);
- jumps "modes": one working state and n - 1 failure modes; only working <-> mode (sparse).
Two kinds of processing rates:
- "many": drawn from {0, 0.6, 0.9, 1.0, 1.3}, so most joint states change the buffer level;
- "one": a single state produces (1.1 upstream, 1.0 downstream), all others 0.
The four combinations are timed with the same N = 100. A joint state "moves the level" if the two processing
rates differ; the others (set Z of Tan & Gershwin) are eliminated algebraically before the differential part.

Usage: OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_structure.py
Writes results/structure.csv. About 5 minutes.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from run_large_state import RES, random_block, timed  # noqa: E402  (also sets the import path)
from tm_markov_engines.markovgen import generator_from_rates  # noqa: E402


def mode_chain(n, p_total, rng):
    """Generator of one working state (index 0) and n - 1 failure modes."""
    R = np.zeros((n, n))
    R[0, 1:] = p_total * rng.dirichlet(np.ones(n - 1))
    R[1:, 0] = 10.0 ** rng.uniform(np.log10(0.05), np.log10(0.2), n - 1)
    return generator_from_rates(R)


def block(jumps, speeds, n, N=100.0):
    mu_u, lam_u, mu_d, lam_d, _ = random_block("moderate", n, 0)
    if jumps == "modes":
        rng = np.random.default_rng([7, n])
        lam_u, lam_d = mode_chain(n, 0.01, rng), mode_chain(n, 0.01, rng)
    if speeds == "one":
        mu_u, mu_d = np.zeros(n), np.zeros(n)
        mu_u[0], mu_d[0] = 1.1, 1.0
    return mu_u, lam_u, mu_d, lam_d, N


def main():
    with open(os.path.join(RES, "structure.csv"), "w", newline="") as fh:
        w = None
        for n in (20, 40):
            for jumps in ("random", "modes"):
                for speeds in ("many", "one"):
                    b = block(jumps, speeds, n)
                    s, sec = timed(b)
                    moving = int((b[0][:, None] != b[2][None, :]).sum())
                    row = dict(S=n * n, jumps=jumps, speeds=speeds, moving_states=moving,
                               status=s.diag["status"], seconds=round(sec, 3))
                    if w is None:
                        w = csv.DictWriter(fh, fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
                    fh.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
