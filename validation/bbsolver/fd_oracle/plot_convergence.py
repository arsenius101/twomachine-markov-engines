"""Figure: |oracle(M) - bbsolver| versus lattice step h, raw and after one Richardson step.

Usage: python validation/bbsolver/fd_oracle/plot_convergence.py
Writes validation/bbsolver/fd_oracle/results/convergence.png and convergence.csv.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tm_markov_engines.bbsolver import solve_block
from fd_oracle import solve_fd
from run_fd_oracle import blocks

CASES = ("tg_example_mu_u_1.0", "fig12_ku5_kd1", "three_state_partial", "multistate_0")
MS = (25, 50, 100, 200, 400, 800, 1600)


def main():
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for name in CASES:
        mu_u, lu, mu_d, ld, N, od = blocks()[name]
        s = solve_block(mu_u, lu, mu_d, ld, N, operation_dependent=od)
        P = np.array([solve_fd(mu_u, lu, mu_d, ld, N, M, od).PR for M in MS])
        h = N / np.array(MS)
        raw = np.abs(P - s.PR)
        R1 = np.abs(2 * P[1:] - P[:-1] - s.PR)
        axes[0].loglog(h, raw, "o-", label=name)
        axes[1].loglog(h[1:], R1, "s-", label=name)
        for k, M in enumerate(MS):
            rows.append(dict(block=name, M=M, h=h[k], P_fd=P[k], P_bb=s.PR, err_raw=raw[k],
                             err_R1=R1[k - 1] if k else ""))
    for ax, title, slope in ((axes[0], "oracle on grid M", 1), (axes[1], "after one Richardson step", 2)):
        hh = np.array([0.01, 0.5])
        ax.loglog(hh, 3e-4 * (hh / 0.5) ** slope * (1 if slope == 1 else 0.05), "k--", lw=1,
                  label=f"slope {slope}")
        ax.set_xlabel("lattice step h = N / M")
        ax.set_title(title)
        ax.grid(True, which="both", lw=0.3)
    axes[0].set_ylabel("|P oracle - P bbsolver|")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "results")
    fig.savefig(os.path.join(out, "convergence.png"), dpi=150)
    with open(os.path.join(out, "convergence.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
