"""Compare bbsolver with the deterministic finite-difference oracle on the validated blocks.

Blocks: the 11 distinct blocks checked against the DES in validation/README.md
(suites 1, 2b, 3, 7), plus the time-dependent variant of `three_state_partial`.

For each block the oracle is solved at M = M0, 2 M0, 4 M0, 8 M0 lattice steps.
Two Richardson levels are applied (inference: assumes an expansion c1 h + c2 h^2 + ...,
which the measured orders check):
  R1(M) = 2 f(2M) - f(M)              removes the O(h) term    (3 values)
  R2    = (4 R1(4M) - R1(2M)) / 3     removes the O(h^2) term  (2 values -> 1)
Reported: measured order of f (should be 1) and of R1 (should be 2), the oracle limit R2,
its error estimate |R2 - R1(4M)|, and bbsolver - R2.

Usage: python validation/bbsolver/fd_oracle/run_fd_oracle.py [M0]      (default M0 = 200)
Writes validation/bbsolver/fd_oracle/results/fd_oracle_vs_bbsolver.csv and .md
"""
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

import cases
from tm_markov_engines.bbsolver import solve_block
from fd_oracle import solve_fd

QTY = ("PR", "nbar", "p_empty", "p_full")


def blocks():
    """name -> (mu_u, lam_u, mu_d, lam_d, N, operation_dependent)."""
    out = {}
    suites = {**cases.suite_tg_example(), **cases.suite_tg_figures_des(), **cases.suite_multistate()}
    for name, (mu_u, lam_u, mu_d, lam_d, N) in suites.items():
        out[name] = (mu_u, lam_u, mu_d, lam_d, N, True)
    gen = cases.generator_from_rates
    two = (np.array([1.0, 0]), gen(np.array([[0, .01], [.1, 0]])),
           np.array([1.0, 0]), gen(np.array([[0, .015], [.15, 0]])), 10.0)
    three = (np.array([1.2, 0.6, 0]), gen(np.array([[0, .05, .02], [.1, 0, .03], [.2, .1, 0]])),
             np.array([1.0, 0.5, 0]), gen(np.array([[0, .04, .03], [.15, 0, .02], [.1, .25, 0]])), 8.0)
    out["two_state_Z"] = (*two, True)
    out["three_state_partial"] = (*three, True)
    out["three_state_partial_TDT"] = (*three, False)
    return out


def order(a, b, c):
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log2(abs(a - b) / abs(b - c)))


def analyse(args, M0):
    mu_u, lam_u, mu_d, lam_d, N, od = args
    t = time.time()
    s = solve_block(mu_u, lam_u, mu_d, lam_d, N, operation_dependent=od)
    t_bb = time.time() - t
    t = time.time()
    runs = [solve_fd(mu_u, lam_u, mu_d, lam_d, N, M0 * k, od) for k in (1, 2, 4, 8)]
    t_fd = time.time() - t
    row = dict(states=runs[-1].diag["states"], t_bb=t_bb, t_fd=t_fd,
               fd_flow=max(abs(r.TH_up - r.TH_down) for r in runs),
               fd_resid=max(r.diag["residual"] for r in runs),
               bb_flow=abs(s.TH_up - s.TH_down))
    for q in QTY:
        f = [getattr(r, q) for r in runs]
        R1 = [2 * f[k + 1] - f[k] for k in range(3)]
        R2 = (4 * R1[2] - R1[1]) / 3
        row[f"{q}_bb"] = getattr(s, q)
        row[f"{q}_fd"] = R2
        row[f"{q}_err_est"] = abs(R2 - R1[2])
        row[f"{q}_ord_f"] = order(*f[1:])
        row[f"{q}_ord_R1"] = order(*R1)
        row[f"{q}_diff"] = getattr(s, q) - R2
        row[f"{q}_raw_err"] = getattr(s, q) - f[-1]        # bbsolver - finest grid, no extrapolation
    # per-state boundary probabilities: worst element after the same extrapolation
    worst = worst_est = 0.0
    for q in ("p0", "pN", "pi_u", "pi_d"):
        f = [getattr(r, q) for r in runs]
        R1 = [2 * f[k + 1] - f[k] for k in range(3)]
        R2 = (4 * R1[2] - R1[1]) / 3
        worst = max(worst, float(np.abs(getattr(s, q) - R2).max()))
        worst_est = max(worst_est, float(np.abs(R2 - R1[2]).max()))
    row["states_max_diff"] = worst
    row["states_err_est"] = worst_est
    return row


def main(M0=200):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    rows = []
    for name, args in blocks().items():
        r = analyse(args, M0)
        r["block"] = name
        r["N"] = float(args[4])
        rows.append(r)
        print(f"{name:28s} dPR {r['PR_diff']:+.1e} dnbar {r['nbar_diff']:+.1e} "
              f"dp0 {r['p_empty_diff']:+.1e} dpN {r['p_full_diff']:+.1e} states {r['states_max_diff']:.1e} "
              f"ord {r['PR_ord_f']:.2f}/{r['PR_ord_R1']:.2f} est {r['PR_err_est']:.1e} "
              f"t {r['t_bb']*1e3:.0f} ms / {r['t_fd']:.1f} s", flush=True)
    keys = ["block", "N", "states"] + [f"{q}_{k}" for q in QTY for k in
                                        ("bb", "fd", "diff", "err_est", "raw_err", "ord_f", "ord_R1")] \
        + ["states_max_diff", "states_err_est", "bb_flow", "fd_flow", "fd_resid", "t_bb", "t_fd"]
    path = os.path.join(HERE, "results", "fd_oracle_vs_bbsolver.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)

    md = [f"# bbsolver vs deterministic oracle (M0 = {M0}, levels M0..8 M0, two Richardson steps)", "",
          "| block | N | P bbsolver | P oracle | ΔP | Δn̄/N | Δp_empty | Δp_full | max Δ state prob. "
          "| est. oracle error, state prob. | est. oracle error (P) | order f / R1 (P) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['block']} | {r['N']:g} | {r['PR_bb']:.8f} | {r['PR_fd']:.8f} | {r['PR_diff']:+.1e} "
                  f"| {r['nbar_diff'] / r['N']:+.1e} | {r['p_empty_diff']:+.1e} | {r['p_full_diff']:+.1e} "
                  f"| {r['states_max_diff']:.1e} | {r['states_err_est']:.1e} | {r['PR_err_est']:.1e} "
                  f"| {r['PR_ord_f']:.2f} / {r['PR_ord_R1']:.2f} |")
    md += ["", "| block | finest-grid states | bbsolver time | oracle time (4 grids) | |TH_up−TH_down| bbsolver "
           "| |TH_up−TH_down| oracle | oracle residual |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['block']} | {r['states']} | {r['t_bb'] * 1e3:.1f} ms | {r['t_fd']:.1f} s "
                  f"| {r['bb_flow']:.1e} | {r['fd_flow']:.1e} | {r['fd_resid']:.1e} |")
    with open(os.path.join(HERE, "results", "fd_oracle_vs_bbsolver.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    return rows


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
