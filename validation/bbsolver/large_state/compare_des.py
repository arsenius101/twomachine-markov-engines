"""bbsolver against the simulator on large blocks: wall time, precision, joint states visited.

Two blocks per size: "modes" (run_structure.block("modes", "one"), N = 20) and "random"
(run_large_state.random_block("moderate"), N = 100). bbsolver: one solve. Simulator: 5 runs of 1e6 time
units in series (protocol of ../des_and_paper), plus one run that records the joint states visited.
One core for both.

Usage: OMP_NUM_THREADS=1 python validation/bbsolver/large_state/compare_des.py --des PATH_TO_decomposition-flowlines
Writes results/compare_des.csv. About 15 minutes.
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "des_and_paper")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from des_client import add_des_to_path, simulate_block  # noqa: E402
from run_large_state import RES, random_block, timed  # noqa: E402
from run_structure import block  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--des")
    add_des_to_path(ap.parse_args().des)
    with open(os.path.join(RES, "compare_des.csv"), "w", newline="") as fh:
        w = None
        for kind in ("modes", "random"):
            for n in (10, 20, 40):
                b = block("modes", "one", n, N=20.0) if kind == "modes" else random_block("moderate", n, 0)
                s, t_bb = timed(b)
                t = time.perf_counter()
                r = simulate_block(b, n_runs=5, n_jobs=1)
                t_sim = time.perf_counter() - t
                rel = np.abs(r.state_prob[0] - s.pi_u) / s.pi_u
                one = simulate_block(b, n_runs=1, n_jobs=1, record_joint=True)
                visited = len({(k[0], k[1]) for k, v in one.joint.items() if v > 0})
                row = dict(block=kind, S=n * n, moving_states=int((b[0][:, None] != b[2][None, :]).sum()),
                           status=s.diag["status"], t_bbsolver=round(t_bb, 3), t_sim_5runs=round(t_sim, 1),
                           hw_P_pct=100 * r.P_ci / s.PR, err_P_pct=100 * (r.P - s.PR) / s.PR,
                           hw_nbar_pctN=100 * float(r.nbar_ci[0]) / b[4],
                           err_nbar_pctN=100 * (float(r.nbar[0]) - s.nbar) / b[4],
                           state_prob_relerr_median=float(np.median(rel)),
                           state_prob_relerr_max=float(rel.max()), joint_states_visited_one_run=visited)
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                fh.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
