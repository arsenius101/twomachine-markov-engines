"""bbsolver against a discrete-event simulation (DES) and against the figures of the TG paper.

Recomputes the bbsolver columns of results/*.csv from the block definitions in ../cases.py and
compares them with the stored DES estimates (results/des_*.json). The DES itself (pyDEScont,
5 runs x 1e6 time units, warm-up 1e5, 95% Student-t half-widths) is not part of this repository;
its outputs are stored here; rerun_des.py repeats them with the public simulator.

Suites: 01 TG example (Sec. 5-6), 02 TG figures (all 72 blocks; three Fig. 12 corners also by DES),
03 random multistate blocks, 07 blocks of tests/test_bbsolver.py.

Usage: python validation/bbsolver/des_and_paper/run_bbsolver_vs_des.py     -> results/*.csv
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cases  # noqa: E402
from tm_markov_engines.bbsolver import solve_block  # noqa: E402

RES = os.path.join(HERE, "results")
SUITES = {  # csv name -> (block suite, DES file or None)
    "01_bbsolver_tg_example": (cases.suite_tg_example, "des_01_bbsolver_tg_example.json"),
    "02_bbsolver_tg_figures_des": (cases.suite_tg_figures_des, "des_02_bbsolver_tg_figures.json"),
    "03_bbsolver_multistate": (cases.suite_multistate, "des_03_bbsolver_multistate.json"),
    "07_bbsolver_unit_test_blocks": (cases.suite_unit_test_blocks, "des_07_bbsolver_unit_test_blocks.json"),
}


def f(x, d=5):
    return f"{x:.{d}f}"


def write(name, rows):
    with open(os.path.join(RES, f"{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def vs_des(suite, des_file):
    with open(os.path.join(RES, des_file)) as fh:
        des = json.load(fh)["cases"]
    rows = []
    for name, (mu_u, lam_u, mu_d, lam_d, N) in suite().items():
        s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
        d = des[name]
        rows.append(dict(case=name, N=f"{N:g}", P_bbsolver=f(s.PR), E_X_bbsolver=f(s.nbar, 3),
                         P_DES=f(d["P"]), P_DES_ci=f(d["P_ci"]), E_X_DES=f(d["nbar"][0], 3),
                         E_X_DES_ci=f(d["nbar_ci"][0], 3),
                         eP_pct=f(100 * (s.PR - d["P"]) / d["P"], 3),
                         en_pct=f(100 * (s.nbar - d["nbar"][0]) / N, 3),
                         P_in_CI=abs(s.PR - d["P"]) <= d["P_ci"],
                         E_X_in_CI=abs(s.nbar - d["nbar"][0]) <= d["nbar_ci"][0]))
    return rows


def main():
    for name, (suite, des_file) in SUITES.items():
        rows = vs_des(suite, des_file)
        write(name, rows)
        inside = sum(r["P_in_CI"] for r in rows) + sum(r["E_X_in_CI"] for r in rows)
        print(f"{name}: {inside}/{2 * len(rows)} estimates inside the DES confidence interval")
    rows = []
    for name, (mu_u, lam_u, mu_d, lam_d, N) in cases.suite_tg_figures().items():
        s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
        rows.append(dict(case=name, figure=name.split("_")[0], P_bbsolver=f(s.PR), E_X_bbsolver=f(s.nbar, 3)))
    write("02_bbsolver_tg_figures_all", rows)
    print(f"02_bbsolver_tg_figures_all: {len(rows)} blocks")


if __name__ == "__main__":
    main()
