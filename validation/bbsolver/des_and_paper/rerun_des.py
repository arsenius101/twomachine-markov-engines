"""Repeat the stored DES estimates (results/des_*.json) with the public simulator.

Usage: python validation/bbsolver/des_and_paper/rerun_des.py --des PATH_TO_decomposition-flowlines
Writes results/des_rerun.csv (stored value, new value, difference). Same seed and protocol as the stored
estimates, so the values are expected to be equal up to rounding. About 4 minutes on 2 cores.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cases  # noqa: E402
from des_client import add_des_to_path, simulate_block  # noqa: E402
from run_bbsolver_vs_des import SUITES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--des")
    add_des_to_path(ap.parse_args().des)
    rows = []
    for _, (suite, des_file) in SUITES.items():
        with open(os.path.join(HERE, "results", des_file)) as fh:
            stored = json.load(fh)["cases"]
        for name, block in suite().items():
            r = simulate_block(block)
            old = stored[name]
            rows.append(dict(case=name, P_stored=old["P"], P_rerun=r.P, dP=r.P - old["P"],
                             nbar_stored=old["nbar"][0], nbar_rerun=float(r.nbar[0]),
                             dnbar=float(r.nbar[0]) - old["nbar"][0]))
            print(f"{name}: dP = {rows[-1]['dP']:.1e}, dnbar = {rows[-1]['dnbar']:.1e}", flush=True)
    with open(os.path.join(HERE, "results", "des_rerun.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cases; max |dP| = {max(abs(r['dP']) for r in rows):.1e}, "
          f"max |dnbar| = {max(abs(r['dnbar']) for r in rows):.1e}")


if __name__ == "__main__":
    main()
