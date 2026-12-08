"""How large an error can the comparison with the simulator detect?

Step 1 (this script): RUNS independent simulation runs for each distinct block of ../des_and_paper, same
run length and warm-up as the stored estimates, a different master seed. One row per run.
Step 2 (summarize_des_power.py): power of the 5-run protocol and a sharper test with all runs.

Usage: python validation/bbsolver/des_power/run_des_power.py --des PATH_TO_decomposition-flowlines
Writes results/des_runs.csv. About 1 hour on 2 cores; blocks already in the file are skipped.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BB = os.path.dirname(HERE)
for p in (BB, os.path.join(BB, "des_and_paper")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import cases  # noqa: E402
from des_client import add_des_to_path, simulate_block  # noqa: E402

RUNS = 100
OUT = os.path.join(HERE, "results", "des_runs.csv")


def distinct_blocks():
    """The blocks of the four DES suites, without the three TG blocks that appear twice."""
    out = {}
    for suite in (cases.suite_tg_example, cases.suite_tg_figures_des, cases.suite_multistate,
                  cases.suite_unit_test_blocks):
        for name, b in suite().items():
            if not any(all(np.array_equal(x, y) for x, y in zip(b, other)) for other in out.values()):
                out[name] = b
    return out


def master_seed(start=20261208):
    """First seed >= start whose RUNS run seeds are all different (des_adapter draws them in [1, 1e5))."""
    seed = start
    while len(set(np.random.RandomState(seed).randint(1, 100000, RUNS))) < RUNS:
        seed += 1
    return seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--des")
    add_des_to_path(ap.parse_args().des)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {r["case"] for r in csv.DictReader(fh)}
    for name, block in distinct_blocks().items():
        if name in done:
            continue
        r = simulate_block(block, n_runs=RUNS, seed=master_seed())
        assert len(set(r.meta["seeds"])) == RUNS, "duplicate run seeds"
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["case", "run", "seed", "P", "nbar", "events"])
            for k, run in enumerate(r.runs):
                w.writerow([name, k, r.meta["seeds"][k], repr(float(run["avg_flowrate"][1])),
                            repr(float(run["avg_level"][0])), run["n_events"]])
        print(f"{name}: P = {r.P:.5f}, nbar = {r.nbar[0]:.4f}", flush=True)


if __name__ == "__main__":
    main()
