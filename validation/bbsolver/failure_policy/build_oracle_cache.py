"""Oracle references for the failure-policy study, cached (results/oracle_cache.pkl).

Blocks: the 120 balance blocks of the stress-benchmark oracle subset (validation/bbsolver/stress/results/oracle.csv) and the
blocks that bbsolver refused in the first stress run (degenerate after the drift threshold). Same oracle settings as
stress benchmark (validation/bbsolver/stress/run_stress.oracle); the grid size uses the eigenvalues of the exact classification
(drift_tol = 0) when the default one refuses the block.

Usage: python validation/bbsolver/failure_policy/build_oracle_cache.py
"""
import csv
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"), os.path.join(ROOT, "validation", "bbsolver", "stress")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from families import make
from run_stress import oracle

RES = os.path.join(HERE, "results")
STRESS_RESULTS = os.path.join(ROOT, "validation", "bbsolver", "stress", "results")


def zmax_of(b):
    from tm_markov_engines.bbsolver import BBsolverError, solve_block
    for tol in (None, 0.0):
        try:
            kw = {} if tol is None else dict(drift_tol=tol)
            s = solve_block(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], warn=False, **kw)
            return float(np.abs(np.real(s.diag["eig_Lambda"])).max())
        except BBsolverError:
            continue
    raise RuntimeError("no classification solves the block")


def one(key):
    family, ident = key
    b = make(family, ident)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return key, oracle(b, zmax_of(b))


def keys():
    with open(os.path.join(STRESS_RESULTS, "oracle.csv")) as fh:
        ks = sorted({("balance", int(x["id"])) for x in csv.DictReader(fh) if x["family"] == "balance"})
    with open(os.path.join(STRESS_RESULTS, "bbsolver.csv")) as fh:
        ks += [(x["family"], int(x["id"])) for x in csv.DictReader(fh) if x["status"] == "exception"]
    return ks


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    cache = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for n, (k, ref) in enumerate(ex.map(one, keys(), chunksize=2)):
            cache[k] = ref
            if (n + 1) % 20 == 0:
                print(n + 1, flush=True)
    with open(os.path.join(RES, "oracle_cache.pkl"), "wb") as fh:
        pickle.dump(cache, fh)
    print("done", len(cache))
