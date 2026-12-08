"""settle with the oracle the disagreements between a configuration and full bbsolver.

Where run_ablation has no oracle (the fam_* sets), a configuration that disagrees with full may be right.
Blocks adjudicated (oracle settings of the literal-TG study: validation/bbsolver/naive_tg/run_naive.oracle):
    fam_balance     every block where eig, closed, square or lstsq44 disagrees with full
    fam_erlang      ADJ_SAMPLE of the blocks where eig disagrees (all flagged by eig's own diagnostics)
    fam_identical   ADJ_SAMPLE of the blocks where eig or closed disagrees on P (nbar has the exact reference
                    N/2 there; closed's exceptions need no reference)
Plus the two identical blocks of the README example (373, 247), for the nbar comparison.
For each block: oracle P, nbar and their error estimates, and |dP|, |dnbar|/N of every configuration.

Usage: python validation/bbsolver/ablation/adjudicate.py   -> results/adjudication.csv
"""
import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"),
          os.path.join(ROOT, "validation", "bbsolver", "naive_tg"), os.path.join(ROOT, "validation", "bbsolver", "stress"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from run_ablation import CONFIGS, RES, TOL_P

ADJ_SAMPLE = 6
SEED = 11
EXTRA = [("fam_identical", 373), ("fam_identical", 247)]


def pick():
    import pandas as pd
    df = pd.read_csv(os.path.join(RES, "ablation.csv"))
    x = df[df.config.isin(["eig", "closed", "square", "lstsq44"]) & (df.status != "ok") & df.set.str.startswith("fam_")
           & (df.status != "exception")]
    keys = sorted({("fam_balance", int(i)) for i in x[x.set == "fam_balance"].id})
    rng = np.random.default_rng(SEED)
    er = sorted(set(int(i) for i in x[(x.set == "fam_erlang") & (x.config == "eig")].id))
    keys += [("fam_erlang", int(i)) for i in rng.choice(er, min(ADJ_SAMPLE, len(er)), replace=False)]
    idp = sorted(set(int(i) for i in x[(x.set == "fam_identical") & (x.err_P > TOL_P)].id))
    keys += [("fam_identical", int(i)) for i in rng.choice(idp, min(ADJ_SAMPLE, len(idp)), replace=False)]
    return keys + [k for k in EXTRA if k not in keys]


def one(key):
    import run_naive
    from ablate import solve_variant
    from families import make
    setname, ident = key
    b = make(setname[4:], ident)
    a = (b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = solve_variant(*a)
        zmax = float(np.abs(np.real(full.diag["eig_Lambda"])).max())
        ref = run_naive.oracle(*a, zmax)
        row = dict(set=setname, id=ident, N=b["N"], S=len(b["mu_u"]) * len(b["mu_d"]))
        if ref is None:
            return dict(row, oracle="too_large")
        row.update(oracle="ok", oracle_P=float(ref["PR"]), oracle_P_est=ref["PR_est"],
                   oracle_nbar_est_N=ref["nbar_est"] / b["N"])
        for name, cfg in CONFIGS.items():
            try:
                s = solve_variant(*a, **cfg)
                row[f"{name}_dP"] = abs(s.PR - ref["PR"])
                row[f"{name}_dnbar_N"] = abs(s.nbar - ref["nbar"]) / b["N"]
            except Exception as e:  # noqa: BLE001 - every failure is recorded, none is hidden
                row[f"{name}_dP"] = f"{type(e).__name__}"
    return row


if __name__ == "__main__":
    keys = pick()
    print(f"{len(keys)} blocks", flush=True)
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(one, keys):
            rows.append(r)
            print(r["set"], r["id"], r.get("oracle"), flush=True)
    names = []
    for r in rows:
        names += [k for k in r if k not in names]
    with open(os.path.join(RES, "adjudication.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, names)
        w.writeheader()
        w.writerows(rows)
