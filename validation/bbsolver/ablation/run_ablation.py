"""ablation of bbsolver, one numerical component at a time (ablate.py).

Configurations (each differs from bbsolver in one switch):
    full        bbsolver (dichotomic, Schur+Sylvester, Van Loan, least squares, drift_tol 1e-8)
    single      every mode anchored at 0                       (TG eq. 11 form)
    eig         eigenvectors with per-mode anchoring           (Tolio & Ratti 2018, App. 1)
    closed      A^-1 closed-form integrals, simple zero split  (Akar & Sohraby 2004; Kankaya & Akar 2008)
    square      TG square closure (24, 37 minus one row, 44, 46)
    lstsq44     least squares on every row, plus eq. (44) as an explicit row (diagnostic)
    exact       drift_tol = 0, exact classification            (TG Sec. 3)

Instance sets and reference:
    literal_N, literal_balance, literal_size  the literal-TG sweeps (validation/bbsolver/naive_tg/run_naive.py); reference: full bbsolver,
                               which matches the oracle on these same blocks within 1.5e-9 on P and
                               7.1e-8 on nbar/N (literal-TG results)
    fam_<family>               the first N_FAM blocks of each stress family (validation/bbsolver/stress/families.py);
                               reference: full bbsolver; for fam_identical nbar = N/2 exactly.
                               A disagreement with full does not say which is wrong: adjudicate.py
                               settles each one that matters with the oracle
    decomposition              every block solved by the decomposition on the validation lines (stress benchmark
                               capture, local file); reference: full bbsolver
    oracle_balance             the 126 balance blocks with a cached oracle (failure-policy study); reference: the oracle,
                               trusted blocks only; nbar compared only where the oracle's nbar error
                               estimate is <= 1e-7 N (most grids are capped, as in the stress benchmark)
A configuration fails on a block when |dP| > 1e-6 or |dnbar|/N > 1e-6, or when it raises. A failure is
"silent" when the configuration's own diagnostics look clean (flow gap < 1e-8 scale, |mass - 1| < 1e-8,
min probability > -1e-9, imaginary part < 1e-6).

Usage: python validation/bbsolver/ablation/run_ablation.py      -> results/ablation.csv
"""
import csv
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"),
          os.path.join(ROOT, "validation", "bbsolver", "naive_tg"), os.path.join(ROOT, "validation", "bbsolver", "stress"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

RES = os.path.join(HERE, "results")
N_FAM = 400
TOL_P = TOL_N = 1e-6
NBAR_EST_MAX = 1e-7      # oracle nbar trusted when nbar_est <= this * N
CONFIGS = {
    "full": {},
    "single": dict(anchor="single"),
    "eig": dict(split="eig"),
    "closed": dict(integrals="closed"),
    "square": dict(closure="square"),
    "lstsq44": dict(closure="lstsq44"),
    "exact": dict(drift_tol=0.0),
}


def literal_blocks():
    """The blocks of the three literal-TG sweeps, collected by replacing run_naive.evaluate."""
    import run_naive
    out = []

    def collect(label, params, mu_u, lam_u, mu_d, lam_d, N, use_oracle=True):
        out.append((f"t1_{label}", dict(mu_u=mu_u, lam_u=lam_u, mu_d=mu_d, lam_d=lam_d, N=float(N),
                                        psi_u=None, psi_d=None), None, params))
        return []

    run_naive.evaluate = collect
    for sweep in ("N", "balance", "size"):
        run_naive.SWEEPS[sweep]()
    return out


def all_blocks():
    from families import FAMILIES, make
    blocks = literal_blocks()
    blocks += [(f"fam_{f}", make(f, s), None, dict(id=s)) for f in FAMILIES for s in range(N_FAM)]
    from decomp_blocks import load_decomp_blocks
    blocks += [("decomposition", b, None, dict(id=k)) for k, b in enumerate(load_decomp_blocks())]
    with open(os.path.join(ROOT, "validation", "bbsolver", "failure_policy", "results", "oracle_cache.pkl"), "rb") as fh:
        cache = pickle.load(fh)
    blocks += [("oracle_balance", make(*key), ref, dict(id=key[1])) for key, ref in sorted(cache.items())
               if ref is not None and ref.get("trusted")]
    return blocks


def run_one(item):
    from ablate import solve_variant
    from tm_markov_engines.bbsolver import BBsolverError
    setname, b, oref, params = item
    kw = dict(psi_u=b["psi_u"], psi_d=b["psi_d"])
    if b.get("psi_u") is None and "operation_dependent" in b:
        kw["operation_dependent"] = b["operation_dependent"]
    sols = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, cfg in CONFIGS.items():
            t = time.time()
            try:
                sols[name] = (solve_variant(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], **kw, **cfg),
                              "", time.time() - t)
            except (BBsolverError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                sols[name] = (None, f"{type(e).__name__}: {str(e)[:70]}", time.time() - t)
    if oref is not None:
        # the oracle's nbar is used only where its own error estimate is small (capped grids, as in the stress benchmark)
        nbar_ok = oref["nbar_est"] <= NBAR_EST_MAX * b["N"]
        ref = dict(PR=oref["PR"], nbar=oref["nbar"] if nbar_ok else np.nan, pi_u=oref["pi_u"], pi_d=oref["pi_d"])
    elif sols["full"][0] is not None:
        r = sols["full"][0]
        ref = dict(PR=r.PR, nbar=r.nbar, pi_u=r.pi_u, pi_d=r.pi_d)
        if setname == "fam_identical":
            # identical machines: the model is invariant under x -> N - x with the machines swapped,
            # so nbar = N/2 exactly (inference, by symmetry; the oracle agrees, see README)
            ref["nbar"] = b["N"] / 2
    else:
        return []
    N, S = b["N"], len(b["mu_u"]) * len(b["mu_d"])
    mean_drift = _mean_drift(b)
    rows = []
    for name, (s, err, dt) in sols.items():
        row = dict(set=setname, **{k: v for k, v in params.items() if k != "id"}, id=params.get("id", ""),
                   S=S, N=N, mean_drift=mean_drift, config=name, time=dt, error=err)
        if s is None:
            row["status"] = "exception"
        else:
            g = s.diag
            row.update(err_P=abs(s.PR - ref["PR"]), err_nbar_N=abs(s.nbar - ref["nbar"]) / N,
                       err_marg=max(np.abs(s.pi_u - ref["pi_u"]).max(), np.abs(s.pi_d - ref["pi_d"]).max()),
                       flow_gap=abs(s.TH_up - s.TH_down), mass_err=abs(g["mass"] - 1), min_prob=g["min_prob"],
                       max_imag=g["max_imag"], cond_sys=g["cond_sys"], cond_modes=g["cond_modes"])
            bad = not (row["err_P"] <= TOL_P and (np.isnan(row["err_nbar_N"]) or row["err_nbar_N"] <= TOL_N))
            clean = (row["flow_gap"] < 1e-8 * g["scale"] and row["mass_err"] < 1e-8 and row["min_prob"] > -1e-9
                     and row["max_imag"] < 1e-6)
            row["status"] = "ok" if not bad else ("silent_error" if clean else "detected_error")
        rows.append(row)
    return rows


def _mean_drift(b):
    """Mean drift sum_ij pi_u(i) pi_d(j) (mu_u(i) - mu_d(j)) of the free processes (interior generators)."""
    def stat(L):
        L = np.asarray(L, float)
        L = L - np.diag(np.diag(L)); L = L - np.diag(L.sum(1))
        A = np.vstack([L.T, np.ones(len(L))])
        rhs = np.zeros(len(L) + 1); rhs[-1] = 1
        return np.linalg.lstsq(A, rhs, rcond=None)[0]
    return float(stat(b["lam_u"]) @ np.asarray(b["mu_u"]) - stat(b["lam_d"]) @ np.asarray(b["mu_d"]))


def main():
    blocks = all_blocks()
    print(f"{len(blocks)} blocks x {len(CONFIGS)} configurations", flush=True)
    rows = []
    with ProcessPoolExecutor() as ex:
        for k, r in enumerate(ex.map(run_one, blocks, chunksize=8)):
            rows += r
            if k % 500 == 0:
                print(k, flush=True)
    os.makedirs(RES, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, "ablation.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
