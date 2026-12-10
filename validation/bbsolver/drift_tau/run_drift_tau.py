"""sensitivity of bbsolver's two heuristics, against the deterministic oracle.

(a) drift threshold: states with |mu_u - mu_d| <= drift_tol * max(1, mu) are treated as Z.
    Blocks with one or more nearly balanced states, mu_u = mu_d (1 + delta),
    delta = +-1e-1 .. +-1e-14 and 0; drift_tol in TOLS.
(b) spectral cut tau of the dichotomic form: candidate sets in TAU_VARIANTS, on the 110 blocks
    of the literal-TG N and size sweeps, plus an adversarial cut placed on an eigenvalue.

The oracle (validation/bbsolver/fd_oracle, via validation/bbsolver/naive_tg/run_naive.oracle) is computed once per
block and cached in results/oracle_cache.pkl; bbsolver variants are then cheap.

Usage: python validation/bbsolver/drift_tau/run_drift_tau.py [drift] [tau]
Writes results/drift.csv, results/tau.csv.
"""
import csv
import os
import pickle
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"),
          os.path.join(ROOT, "validation", "bbsolver", "naive_tg"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

import cases
from tm_markov_engines.bbsolver import BBsolverError, solve_block
from run_naive import oracle, random_block
from tm_markov_engines.markovgen import generator_from_rates

RES = os.path.join(HERE, "results")
CACHE = os.path.join(RES, "oracle_cache.pkl")
TOLS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12, 0.0)
DELTAS = [s * 10.0 ** -k for k in range(1, 15) for s in (1, -1)] + [0.0]

TWO_U = generator_from_rates(np.array([[0, .01], [.1, 0]]))
TWO_D = generator_from_rates(np.array([[0, .015], [.15, 0]]))
THREE_U = generator_from_rates(np.array([[0, .05, .02], [.1, 0, .03], [.2, .1, 0]]))
THREE_D = generator_from_rates(np.array([[0, .04, .03], [.15, 0, .02], [.1, .25, 0]]))


# --- block sets ---------------------------------------------------------------------------------
def drift_blocks():
    """name -> (params, (mu_u, lam_u, mu_d, lam_d, N))."""
    out = {}
    for delta in DELTAS:
        out[f"tg|{delta:+.0e}"] = (dict(block="tg_example", delta=delta), (*cases.tg_case(1.0 + delta), 17.0))
        out[f"two|{delta:+.0e}"] = (dict(block="two_state", delta=delta),
                                    (np.array([1.0 + delta, 0]), TWO_U, np.array([1.0, 0]), TWO_D, 10.0))
        # only the partial-rate pair (0.6, 0.6(1 - delta)) is nearly balanced
        out[f"three|{delta:+.0e}"] = (dict(block="three_state_partial", delta=delta),
                                      (np.array([1.2, 0.6, 0]), THREE_U,
                                       np.array([1.0, 0.6 * (1.0 - delta), 0]), THREE_D, 8.0))
        out[f"erlang|{delta:+.0e}"] = (dict(block="erlang_3x3", delta=delta),
                                       (*cases.erlang(3, 200, 3, 6.67, 1.0 + delta),
                                        *cases.erlang(3, 100, 3, 10, 1.0), 10.0))
    return out


def tau_blocks():
    """The 110 blocks of the literal-TG N and size sweeps (same definitions as run_naive)."""
    out = {}
    base = {"tg_mu_u_0.9": cases.tg_case(0.9), "tg_mu_u_1.2": cases.tg_case(1.2),
            "erlang_5x1_equal_mu": cases.erlang(5, 200, 1, 6.67, 1.0) + cases.erlang(1, 100, 1, 10, 1.0),
            "three_state_partial": (np.array([1.2, 0.6, 0]), THREE_U, np.array([1.0, 0.5, 0]), THREE_D)}
    for name, args in base.items():
        for N in np.logspace(0, 4, 17):
            out[f"N|{name}|{N:.6g}"] = (dict(block=name, N=float(N)), (*args, float(N)))
    for k in range(1, 11):
        for mu_u, tag in ((1.0, "erlang_balanced"), (1.2, "erlang_unbalanced")):
            out[f"size|{tag}|{k}"] = (dict(block=tag, k=k),
                                      (*cases.erlang(k, 200, k, 6.67, mu_u), *cases.erlang(k, 100, k, 10, 1.0), 10.0))
    rng = np.random.default_rng(2026)
    for m in range(2, 13):
        for rep in range(2):
            out[f"size|random|{m}|{rep}"] = (dict(block="random", k=m, rep=rep), (*random_block(rng, m), 10.0))
    return out


# --- oracle cache -------------------------------------------------------------------------------
def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    return {}


def reference(cache, key, args):
    if key not in cache:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = solve_block(*args, warn=False)
        zmax = float(np.abs(np.real(s.diag["eig_Lambda"])).max())
        cache[key] = oracle(*args, zmax)
        if cache[key] is None:
            raise RuntimeError(f"oracle not available for {key}")
    return cache[key]


# --- one bbsolver run vs the reference ----------------------------------------------------------
def run(args, ref, **kw):
    N = args[4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            s = solve_block(*args, warn=False, **kw)
        except (BBsolverError, ValueError, np.linalg.LinAlgError) as e:
            return dict(status="exception", error=f"{type(e).__name__}: {str(e)[:70]}")
    d = s.diag
    return dict(status="ok", err_P=abs(s.PR - ref["PR"]), err_nbar_N=abs(s.nbar - ref["nbar"]) / N,
                err_marg=max(abs(s.pi_u - ref["pi_u"]).max(), abs(s.pi_d - ref["pi_d"]).max()),
                flow_gap=d["th_mismatch"], mass_err=abs(d["total_mass"] - 1), min_prob=d["min_prob"],
                cond_sys=d["cond_sys"], cond_W=d["cond_W"], tau=d["tau"], k_left=d["k_left"],
                n_quasi_z=d["n_quasi_z"], ref_est_P=ref["PR_est"], ref_ord=ref["ord_R1"])


def sweep_drift(cache):
    rows = []
    for key, (params, args) in drift_blocks().items():
        ref = reference(cache, "drift|" + key, args)
        for tol in TOLS:
            rows.append(dict(**params, drift_tol=tol, **run(args, ref, drift_tol=tol)))
        print("drift", key, flush=True)
    return rows


TAU_VARIANTS = {
    "default_50_[0.25,2]/N": lambda N, ev: np.linspace(0.25 / N, 2.0 / N, 50),
    "5_[0.25,2]/N": lambda N, ev: np.linspace(0.25 / N, 2.0 / N, 5),
    "500_[0.25,2]/N": lambda N, ev: np.linspace(0.25 / N, 2.0 / N, 500),
    "50_[0.05,0.5]/N": lambda N, ev: np.linspace(0.05 / N, 0.5 / N, 50),
    "50_[1,10]/N": lambda N, ev: np.linspace(1.0 / N, 10.0 / N, 50),
    "fixed_1/N": lambda N, ev: [1.0 / N],
    "fixed_0": lambda N, ev: [0.0],
    # adversarial: the cut on the real part of the eigenvalue closest to 1/N
    "on_eigenvalue": lambda N, ev: [float(ev.real[np.argmin(np.abs(ev.real - 1.0 / N))])],
    # adversarial: the cut halfway between the two closest distinct real parts (smallest separation
    # of the Sylvester equation the block can have)
    "between_closest_pair": lambda N, ev: [_closest_pair_midpoint(ev)],
}


def _closest_pair_midpoint(ev):
    r = np.unique(np.round(np.sort(ev.real), 14))
    i = int(np.argmin(np.diff(r)))
    return float(0.5 * (r[i] + r[i + 1]))


def sweep_tau(cache):
    rows = []
    for key, (params, args) in tau_blocks().items():
        ref = reference(cache, "tau|" + key, args)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ev = solve_block(*args, warn=False).diag["eig_Lambda"]
        for name, fn in TAU_VARIANTS.items():
            r = run(args, ref, tau_candidates=fn(args[4], ev))
            rows.append(dict({**params, "N": args[4]}, S=len(args[0]) * len(args[2]), variant=name, **r))
        print("tau", key, flush=True)
    return rows


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, f"{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    cache = load_cache()
    todo = sys.argv[1:] or ["drift", "tau"]
    try:
        if "drift" in todo:
            write("drift", sweep_drift(cache))
        if "tau" in todo:
            write("tau", sweep_tau(cache))
    finally:
        with open(CACHE, "wb") as fh:
            pickle.dump(cache, fh)
