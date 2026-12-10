"""Literal TG transcription (naive_tg.py) versus bbsolver, against the deterministic oracle.

Three sweeps, each written to results/<sweep>.csv:
  N        buffer size 1 .. 1e4 on four blocks
  balance  mu_u = mu_d (1 + delta), delta = +-1e-1 .. +-1e-12, on two blocks
  size     state-space size: Erlang blocks k x k phases (balanced and unbalanced), random blocks

Reference ("truth"): the oracle of validation/bbsolver/fd_oracle (discretised level, two Richardson steps)
when the finest grid has at most ORACLE_MAX_STATES states; otherwise bbsolver, and the row is
marked ref = "bbsolver". The lattice step is h0 = min(N / 200, 0.2 / max|Re z|), z = eigenvalues
of Lambda (bbsolver's), so the grid resolves the fastest interior mode, capped so that the finest grid
has at most ORACLE_MAX_STATES states (then a fast boundary-layer mode is under-resolved; inference:
its mass is small; the oracle's measured order and error estimate are stored to check it).

Usage: python validation/bbsolver/naive_tg/run_naive.py [N|balance|size ...]
"""
import csv
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

import cases
from tm_markov_engines.bbsolver import BBsolverError, solve_block
from fd_oracle import solve_fd
from naive_tg import NaiveError, solve_naive
from tm_markov_engines.markovgen import generator_from_rates

ORACLE_MAX_STATES = 1_500_000
RES = os.path.join(HERE, "results")
METHODS = ("eig", "expm")


# --- reference -------------------------------------------------------------------------------
def oracle(mu_u, lam_u, mu_d, lam_d, N, zmax):
    S = len(mu_u) * len(mu_d)
    h0 = min(N / 200.0, 0.2 / max(zmax, 1e-12))
    M0 = min(int(np.ceil(N / h0)), (ORACLE_MAX_STATES // S - 1) // 8)
    if M0 < 200:
        return None
    runs = [solve_fd(mu_u, lam_u, mu_d, lam_d, N, M0 * k) for k in (1, 2, 4, 8)]
    out = dict(M0=M0)
    for q in ("PR", "nbar", "p_empty", "p_full", "p0", "pN", "pi_u", "pi_d"):
        f = [np.asarray(getattr(r, q), float) for r in runs]
        R1 = [2 * f[k + 1] - f[k] for k in range(3)]
        R2 = (4 * R1[2] - R1[1]) / 3
        out[q] = R2
        out[q + "_est"] = float(np.abs(R2 - R1[2]).max())
    f = [r.PR for r in runs]
    R1 = [2 * f[k + 1] - f[k] for k in range(3)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ord_R1"] = float(np.log2(np.float64(abs(R1[0] - R1[1])) / np.float64(abs(R1[1] - R1[2]))))
    return out


def evaluate(label, params, mu_u, lam_u, mu_d, lam_d, N, use_oracle=True):
    """One row per method: bbsolver and the naive variants, errors vs the reference."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.time()
        try:
            bb = solve_block(mu_u, lam_u, mu_d, lam_d, N, warn=False)
            bb_err = ""
        except BBsolverError as e:
            bb, bb_err = None, str(e)
        t_bb = time.time() - t
    zmax = float(np.abs(np.real(bb.diag["eig_Lambda"])).max()) if bb else 1.0
    zpos = float(max(np.real(bb.diag["eig_Lambda"]).max(), 0.0)) if bb else np.nan
    ref = oracle(mu_u, lam_u, mu_d, lam_d, N, zmax) if use_oracle else None
    if ref is not None:
        ref_name = "oracle"
    elif bb is not None:
        ref_name = "bbsolver"
        ref = dict(PR=bb.PR, nbar=bb.nbar, p_empty=bb.p_empty, p_full=bb.p_full, p0=bb.p0, pN=bb.pN,
                   pi_u=bb.pi_u, pi_d=bb.pi_d,
                   PR_est=np.nan, ord_R1=np.nan, M0=0)
    else:
        return []
    rows = []
    sols = [("bbsolver", bb, bb_err, t_bb)]
    for m in METHODS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = time.time()
            try:
                sols.append((f"naive-{m}", solve_naive(mu_u, lam_u, mu_d, lam_d, N, m), "", time.time() - t))
            except (NaiveError, np.linalg.LinAlgError, ValueError) as e:
                sols.append((f"naive-{m}", None, str(e)[:80], time.time() - t))
    for name, s, err, dt in sols:
        row = dict(sweep=label, **params, N=N, S=len(mu_u) * len(mu_d), method=name, ref=ref_name,
                   ref_est_P=ref["PR_est"], ref_ord=ref["ord_R1"], zmaxN=zmax * N, zposN=zpos * N,
                   ref_est_nbar=ref.get("nbar_est", np.nan), time=dt, error=err)
        if s is None:
            row.update(status="exception")
        else:
            ePR = abs(s.PR - ref["PR"])
            en = abs(s.nbar - ref["nbar"]) / N
            est = max(abs(s.p0 - ref["p0"]).max(), abs(s.pN - ref["pN"]).max())
            emarg = max(abs(s.pi_u - ref["pi_u"]).max(), abs(s.pi_d - ref["pi_d"]).max())
            d = s.diag
            row.update(P=s.PR, err_P=ePR, err_nbar_N=en, err_state=est, err_marg=emarg,
                       flow_gap=abs(s.TH_up - s.TH_down),
                       mass_err=abs(d.get("mass", d.get("total_mass", np.nan)) - 1),
                       min_prob=d.get("min_prob", np.nan), cond_sys=d.get("cond_sys", np.nan),
                       cond_V=d.get("cond_V", np.nan))
            # "silent" = wrong by more than 1e-6 on P while the method's own checks look clean
            clean = row["flow_gap"] < 1e-8 and row["mass_err"] < 1e-8 and row["min_prob"] > -1e-9
            row["status"] = "ok" if ePR <= 1e-6 else ("silent_error" if clean else "detected_error")
        rows.append(row)
    return rows


# --- sweeps ----------------------------------------------------------------------------------
def sweep_N():
    base = {
        "tg_mu_u_0.9": cases.tg_case(0.9),
        "tg_mu_u_1.2": cases.tg_case(1.2),
        "erlang_5x1_equal_mu": cases.erlang(5, 200, 1, 6.67, 1.0) + cases.erlang(1, 100, 1, 10, 1.0),
        "three_state_partial": (np.array([1.2, 0.6, 0]),
                                generator_from_rates(np.array([[0, .05, .02], [.1, 0, .03], [.2, .1, 0]])),
                                np.array([1.0, 0.5, 0]),
                                generator_from_rates(np.array([[0, .04, .03], [.15, 0, .02], [.1, .25, 0]]))),
    }
    rows = []
    for name, (mu_u, lu, mu_d, ld) in base.items():
        for N in np.logspace(0, 4, 17):
            rows += evaluate("N", dict(block=name), mu_u, lu, mu_d, ld, float(N))
            print(f"N {name} {N:.3g}", flush=True)
    return rows


def sweep_balance():
    rows = []
    two_u = generator_from_rates(np.array([[0, .01], [.1, 0]]))
    two_d = generator_from_rates(np.array([[0, .015], [.15, 0]]))
    for k in range(1, 13):
        for sgn in (1, -1):
            delta = sgn * 10.0 ** -k
            mu_u, lu, mu_d, ld = cases.tg_case(1.0 + delta)
            rows += evaluate("balance", dict(block="tg_example", delta=delta), mu_u, lu, mu_d, ld, 17.0)
            rows += evaluate("balance", dict(block="two_state", delta=delta),
                             np.array([1.0 + delta, 0]), two_u, np.array([1.0, 0]), two_d, 10.0)
            print(f"balance {delta:+.0e}", flush=True)
    for blk, args in (("tg_example", (*cases.tg_case(1.0), 17.0)),
                      ("two_state", (np.array([1.0, 0]), two_u, np.array([1.0, 0]), two_d, 10.0))):
        rows += evaluate("balance", dict(block=blk, delta=0.0), *args)
    return rows


def random_block(rng, m):
    mu_u = np.r_[np.sort(rng.choice([0.6, 0.8, 1.0, 1.2, 1.4], m - 1))[::-1], 0.0]
    mu_d = np.r_[np.sort(rng.choice([0.5, 0.7, 1.0, 1.1, 1.3], m - 1))[::-1], 0.0]
    Ru = rng.uniform(0.005, 0.1, (m, m)) * (rng.random((m, m)) < 0.5)
    Rd = rng.uniform(0.005, 0.1, (m, m)) * (rng.random((m, m)) < 0.5)
    Ru[np.arange(m), (np.arange(m) + 1) % m] += 0.02
    Rd[np.arange(m), (np.arange(m) + 1) % m] += 0.02
    return mu_u, generator_from_rates(Ru), mu_d, generator_from_rates(Rd)


def sweep_size():
    rows = []
    for k in range(1, 11):
        for mu_u, tag in ((1.0, "erlang_balanced"), (1.2, "erlang_unbalanced")):
            u = cases.erlang(k, 200, k, 6.67, mu_u)
            d = cases.erlang(k, 100, k, 10, 1.0)
            rows += evaluate("size", dict(block=tag, k=k), *u, *d, 10.0)
        print(f"size erlang k={k}", flush=True)
    rng = np.random.default_rng(2026)
    for m in range(2, 13):
        for rep in range(2):
            rows += evaluate("size", dict(block="random", k=m, rep=rep), *random_block(rng, m), 10.0)
        print(f"size random m={m}", flush=True)
    return rows


SWEEPS = {"N": sweep_N, "balance": sweep_balance, "size": sweep_size}


def write(name, rows):
    os.makedirs(RES, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, f"{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    for name in (sys.argv[1:] or SWEEPS):
        write(name, SWEEPS[name]())
