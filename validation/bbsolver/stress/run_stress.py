"""random stress benchmark of bbsolver.

Phase A (all blocks): bbsolver diagnostics on N_PER_FAMILY random blocks per family (families.py)
plus every block a CG decomposition solved on the validation lines (decomp_blocks.py).
Flags (fixed before the run):
    exception      BBsolverError or any other error
    flow_gap       |TH_up - TH_down| > 1e-8 * scale, scale = max(1, mu)
    mass           |total mass - 1| > 1e-10
    negative       min probability / density < -1e-12
    imag           max imaginary part > 1e-10
    cond           cond(closure system) > 1e12 (warning level only)
Phase B (stratified subset): bbsolver vs the deterministic oracle (validation/bbsolver/fd_oracle, explicit psi
for decomposition blocks). The oracle is trusted when its error estimate on P is below 1e-8 and the
measured order after one Richardson step is within 0.5 of 2 (or the estimate is below 1e-12).
For the "balance" family the subset is also solved with drift_tol = 1e-6 and 1e-10 (heuristics follow-up).

Usage: python validation/bbsolver/stress/run_stress.py [A] [B]
Writes results/bbsolver.csv, results/oracle.csv.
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
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from families import FAMILIES, make

RES = os.path.join(HERE, "results")
N_PER_FAMILY = {"dense": 4000, "balance": 2000, "zheavy": 1500, "erlang": 1500, "identical": 1000}
ORACLE_PER_FAMILY = 120
ORACLE_DECOMP = 200
ORACLE_MAX_STATES = 800_000
SUBSET_SEED = 7


def all_blocks():
    """[(family, id, block dict)]: random families, then the decomposition blocks."""
    out = [(f, s, None) for f in FAMILIES for s in range(N_PER_FAMILY[f])]
    from decomp_blocks import load_decomp_blocks
    dec = load_decomp_blocks()
    out += [("decomposition", k, b) for k, b in enumerate(dec)]
    return out


def get_block(family, ident, blk):
    return blk if blk is not None else make(family, ident)


def solve(b, **kw):
    from tm_markov_engines.bbsolver import solve_block
    return solve_block(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], psi_u=b["psi_u"],
                       psi_d=b["psi_d"], warn=False, **kw)


def flags(s, scale):
    d = s.diag
    f = []
    if d["th_mismatch"] > 1e-8 * scale:
        f.append("flow_gap")
    if abs(d["total_mass"] - 1) > 1e-10:
        f.append("mass")
    if d["min_prob"] < -1e-12:
        f.append("negative")
    if d["max_imag"] > 1e-10:
        f.append("imag")
    if d["cond_sys"] > 1e12:
        f.append("cond")
    return f


def phase_a():
    rows = []
    for family, ident, blk in all_blocks():
        b = get_block(family, ident, blk)
        S = len(b["mu_u"]) * len(b["mu_d"])
        scale = max(1.0, b["mu_u"].max(), b["mu_d"].max())
        row = dict(family=family, id=ident, Iu=len(b["mu_u"]), Id=len(b["mu_d"]), S=S, N=b["N"],
                   delta=b.get("delta", ""), source=b.get("source", ""))
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                s = solve(b)
                d = s.diag
                fl = flags(s, scale)
                row.update(status="flagged" if fl else "clean", flags=";".join(fl), P=s.PR, nbar_N=s.nbar / b["N"],
                           flow_gap=d["th_mismatch"], mass_err=abs(d["total_mass"] - 1), min_prob=d["min_prob"],
                           max_imag=d["max_imag"], cond_sys=d["cond_sys"], cond_W=d["cond_W"],
                           n_z=d["n_z"], n_quasi_z=d["n_quasi_z"],
                           zposN=float(max(np.real(d["eig_Lambda"]).max(), 0.0)) * b["N"],
                           zmax=float(np.abs(np.real(d["eig_Lambda"])).max()))
            except Exception as e:                                   # noqa: BLE001 - taxonomy
                row.update(status="exception", flags="exception", error=f"{type(e).__name__}: {str(e)[:80]}")
        row["time_ms"] = 1e3 * (time.perf_counter() - t)
        rows.append(row)
        if len(rows) % 1000 == 0:
            print("A", len(rows), flush=True)
    write("bbsolver", rows)
    return rows


# --- phase B: oracle --------------------------------------------------------------------------------
def oracle(b, zmax):
    from fd_oracle import solve_fd
    S = len(b["mu_u"]) * len(b["mu_d"])
    N = b["N"]
    h0 = min(N / 200.0, 0.2 / max(zmax, 1e-12))
    M0_needed = int(np.ceil(N / h0))
    M0 = min(M0_needed, (ORACLE_MAX_STATES // S - 1) // 8)
    if M0 < 25:
        return None
    runs = [solve_fd(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], N, M0 * k,
                     psi_u=b["psi_u"], psi_d=b["psi_d"]) for k in (1, 2, 4, 8)]
    out = dict(M0=M0, capped=M0 < M0_needed)
    for q in ("PR", "nbar", "pi_u", "pi_d"):
        f = [np.asarray(getattr(r, q), float) for r in runs]
        R1 = [2 * f[k + 1] - f[k] for k in range(3)]
        R2 = (4 * R1[2] - R1[1]) / 3
        out[q] = R2
        out[q + "_est"] = float(np.abs(R2 - R1[2]).max())
    f = [r.PR for r in runs]
    R1 = [2 * f[k + 1] - f[k] for k in range(3)]
    a, c = abs(R1[0] - R1[1]), abs(R1[1] - R1[2])
    out["ord"] = float(np.log2(a / c)) if c > 0 and a > 0 else np.nan
    out["trusted"] = bool(out["PR_est"] < 1e-12 or (out["PR_est"] < 1e-8 and abs(out["ord"] - 2) < 0.5))
    return out


def phase_b_one(task):
    family, ident, blk, zmax = task
    b = get_block(family, ident, blk)
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ref = oracle(b, zmax)
        except Exception as e:                                       # noqa: BLE001
            return [dict(family=family, id=ident, oracle="error", error=str(e)[:80])]
    t_or = time.perf_counter() - t
    if ref is None:
        return [dict(family=family, id=ident, oracle="too_large")]
    tols = (None, 1e-6, 1e-10) if family == "balance" else (None,)
    rows = []
    for tol in tols:
        kw = {} if tol is None else dict(drift_tol=tol)
        row = dict(family=family, id=ident, S=len(b["mu_u"]) * len(b["mu_d"]), N=b["N"], delta=b.get("delta", ""),
                   drift_tol="default" if tol is None else tol, oracle="trusted" if ref["trusted"] else "untrusted",
                   oracle_est_P=ref["PR_est"], oracle_ord=ref["ord"], oracle_capped=ref["capped"], oracle_time=t_or)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                s = solve(b, **kw)
                row.update(status="ok", err_P=abs(s.PR - ref["PR"]), err_nbar_N=abs(s.nbar - ref["nbar"]) / b["N"],
                           err_marg=max(np.abs(s.pi_u - ref["pi_u"]).max(), np.abs(s.pi_d - ref["pi_d"]).max()),
                           flow_gap=s.diag["th_mismatch"], n_quasi_z=s.diag["n_quasi_z"], cond_sys=s.diag["cond_sys"])
            except Exception as e:                                   # noqa: BLE001
                row.update(status="exception", error=str(e)[:80])
        rows.append(row)
    return rows


def phase_b(rows_a):
    rng = np.random.default_rng(SUBSET_SEED)
    tasks = []
    blocks = {(f, i): blk for f, i, blk in all_blocks()}
    for family in list(FAMILIES) + ["decomposition"]:
        cand = [r for r in rows_a if r["family"] == family and r["status"] != "exception"]
        k = ORACLE_DECOMP if family == "decomposition" else ORACLE_PER_FAMILY
        pick = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
        tasks += [(family, int(cand[i]["id"]), blocks[(family, int(cand[i]["id"]))], float(cand[i]["zmax"]))
                  for i in pick]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for n, rs in enumerate(ex.map(phase_b_one, tasks, chunksize=4)):
            rows += rs
            if (n + 1) % 50 == 0:
                print("B", n + 1, "/", len(tasks), flush=True)
    write("oracle", rows)


def write(name, rows):
    os.makedirs(RES, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, f"{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def read(name):
    with open(os.path.join(RES, f"{name}.csv")) as fh:
        return list(csv.DictReader(fh))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["A", "B"]
    rows_a = phase_a() if "A" in todo else read("bbsolver")
    if "B" in todo:
        phase_b(rows_a)
