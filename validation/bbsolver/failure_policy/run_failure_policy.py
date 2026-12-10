"""failure policy of bbsolver, measured against the deterministic oracle.

(1) The 6 blocks refused before the failure-policy study (the first stress run): accuracy after the requalification rule.
(2) Per-state drift threshold (hypothesis of the stress benchmark §4.5): a joint state (i, j) is treated as Z when
        |mu_u[i] - mu_d[j]| <= k * sqrt(eps) * lambda_ij * N,
    lambda_ij = total exit rate of (i, j) in the interior (inference: the buffer moves |d| N / ... in one
    sojourn; the state is effectively Z when that displacement is negligible). Compared with the absolute
    thresholds 1e-6 and 1e-8 (default) on the heuristics-study drift blocks and the stress-benchmark balance subset.

Usage: python validation/bbsolver/failure_policy/run_failure_policy.py      (needs results/oracle_cache.pkl and the heuristics study cache)
Writes results/refused.csv, results/rules.csv, results/SUMMARY.md
"""
import csv
import os
import pickle
import sys
import warnings
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver"), os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"),
          os.path.join(ROOT, "validation", "bbsolver", "naive_tg"), os.path.join(ROOT, "validation", "bbsolver", "stress"),
          os.path.join(ROOT, "validation", "bbsolver", "drift_tau")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from tm_markov_engines.bbsolver import BBsolverError, solve_block
from families import make
from run_drift_tau import drift_blocks

RES = os.path.join(HERE, "results")
EPS = np.finfo(float).eps


REFUSED_FIRST_STRESS_RUN = [("balance", 229), ("balance", 1323), ("balance", 1333), ("balance", 1560),
                        ("balance", 1619), ("balance", 1911)]


def exit_rates(lam_u, lam_d):
    """lambda_ij = sum of off-diagonal rates of Mu in i and of Md in j (joint index i * Id + j)."""
    eu = np.asarray(lam_u, float).copy(); np.fill_diagonal(eu, 0.0)
    ed = np.asarray(lam_d, float).copy(); np.fill_diagonal(ed, 0.0)
    return (eu.sum(1)[:, None] + ed.sum(1)[None, :]).ravel()


def rules(args):
    mu_u, lam_u, mu_d, lam_d, N = args
    lam = exit_rates(lam_u, lam_d)
    out = {"abs 1e-6": 1e-6, "abs 1e-8 (default)": None}
    for k in (0.1, 1.0, 10.0):
        out[f"rate {k:g}·√eps·λN"] = k * np.sqrt(EPS) * lam * N
    for k in (1.0, 10.0, 100.0):                 # variant without N (after the lambda*N rule failed on the stress benchmark)
        out[f"rate {k:g}·√eps·λ"] = k * np.sqrt(EPS) * lam
    return out


def compare(args, ref, tol, capped):
    kw = {} if tol is None else dict(drift_tol=tol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            s = solve_block(*args, warn=False, **kw)
        except BBsolverError as e:
            return dict(status="exception", error=str(e)[:80])
    N = args[4]
    row = dict(status=s.diag["status"], issues="; ".join(i.split(":")[0] for i in s.diag["issues"]),
               err_P=abs(s.PR - ref["PR"]), n_quasi_z=s.diag["n_quasi_z"], n_requalified=s.diag["n_requalified"],
               flow_gap=s.diag["th_mismatch"], err_indicator=s.diag["err_indicator"])
    if not capped:
        row.update(err_nbar_N=abs(s.nbar - ref["nbar"]) / N,
                   err_marg=max(np.abs(s.pi_u - ref["pi_u"]).max(), np.abs(s.pi_d - ref["pi_d"]).max()))
    return row


def main():
    with open(os.path.join(RES, "oracle_cache.pkl"), "rb") as fh:
        policy_cache = pickle.load(fh)
    with open(os.path.join(ROOT, "validation", "bbsolver", "drift_tau", "results", "oracle_cache.pkl"), "rb") as fh:
        heuristics_cache = pickle.load(fh)
    # the 6 blocks refused in the first stress benchmark run (phase A exceptions). Fixed list: after the failure-policy study and exact-deflation fix phase A
    # refuses none, and reading it from bbsolver.csv would silently empty this study
    refused = REFUSED_FIRST_STRESS_RUN

    # (1) formerly refused blocks
    rows1 = []
    for key in refused:
        b, ref = make(*key), policy_cache[key]
        args = (b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"])
        trusted = ref is not None and (ref["PR_est"] < 1e-12 or (ref["PR_est"] < 1e-8 and abs(ref["ord"] - 2) < 0.5))
        r = compare(args, ref, None, ref["capped"]) if ref is not None else dict(status="no oracle")
        rows1.append(dict(family=key[0], id=key[1], delta=b.get("delta"), N=b["N"], oracle_trusted=trusted,
                          oracle_est_P=ref["PR_est"] if ref else "", **r))
    write("refused", rows1)

    # (2) rules on the heuristics-study drift blocks and on the stress-benchmark balance subset
    rows2 = []
    for key, (params, args) in drift_blocks().items():
        ref = heuristics_cache["drift|" + key]
        for name, tol in rules(args).items():
            rows2.append(dict(dataset="heuristics study", block=params["block"], delta=params["delta"], rule=name,
                              **compare(args, ref, tol, False)))
    for key, ref in policy_cache.items():
        if key[0] != "balance" or key in refused or ref is None:
            continue
        if not (ref["PR_est"] < 1e-12 or (ref["PR_est"] < 1e-8 and abs(ref["ord"] - 2) < 0.5)):
            continue
        b = make(*key)
        args = (b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"])
        for name, tol in rules(args).items():
            rows2.append(dict(dataset="stress-benchmark balance", block=f"balance/{key[1]}", delta=b.get("delta"), rule=name,
                              **compare(args, ref, tol, ref["capped"])))
    write("rules", rows2)
    summary(rows1, rows2)


def summary(rows1, rows2):
    md = ["# Summary (generated by run_failure_policy.py)", "", "## Formerly refused blocks (the first stress run)", "",
          "| block | δ | N | oracle trusted | status | requalified | \\|ΔP\\| | \\|Δn̄\\|/N | issues |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows1:
        md.append(f"| {r['family']}/{r['id']} | {r['delta']:.1e} | {r['N']:.3g} | {r['oracle_trusted']} | {r['status']} "
                  f"| {r.get('n_requalified', '')} | {r.get('err_P', float('nan')):.1e} "
                  f"| {r.get('err_nbar_N', float('nan')):.1e} | {r.get('issues', '')} |")
    md += ["", "## Drift threshold rules", "",
           "| dataset | rule | blocks | exceptions | warnings | max \\|ΔP\\| | p95 \\|ΔP\\| | max \\|Δn̄\\|/N | "
           "better / worse / equal than default on ΔP (±10 %) |", "|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows2:
        by[(r["dataset"], r["rule"])].append(r)
    for (ds, rule), rs in by.items():
        ok = [r for r in rs if r["status"] != "exception"]
        e = [r["err_P"] for r in ok]
        en = [r["err_nbar_N"] for r in ok if "err_nbar_N" in r]
        dflt = {(r["block"], r["delta"]): r for r in by[(ds, "abs 1e-8 (default)")]}
        bw = [0, 0, 0]
        for r in ok:
            d = dflt[(r["block"], r["delta"])].get("err_P", np.nan)
            a = r["err_P"]
            bw[0 if a < 0.9 * d else (1 if a > 1.1 * d else 2)] += 1
        md.append(f"| {ds} | {rule} | {len(rs)} | {len(rs) - len(ok)} | {sum(r['status'] == 'warning' for r in ok)} "
                  f"| {max(e):.1e} | {np.quantile(e, .95):.1e} | {max(en) if en else float('nan'):.1e} "
                  f"| {bw[0]} / {bw[1]} / {bw[2]} |")
    with open(os.path.join(RES, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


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
    main()
