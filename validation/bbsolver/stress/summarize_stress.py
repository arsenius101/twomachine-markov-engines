"""Tables and figures of the stress benchmark from results/bbsolver.csv and results/oracle.csv.

Usage: python validation/bbsolver/stress/summarize_stress.py
Writes results/SUMMARY.md, results/errors.png, results/runtime.png
"""
import csv
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ORDER = ("dense", "balance", "zheavy", "erlang", "identical", "decomposition")
FLAGS = ("exception", "flow_gap", "mass", "negative", "imag", "cond")
FLOOR = 1e-17


def read(name):
    with open(os.path.join(RES, f"{name}.csv")) as fh:
        return list(csv.DictReader(fh))


def num(x, k):
    v = x.get(k, "")
    return float(v) if v not in ("", None) else np.nan


def q(vals, p):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return np.quantile(v, p) if v.size else np.nan


def table_a(rows):
    md = ["## Phase A: diagnostics on every block", "",
          "| family | blocks | S (max) | N range | clean | " + " | ".join(FLAGS) +
          " | time median / p95 / max (ms) |", "|---|---|---|---|---|" + "---|" * len(FLAGS) + "---|"]
    for fam in ORDER:
        r = [x for x in rows if x["family"] == fam]
        if not r:
            continue
        c = Counter(f for x in r for f in x["flags"].split(";") if f)
        t = [num(x, "time_ms") for x in r]
        md.append(f"| {fam} | {len(r)} | {max(int(x['S']) for x in r)} | "
                  f"{min(num(x, 'N') for x in r):.2g} – {max(num(x, 'N') for x in r):.3g} | "
                  f"{sum(x['status'] == 'clean' for x in r)} | " + " | ".join(str(c[f]) for f in FLAGS) +
                  f" | {q(t, .5):.1f} / {q(t, .95):.1f} / {max(t):.0f} |")
    tot = len(rows)
    md += ["", f"Total: {tot} blocks, {sum(x['status'] == 'clean' for x in rows)} clean, "
           f"{sum(x['status'] == 'exception' for x in rows)} exceptions."]
    return md


def diag_dist(rows):
    ok = [x for x in rows if x["status"] != "exception"]
    md = ["", "Diagnostics over the solved blocks (median / p95 / max):", "",
          "| quantity | median | p95 | max |", "|---|---|---|---|"]
    for k, lab in (("flow_gap", "\\|TH_up − TH_down\\|"), ("mass_err", "\\|mass − 1\\|"), ("cond_sys", "cond(closure)"),
                   ("cond_W", "cond(W)"), ("zposN", "growth exponent z⁺N (avoided by the dichotomic form)")):
        v = [num(x, k) for x in ok]
        md.append(f"| {lab} | {q(v, .5):.1e} | {q(v, .95):.1e} | {np.nanmax(v):.1e} |")
    neg = [num(x, "min_prob") for x in ok]
    md.append(f"| min probability | {q(neg, .5):.1e} | {q(neg, .05):.1e} (p5) | {np.nanmin(neg):.1e} (min) |")
    return md


def table_b(rows):
    md = ["", "## Phase B: bbsolver vs the deterministic oracle (stratified subset, default drift_tol)", "",
          "| family | picked | oracle trusted (P) | untrusted | median \\|ΔP\\| | p95 | max \\|ΔP\\| | "
          "oracle grid not capped | max \\|Δn̄\\|/N (not capped) | max \\|Δπ\\| (not capped) | runs with \\|ΔP\\| > 1e-6 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    allt = []
    for fam in ORDER:
        r = [x for x in rows if x["family"] == fam and x.get("drift_tol", "default") in ("default", "")]
        if not r:
            continue
        t = [x for x in r if x["oracle"] == "trusted" and x.get("status") == "ok"]
        allt += t
        e = [num(x, "err_P") for x in t]
        nc = [x for x in t if x["oracle_capped"] == "False"]
        md.append(f"| {fam} | {len(r)} | {len(t)} | {len(r) - len(t)} | {q(e, .5):.1e} | {q(e, .95):.1e} | "
                  f"{max(e) if e else np.nan:.1e} | {len(nc)} | "
                  f"{max((num(x, 'err_nbar_N') for x in nc), default=np.nan):.1e} | "
                  f"{max((num(x, 'err_marg') for x in nc), default=np.nan):.1e} | {sum(v > 1e-6 for v in e)} |")
    md += ["", "n̄ and π are compared only where the oracle grid was not capped: on capped grids (N of thousands) "
           "the oracle resolves P but not the levels and marginals, and refining it shrinks the difference "
           "(README §4.3)."]
    bad = [x for x in allt if num(x, "err_P") > 1e-6 or (x["oracle_capped"] == "False" and num(x, "err_nbar_N") > 1e-6)]
    if bad:
        md += ["", "Runs with error above 1e-6 (trusted oracle):", "",
               "| family | id | S | N | ΔP | Δn̄/N | flow gap | quasi-Z | cond |", "|---|---|---|---|---|---|---|---|---|"]
        for x in sorted(bad, key=lambda x: -num(x, "err_P"))[:20]:
            md.append(f"| {x['family']} | {x['id']} | {x['S']} | {num(x, 'N'):.3g} | {num(x, 'err_P'):.1e} | "
                      f"{num(x, 'err_nbar_N'):.1e} | {num(x, 'flow_gap'):.1e} | {x['n_quasi_z']} | {num(x, 'cond_sys'):.1e} |")
    unt = [x for x in rows if x["oracle"] != "trusted"]
    md += ["", f"Oracle not trusted or not run: {len(unt)} of {len(rows)} rows "
           f"({dict(Counter(x['oracle'] for x in unt))}). Untrusted means the grid could not resolve the block "
           "within the state cap (stiff blocks: fast rates, long buffers); those blocks are covered by phase A only."]
    return md, allt


def table_balance(rows):
    r = [x for x in rows if x["family"] == "balance" and x["oracle"] == "trusted" and x.get("status") == "ok"]
    if not r:
        return []
    md = ["", "## heuristics follow-up: drift threshold on the balance family (trusted oracle)", "",
          "| drift_tol | runs | max \\|ΔP\\| | max \\|Δn̄\\|/N | p95 \\|Δn̄\\|/N | runs with \\|Δn̄\\|/N > 1e-6 |",
          "|---|---|---|---|---|---|"]
    for tol in ("1e-06", "default", "1e-10"):
        s = [x for x in r if x["drift_tol"] == tol]
        if not s:
            continue
        e = [num(x, "err_nbar_N") for x in s]
        lab = "1e-8 (default)" if tol == "default" else tol
        md.append(f"| {lab} | {len(s)} | {max(num(x, 'err_P') for x in s):.1e} | {max(e):.1e} | {q(e, .95):.1e} | "
                  f"{sum(v > 1e-6 for v in e)} |")
    return md


def figures(rows_a, trusted):
    fig, ax = plt.subplots(figsize=(6, 4))
    for fam in ORDER:
        e = np.sort([max(num(x, "err_P"), FLOOR) for x in trusted if x["family"] == fam])
        if e.size:
            ax.semilogx(e, np.arange(1, e.size + 1) / e.size, label=f"{fam} ({e.size})")
    ax.axvline(1e-6, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("|P_bbsolver − P_oracle|")
    ax.set_ylabel("fraction of blocks ≤ x")
    ax.grid(True, lw=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "errors.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for fam in ORDER:
        r = [x for x in rows_a if x["family"] == fam and x["status"] != "exception"]
        ax.loglog([int(x["S"]) for x in r], [num(x, "time_ms") for x in r], ".", ms=2, alpha=0.4, label=fam)
    ax.set_xlabel("joint states S = Iu·Id")
    ax.set_ylabel("bbsolver time (ms)")
    ax.grid(True, lw=0.3)
    ax.legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "runtime.png"), dpi=150)


if __name__ == "__main__":
    a = read("bbsolver")
    md = ["# Summary (generated by summarize_stress.py)", ""] + table_a(a) + diag_dist(a)
    trusted = []
    if os.path.exists(os.path.join(RES, "oracle.csv")):
        b = read("oracle")
        mdb, trusted = table_b(b)
        md += mdb + table_balance(b)
    figures(a, trusted)
    with open(os.path.join(RES, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
