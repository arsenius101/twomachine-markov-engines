"""Figures and tables of the heuristics study from results/drift.csv and results/tau.csv.

Usage: python validation/bbsolver/drift_tau/summarize_drift_tau.py
Writes results/drift.png, results/minimax.png, results/SUMMARY.md
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FLOOR = 1e-16
FAIL_Y = 3.0


def load(name):
    with open(os.path.join(RES, f"{name}.csv")) as fh:
        return list(csv.DictReader(fh))


def f(x, k):
    v = x.get(k, "")
    return float(v) if v not in ("", None) else np.nan


def err(x, k):
    return FAIL_Y if x["status"] != "ok" else max(f(x, k), FLOOR)


def tol_label(t):
    return "0" if t == 0 else f"{t:.0e}"


def drift_figure(rows):
    blocks = list(dict.fromkeys(x["block"] for x in rows))
    tols = sorted({f(x, "drift_tol") for x in rows}, reverse=True)
    show = [t for t in tols if t in (1e-4, 1e-6, 1e-8, 1e-10, 0.0)]
    cmap = plt.get_cmap("viridis", len(show))
    fig, axes = plt.subplots(1, len(blocks), figsize=(4 * len(blocks), 3.8), sharey=True)
    for ax, b in zip(axes, blocks):
        for c, t in enumerate(show):
            sel = sorted([x for x in rows if x["block"] == b and f(x, "drift_tol") == t and f(x, "delta") != 0],
                         key=lambda x: abs(f(x, "delta")))
            xs = sorted({abs(f(x, "delta")) for x in sel})
            ys = [max(err(x, "err_nbar_N") for x in sel if abs(f(x, "delta")) == a) for a in xs]
            ax.loglog(xs, ys, "o-", ms=3, lw=1, color=cmap(c), label=f"drift_tol = {tol_label(t)}")
        ax.loglog([1e-14, 1e-1], [4.2e-14, 4.2e-1], "k:", lw=0.8)
        ax.set_title(b, fontsize=10)
        ax.set_xlabel("|δ|  (worse of ±δ)")
        ax.set_ylim(1e-14, 10)
        ax.axhspan(1, 10, color="0.9")
        ax.grid(True, lw=0.3)
    axes[0].set_ylabel("|n̄ − n̄_ref| / N")
    axes[0].text(2e-14, 3e-13, "4.2·|δ|", fontsize=7)
    axes[-1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "drift.png"), dpi=150)


def minimax(rows):
    """Worst error over all blocks and all delta, for each threshold."""
    out = {}
    for t in sorted({f(x, "drift_tol") for x in rows}, reverse=True):
        sel = [x for x in rows if f(x, "drift_tol") == t]
        worst = {k: max(err(x, k) for x in sel) for k in ("err_P", "err_nbar_N", "err_marg")}
        worst["exceptions"] = sum(x["status"] != "ok" for x in sel)
        worst["cond_max"] = max(f(x, "cond_sys") for x in sel if x["status"] == "ok")
        worst["per_block"] = {b: max(err(x, "err_nbar_N") for x in sel if x["block"] == b)
                              for b in dict.fromkeys(x["block"] for x in sel)}
        out[t] = worst
    return out


def minimax_figure(mm):
    tols = list(mm)
    xs = [t if t > 0 else 1e-16 for t in tols]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for k, lab in (("err_nbar_N", "|Δn̄|/N"), ("err_P", "|ΔP|"), ("err_marg", "max |Δπ|")):
        ax.loglog(xs, [mm[t][k] for t in tols], "o-", label=lab)
    ax.axvline(np.sqrt(np.finfo(float).eps), color="k", ls=":", lw=0.8)
    ax.text(np.sqrt(np.finfo(float).eps) * 1.3, 2e-3, "√eps", fontsize=8)
    ax.set_xlabel("drift_tol  (0 plotted at 1e-16)")
    ax.set_ylabel("worst error over 4 blocks × 29 δ")
    ax.grid(True, lw=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "minimax.png"), dpi=150)


def flow_gap_check(rows):
    """Does |TH_up - TH_down| reveal the Z-treatment error (bbsolver docstring claim)?"""
    z = [x for x in rows if x["status"] == "ok" and f(x, "n_quasi_z") > 0]
    if not z:
        return None
    r = np.array([[f(x, "flow_gap"), f(x, "err_P"), f(x, "err_nbar_N")] for x in z])
    return dict(n=len(z), gap_min=r[:, 0].min(), gap_max=r[:, 0].max(),
                ratio_P=(r[:, 1] / np.maximum(r[:, 0], 1e-300)), ratio_n=(r[:, 2] / np.maximum(r[:, 0], 1e-300)))


def tau_table(rows):
    by = defaultdict(list)
    for x in rows:
        by[x["variant"]].append(x)
    default = {(x["block"], x.get("N"), x.get("k"), x.get("rep")): x for x in by["default_50_[0.25,2]/N"]}
    md = ["| τ candidates | runs | exceptions | max ΔP vs oracle | max Δn̄/N | max Δπ | max cond(W) | "
          "max cond(system) | max \\|P − P_default\\| |", "|---|---|---|---|---|---|---|---|---|"]
    for v, xs in by.items():
        ok = [x for x in xs if x["status"] == "ok"]
        dd = [abs(f(x, "err_P") - f(default[(x["block"], x.get("N"), x.get("k"), x.get("rep"))], "err_P"))
              for x in ok if default[(x["block"], x.get("N"), x.get("k"), x.get("rep"))]["status"] == "ok"]
        md.append(f"| {v} | {len(xs)} | {len(xs) - len(ok)} | {max(f(x, 'err_P') for x in ok):.1e} "
                  f"| {max(f(x, 'err_nbar_N') for x in ok):.1e} | {max(f(x, 'err_marg') for x in ok):.1e} "
                  f"| {max(f(x, 'cond_W') for x in ok):.1e} | {max(f(x, 'cond_sys') for x in ok):.1e} "
                  f"| {max(dd):.1e} |")
    adv = [x for x in by["between_closest_pair"] if x["status"] == "ok"]
    if adv:
        worst = sorted(adv, key=lambda x: -f(x, "cond_W"))[:5]
        md += ["", "Adversarial cut between the closest pair, five largest cond(W):", "",
               "| block | N / k | cond(W) | ΔP vs oracle | Δn̄/N | ΔP default |", "|---|---|---|---|---|---|"]
        for x in worst:
            dflt = default[(x["block"], x.get("N"), x.get("k"), x.get("rep"))]
            md.append(f"| {x['block']} | {x.get('N')} / {x.get('k') or ''} | {f(x, 'cond_W'):.1e} | {f(x, 'err_P'):.1e} "
                      f"| {f(x, 'err_nbar_N'):.1e} | {f(dflt, 'err_P'):.1e} |")
    return md


if __name__ == "__main__":
    drift = load("drift")
    drift_figure(drift)
    mm = minimax(drift)
    minimax_figure(mm)
    md = ["# Summary (generated by summarize_drift_tau.py)", "", "## Drift threshold: worst error over all blocks and δ", "",
          "| drift_tol | exceptions | max \\|ΔP\\| | max \\|Δn̄\\|/N | max \\|Δπ\\| | max cond(system) | "
          + " | ".join(f"max \\|Δn̄\\|/N {b}" for b in next(iter(mm.values()))["per_block"]) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(next(iter(mm.values()))["per_block"])]
    for t, w in mm.items():
        md.append(f"| {tol_label(t)} | {w['exceptions']} | {w['err_P']:.1e} | {w['err_nbar_N']:.1e} | {w['err_marg']:.1e} "
                  f"| {w['cond_max']:.1e} | " + " | ".join(f"{v:.1e}" for v in w["per_block"].values()) + " |")
    fg = flow_gap_check(drift)
    if fg:
        md += ["", f"Quasi-Z runs (Z treatment of a nonzero drift): {fg['n']}. |TH_up − TH_down| in "
               f"[{fg['gap_min']:.1e}, {fg['gap_max']:.1e}]; ratio |ΔP| / gap in "
               f"[{np.min(fg['ratio_P']):.2g}, {np.max(fg['ratio_P']):.2g}], ratio |Δn̄|/N / gap in "
               f"[{np.min(fg['ratio_n']):.2g}, {np.max(fg['ratio_n']):.2g}]."]
    if os.path.exists(os.path.join(RES, "tau.csv")):
        md += ["", "## Spectral cut τ", ""] + tau_table(load("tau"))
    with open(os.path.join(RES, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
