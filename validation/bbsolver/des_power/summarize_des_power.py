"""Power of the comparison with the simulator, from results/des_runs.csv (see run_des_power.py).

For each block and quantity (P, nbar):
- sd: standard deviation of one simulation run;
- mde5: smallest error of the solver that the stored protocol (5 runs, 95 % Student-t interval) would flag
  with probability 80 % (noncentral t, 4 degrees of freedom);
- diff, t: bbsolver minus the mean of all runs, and that difference over its standard error;
- mde_all: as mde5, for the test with all runs;
- cover: fraction of disjoint groups of 5 runs whose 95 % interval contains the bbsolver value (expected 0.95);
- flag_boot: check of mde5 without the normal assumption: fraction of 20 000 resampled groups of 5 runs
  that flag a value displaced by mde5 from the mean of all runs (expected 0.80).
Errors on P are relative to P, errors on nbar to the buffer size N, both in percent.

Usage: python validation/bbsolver/des_power/summarize_des_power.py   -> results/power_summary.csv
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BB = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(BB))
for p in (ROOT, BB, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from tm_markov_engines.bbsolver import solve_block  # noqa: E402
from run_des_power import OUT, RUNS, distinct_blocks  # noqa: E402


def ncp_for_power(df, power=0.80, alpha=0.05):
    """Noncentrality at which the two-sided t test rejects with probability `power`."""
    c = stats.t.ppf(1 - alpha / 2, df)
    return brentq(lambda d: stats.nct.sf(c, df, d) + stats.nct.cdf(-c, df, d) - power, 0.5, 8.0)


def main():
    with open(OUT) as fh:
        runs = list(csv.DictReader(fh))
    ncp5, ncp_all = ncp_for_power(4), ncp_for_power(RUNS - 1)
    c5 = stats.t.ppf(0.975, 4)
    rng = np.random.default_rng(1)
    rows = []
    for name, (mu_u, lam_u, mu_d, lam_d, N) in distinct_blocks().items():
        s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
        for q, value, ref in (("P", s.PR, s.PR), ("nbar", s.nbar, N)):
            x = np.array([float(r[q]) for r in runs if r["case"] == name])
            assert x.size == RUNS, f"{name}: {x.size} runs"
            sd = x.std(ddof=1)
            mde5, mde_all = ncp5 * sd / np.sqrt(5), ncp_all * sd / np.sqrt(RUNS)
            g = x.reshape(-1, 5)
            hw = c5 * g.std(axis=1, ddof=1) / np.sqrt(5)
            boot = rng.choice(x, (20000, 5))
            flag = np.abs(boot.mean(axis=1) - (x.mean() + mde5)) > c5 * boot.std(axis=1, ddof=1) / np.sqrt(5)
            rows.append(dict(case=name, quantity=q, bbsolver=value, sim_mean=x.mean(), sd=sd,
                             diff_pct=100 * (value - x.mean()) / ref,
                             t=(value - x.mean()) / (sd / np.sqrt(RUNS)),
                             mde5_pct=100 * mde5 / ref, mde_all_pct=100 * mde_all / ref,
                             cover=np.mean(np.abs(g.mean(axis=1) - value) <= hw), flag_boot=flag.mean(),
                             shapiro_p=stats.shapiro(x).pvalue))
    with open(os.path.join(HERE, "results", "power_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    m = len(rows)
    t_bonf = stats.t.ppf(1 - 0.05 / (2 * m), RUNS - 1)
    for q in ("P", "nbar"):
        r = [x for x in rows if x["quantity"] == q]
        for key in ("mde5_pct", "mde_all_pct"):
            v = [x[key] for x in r]
            print(f"{q} {key}: min {min(v):.3f}  median {np.median(v):.3f}  max {max(v):.3f}")
        print(f"{q} max |diff_pct| = {max(abs(x['diff_pct']) for x in r):.3f}")
    print(f"comparisons: {m}; max |t| = {max(abs(x['t']) for x in rows):.2f} (Bonferroni 5 % limit {t_bonf:.2f}); "
          f"|t| > 1.98: {sum(abs(x['t']) > stats.t.ppf(0.975, RUNS - 1) for x in rows)}")
    print(f"mean coverage of 5-run intervals = {np.mean([x['cover'] for x in rows]):.3f}; "
          f"mean flag rate at mde5 = {np.mean([x['flag_boot'] for x in rows]):.3f}; "
          f"smallest Shapiro p = {min(x['shapiro_p'] for x in rows):.4f}")


if __name__ == "__main__":
    main()
