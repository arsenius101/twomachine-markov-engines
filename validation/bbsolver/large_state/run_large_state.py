"""bbsolver on large state spaces: accuracy and run time as a function of S = Iu * Id.

Accuracy needs a reference that stays exact at any size. Construction (inference): a small block is
"unlumped". Every state of each machine is split into m copies with the same processing rate; the rate
a -> b of the small machine is spread at random over the m copies of b, with the same total from every copy
of a; copies of the same state exchange arbitrary random rates. The large chain is then strongly lumpable
(Kemeny & Snell, Finite Markov Chains, Ch. 6) onto the small one, and the operation-dependent factors
depend on the processing rates only. So P, nbar and the aggregated state probabilities of the large block
are exactly those of the small block.

Run time is measured on random blocks of three families, and two more checks are recorded on them: the
solver's own status and the reversal identity (swap the machines: same P, nbar -> N - nbar).

Usage: OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py [lumped|random] [S_max]
Writes results/lumped.csv and results/random.csv.
"""
import csv
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
BB = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(BB))
for p in (ROOT, BB, os.path.join(BB, "stress")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import cases  # noqa: E402
import families  # noqa: E402
from tm_markov_engines.bbsolver import NumericalWarning, solve_block  # noqa: E402
from tm_markov_engines.markovgen import generator_from_rates  # noqa: E402

RES = os.path.join(HERE, "results")


def unlump(mu, lam, m, rng):
    """Split every state into m copies; returns (mu, lam) of the strongly lumpable chain."""
    n = len(mu)
    scale = np.abs(np.diag(lam)).mean()
    R = np.zeros((n * m, n * m))
    for a in range(n):
        for b in range(n):
            block = R[a * m:(a + 1) * m, b * m:(b + 1) * m]
            if a == b:
                block[:] = scale * 10.0 ** rng.uniform(-1, 1, (m, m))
            elif lam[a, b] > 0:
                w = rng.dirichlet(np.ones(m), size=m)
                block[:] = lam[a, b] * w
    return np.repeat(mu, m), generator_from_rates(R)


def base_blocks():
    """Small blocks with a known answer, checked elsewhere against the deterministic reference."""
    tg = cases.suite_tg_example()
    multi = cases.suite_multistate()
    units = cases.suite_unit_test_blocks()
    out = {"tg_mu1.2": tg["tg_example_mu_u_1.2"], "tg_balanced": tg["tg_example_mu_u_1.0"],
           "multistate_1": multi["multistate_1"], "two_state_equal": units["two_state_Z"]}
    mu_u, lam_u, _, _, _ = units["three_state_partial"]
    out["identical_N1000"] = (mu_u, lam_u, mu_u.copy(), lam_u.copy(), 1000.0)  # nbar = N / 2 exactly
    return out


def timed(block):
    mu_u, lam_u, mu_d, lam_d, N = block
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)  # the status is read from diag
        t = time.perf_counter()
        s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
        return s, time.perf_counter() - t


def writer(name, fields):
    fh = open(os.path.join(RES, f"{name}.csv"), "w", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    return fh, w


def run_lumped(s_max):
    fh, w = writer("lumped", ["base", "copies", "S", "N", "dP", "dnbar_over_N", "dpi_max", "status",
                              "seconds"])
    for name, (mu_u, lam_u, mu_d, lam_d, N) in base_blocks().items():
        ref, _ = timed((mu_u, lam_u, mu_d, lam_d, N))
        n_u, n_d = len(mu_u), len(mu_d)
        S0 = n_u * n_d
        for S_target in (100, 200, 400, 800, 1600, 3200):
            m = int(round(np.sqrt(S_target / S0)))
            S = S0 * m * m
            if m < 2 or S > s_max:
                continue
            rng = np.random.default_rng([2026, S_target, n_u, n_d])
            big = (*unlump(mu_u, lam_u, m, rng), *unlump(mu_d, lam_d, m, rng), N)
            s, sec = timed(big)
            pi_u = s.pi_u.reshape(n_u, m).sum(axis=1)
            pi_d = s.pi_d.reshape(n_d, m).sum(axis=1)
            exact_nbar = N / 2 if name == "identical_N1000" else ref.nbar
            row = dict(base=name, copies=m, S=S, N=f"{N:g}", dP=abs(s.PR - ref.PR),
                       dnbar_over_N=abs(s.nbar - exact_nbar) / N,
                       dpi_max=max(np.abs(pi_u - ref.pi_u).max(), np.abs(pi_d - ref.pi_d).max()),
                       status=s.diag["status"], seconds=round(sec, 3))
            w.writerow(row)
            fh.flush()
            print(row, flush=True)
    fh.close()


def random_block(family, n_states, seed):
    rng = np.random.default_rng([2026, n_states, seed, len(family)])
    if family == "dense":        # rates over 6 decades, as the stress family of the same name
        out = []
        for _ in range(2):
            mu = families._rates(rng, n_states)
            out += [mu, families._chain(rng, n_states)]
    elif family == "moderate":   # rates over 2 decades, partial processing rates
        out = []
        for _ in range(2):
            mu = rng.choice([0.0, 0.6, 0.9, 1.0, 1.3], n_states, p=[0.3, 0.1, 0.2, 0.2, 0.2])
            out += [mu, families._chain(rng, n_states, -3.0, -1.0)]
    elif family == "erlang":     # up and down times with n_states / 2 phases each
        out = []
        for mu, mttf, mttr in ((1.1, 100.0, 10.0), (1.0, 80.0, 12.0)):
            k = n_states // 2
            mu_v, lam = cases.erlang(k, mttf, k, mttr, mu)
            out += [mu_v, lam]
    return (*out, 100.0)


def run_random(s_max):
    fh, w = writer("random", ["family", "seed", "S", "status", "flow_gap", "mass_error", "min_prob",
                              "reversal_dP", "reversal_dnbar_over_N", "seconds"])
    print(f"numpy {np.__version__}, scipy {scipy.__version__}, cpus {os.cpu_count()}, "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    for n_states in (4, 6, 10, 14, 20, 28, 40, 56):
        if n_states ** 2 > s_max:
            break
        for family in ("moderate", "dense", "erlang"):
            for seed in range(1 if family == "erlang" else 3):
                mu_u, lam_u, mu_d, lam_d, N = random_block(family, n_states, seed)
                try:
                    s, sec = timed((mu_u, lam_u, mu_d, lam_d, N))
                    r, _ = timed((mu_d, lam_d, mu_u, lam_u, N))
                    row = dict(family=family, seed=seed, S=n_states ** 2, status=s.diag["status"],
                               flow_gap=s.diag["th_mismatch"], mass_error=abs(s.diag["total_mass"] - 1),
                               min_prob=s.diag["min_prob"], reversal_dP=abs(s.PR - r.PR),
                               reversal_dnbar_over_N=abs(s.nbar - (N - r.nbar)) / N, seconds=round(sec, 3))
                except ValueError as e:   # BBsolverError: recorded, not hidden
                    row = dict(family=family, seed=seed, S=n_states ** 2, status=f"error: {e}")
                w.writerow(row)
                fh.flush()
                print(row, flush=True)
    fh.close()


if __name__ == "__main__":
    what = sys.argv[1]
    s_max = int(sys.argv[2]) if len(sys.argv) > 2 else 3200
    {"lumped": run_lumped, "random": run_random}[what](s_max)
