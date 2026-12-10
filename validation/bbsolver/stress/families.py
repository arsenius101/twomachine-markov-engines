"""Random block families of the stress benchmark.

Every block is a deterministic function of (family, seed), so any row of the results can be
regenerated with `make(family, seed)`. Each returns a dict with mu_u, lam_u, mu_d, lam_d, N
(and psi_u, psi_d = None).

Families (inference: chosen to cover the situations that break direct implementations, literal-TG study/heuristics study):
  dense       2..12 states per machine, rates log-uniform over 6 decades (1e-4 .. 1e2), processing
              rates log-uniform in [0.1, 10] with 30 % down states, N log-uniform in [0.1, 1e4]
  balance     as dense, plus one pair (i, j) with mu_d[j] = mu_u[i] (1 + delta),
              delta = +-10^U(-14, -2) or exactly 0
  zheavy      processing rates drawn from {0, 0.5, 1, 1.5} on both sides: many exact Z states
  erlang      Erlang up/down times, 1..10 phases each, MTTF 10^U(1, 4), MTTR 10^U(0, 2.5)
  identical   Md = Mu (same chain and rates): balanced capacities, defective Lambda likely
"""
import numpy as np

from tm_markov_engines.markovgen import generator_from_rates

FAMILIES = ("dense", "balance", "zheavy", "erlang", "identical")
_FAM_ID = {f: i for i, f in enumerate(FAMILIES)}


def _rng(family, seed):
    return np.random.default_rng([2026, _FAM_ID[family], seed])


def _chain(rng, n, lo=-4.0, hi=2.0):
    """Irreducible generator: random sparse rates log-uniform in [10^lo, 10^hi] plus a cycle."""
    dens = rng.uniform(0.2, 1.0)
    R = 10.0 ** rng.uniform(lo, hi, (n, n)) * (rng.random((n, n)) < dens)
    perm = rng.permutation(n)
    R[perm, np.roll(perm, -1)] += 10.0 ** rng.uniform(lo, hi, n)
    np.fill_diagonal(R, 0.0)
    return generator_from_rates(R)


def _rates(rng, n):
    mu = 10.0 ** rng.uniform(-1, 1, n)
    mu[rng.random(n) < 0.3] = 0.0
    if mu.max() == 0:
        mu[0] = 10.0 ** rng.uniform(-1, 1)
    return mu


def _valid(mu_u, mu_d):
    d = mu_u[:, None] - mu_d[None, :]
    return (d > 0).any() and (d < 0).any()


def _erlang(rng, mu):
    kf, kr = rng.integers(1, 11, 2)
    mttf, mttr = 10.0 ** rng.uniform(1, 4), 10.0 ** rng.uniform(0, 2.5)
    n = kf + kr
    R = np.zeros((n, n))
    for i in range(kf):
        R[i, i + 1] = kf / mttf
    for i in range(kf, n):
        R[i, (i + 1) % n] = kr / mttr
    return np.r_[np.full(kf, mu), np.zeros(kr)], generator_from_rates(R)


def make(family, seed):
    rng = _rng(family, seed)
    for _ in range(100):
        N = float(10.0 ** rng.uniform(-1, 4))
        if family in ("dense", "balance", "zheavy"):
            Iu, Id = rng.integers(2, 13, 2)
            if family == "zheavy":
                levels = np.array([0.0, 0.5, 1.0, 1.5])
                mu_u, mu_d = rng.choice(levels, Iu), rng.choice(levels, Id)
            else:
                mu_u, mu_d = _rates(rng, Iu), _rates(rng, Id)
            extra = {}
            if family == "balance":
                i = int(rng.choice(np.flatnonzero(mu_u > 0)))
                j = int(rng.integers(Id))
                delta = 0.0 if rng.random() < 0.1 else float(rng.choice([-1, 1]) * 10.0 ** rng.uniform(-14, -2))
                mu_d[j] = mu_u[i] * (1.0 + delta)
                extra = dict(delta=delta)
            lam_u, lam_d = _chain(rng, Iu), _chain(rng, Id)
        elif family == "erlang":
            mu_u, lam_u = _erlang(rng, rng.uniform(0.5, 2.0))
            mu_d, lam_d = _erlang(rng, rng.uniform(0.5, 2.0))
            extra = {}
        elif family == "identical":
            Iu = int(rng.integers(2, 13))
            mu_u = _rates(rng, Iu)
            lam_u = _chain(rng, Iu)
            mu_d, lam_d = mu_u.copy(), lam_u.copy()
            extra = {}
        else:
            raise ValueError(family)
        if _valid(mu_u, mu_d):
            return dict(mu_u=mu_u, lam_u=lam_u, mu_d=mu_d, lam_d=lam_d, N=N, psi_u=None, psi_d=None, **extra)
    raise RuntimeError(f"no valid block for {family}/{seed}")
