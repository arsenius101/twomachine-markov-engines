"""The two heuristics of bbsolver, checked against the deterministic oracle.

Full study: validation/bbsolver/drift_tau/README.md. These tests keep the main findings as regressions:
- the drift threshold trades a Z-treatment error ~4|delta| against an eps/|delta| error;
  the default 1e-8 sits at the crossover;
- the flow gap bounds the Z-treatment error on P;
- the spectral cut tau is irrelevant inside the default rule, and the rule avoids the two
  failure modes of a badly placed cut.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"))

from tm_markov_engines import bbsolver                                           # noqa: E402
from tm_markov_engines.bbsolver import solve_block                         # noqa: E402
from fd_oracle import solve_fd                           # noqa: E402
from tm_markov_engines.markovgen import generator_from_rates                    # noqa: E402

TWO_U = generator_from_rates(np.array([[0, .01], [.1, 0]]))
TWO_D = generator_from_rates(np.array([[0, .015], [.15, 0]]))
N2 = 10.0


def two_state(delta):
    return np.array([1.0 + delta, 0]), TWO_U, np.array([1.0, 0]), TWO_D, N2


def oracle(args, M0=4000):
    runs = [solve_fd(*args, M0 * k) for k in (1, 2, 4, 8)]

    def lim(q):
        f = [getattr(r, q) for r in runs]
        R1 = [2 * f[k + 1] - f[k] for k in range(3)]
        return (4 * R1[2] - R1[1]) / 3
    return {q: lim(q) for q in ("PR", "nbar")}


@pytest.fixture(scope="module")
def refs():
    return {d: oracle(two_state(d)) for d in (1e-6, -1e-6, 1e-9, -1e-14)}


def test_default_threshold_is_sqrt_eps():
    assert bbsolver.DRIFT_TOL == 1e-8


@pytest.mark.parametrize("delta", [1e-6, -1e-6])
def test_former_threshold_cost_is_gone(refs, delta):
    """|delta| = 1e-6: the old default (Z treatment) cost ~4e-6 on nbar/N; the new one keeps
    the drift and is exact to the oracle's resolution."""
    args, ref = two_state(delta), refs[delta]
    new = solve_block(*args)
    old = solve_block(*args, drift_tol=1e-6, warn=False)
    assert new.diag["n_quasi_z"] == 0 and new.diag["status"] == "ok"
    assert abs(new.nbar - ref["nbar"]) / N2 < 1e-9 and abs(new.PR - ref["PR"]) < 1e-10
    if old.diag["n_quasi_z"]:            # +1e-6 is quasi-Z under the old rule (-1e-6 is just above it)
        assert abs(old.nbar - ref["nbar"]) / N2 > 1e-6
        # failure-policy study: the error of the old threshold is now reported (flow gap above TH_RTOL)
        assert old.diag["status"] == "warning" and old.diag["issues"][0].startswith("flow_gap")


def test_a_threshold_is_needed(refs):
    """delta = -1e-14 kept as a drift (drift_tol = 0): Lambda has entries ~1e12, error ~2e-2.
    (For this block delta = +1e-14 happens to survive; the sign that fails depends on the block,
    see validation/bbsolver/drift_tau/results/drift.csv.)"""
    args, ref = two_state(-1e-14), refs[-1e-14]
    assert abs(solve_block(*args, drift_tol=0.0, warn=False).nbar - ref["nbar"]) / N2 > 1e-4
    assert abs(solve_block(*args).nbar - ref["nbar"]) / N2 < 1e-12


def test_flow_gap_bounds_the_z_treatment_error(refs):
    args, ref = two_state(1e-9), refs[1e-9]
    s = solve_block(*args)
    assert s.diag["n_quasi_z"] > 0
    gap = s.diag["th_mismatch"]
    assert 0 < gap < 1e-8
    assert abs(s.PR - ref["PR"]) <= 0.4 * gap + 1e-12
    assert abs(s.nbar - ref["nbar"]) / N2 <= 10 * gap + 1e-12


def erlang(k_f, mttf, k_r, mttr, mu):
    n = k_f + k_r
    lam = np.zeros((n, n))
    for i in range(k_f):
        lam[i, i + 1] = k_f / mttf
    for i in range(k_f, n):
        lam[i, (i + 1) % n] = k_r / mttr
    return np.r_[np.full(k_f, mu), np.zeros(k_r)], generator_from_rates(lam)


@pytest.mark.parametrize("cands", [lambda N: np.linspace(0.25 / N, 2 / N, 5),
                                   lambda N: np.linspace(0.05 / N, 0.5 / N, 50),
                                   lambda N: [1.0 / N]])
def test_tau_inside_the_default_rule_does_not_matter(cands):
    args = (*erlang(6, 200, 6, 6.67, 1.2), *erlang(6, 100, 6, 10, 1.0), 10.0)
    a, b = solve_block(*args), solve_block(*args, tau_candidates=cands(10.0))
    assert abs(a.PR - b.PR) < 1e-12 and abs(a.nbar - b.nbar) < 1e-10


def test_cut_between_the_closest_eigenvalues_breaks_sylvester():
    """Erlang 10 x 10 phases: two eigenvalues almost coincide; a cut between them makes the
    Sylvester equation ill-conditioned (cond(W) ~ 1e21) and P wrong; the default rule keeps
    cond(W) small."""
    args = (*erlang(10, 200, 10, 6.67, 1.2), *erlang(10, 100, 10, 10, 1.0), 10.0)
    good = solve_block(*args)
    r = np.unique(np.round(np.sort(good.diag["eig_Lambda"].real), 14))
    i = int(np.argmin(np.diff(r)))
    bad = solve_block(*args, tau_candidates=[0.5 * (r[i] + r[i + 1])], warn=False)
    assert good.diag["cond_W"] < 1e3
    assert bad.diag["cond_W"] > 1e15
    assert abs(bad.PR - good.PR) > 1e-3
