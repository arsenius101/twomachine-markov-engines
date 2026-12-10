"""bbsolver vs the deterministic finite-difference oracle (validation/bbsolver/fd_oracle).

The oracle discretises the buffer level and solves a finite CTMC; its error is O(h) and is
removed by two Richardson steps. Unlike tests/oracle.py (event-driven, statistical), the
comparison has no noise: tolerances below are set by the measured oracle error, not by a
confidence interval. Full study: validation/bbsolver/fd_oracle/README.md.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"))

from tm_markov_engines.bbsolver import solve_block                             # noqa: E402
from fd_oracle import richardson, slow_down_factors, solve_fd  # noqa: E402
from test_bbsolver import CASES                              # noqa: E402

M0 = 50   # levels 50, 100, 200, 400: about 1 s per block


def extrapolated(args, od=True, M0=M0):
    runs = [solve_fd(*args, M0 * k, operation_dependent=od) for k in (1, 2, 4, 8)]

    def lim(q):
        f = [getattr(r, q) for r in runs]
        R1 = [2 * f[k + 1] - f[k] for k in range(3)]
        return (4 * R1[2] - R1[1]) / 3, np.abs((4 * R1[2] - R1[1]) / 3 - R1[2])
    return runs, lim


def test_slow_down_factors_are_cg_eq1():
    f_u, f_d = slow_down_factors([1.2, 0.0], [1.0, 0.0])
    np.testing.assert_allclose(f_d, [[1.0, 1.0], [0.0, 1.0]])        # Md starved by Mu down: frozen
    np.testing.assert_allclose(f_u, [[1.0 / 1.2, 0.0], [1.0, 1.0]])  # Mu blocked by Md: slowed / frozen


@pytest.mark.parametrize("name", ["two_state_Z", "three_state_partial"])
def test_discrete_chain_is_a_proper_distribution_and_conserves_flow(name):
    r = solve_fd(*CASES[name], 100)
    assert abs(r.diag["mass"] - 1) < 1e-12 and r.diag["min_p"] > -1e-14
    assert abs(r.TH_up - r.TH_down) < 1e-12
    assert r.diag["residual"] < 1e-12


def test_convergence_is_first_order_then_second_order_after_richardson():
    runs, _ = extrapolated(CASES["three_state_partial"])
    f = [r.PR for r in runs]
    q = np.log2(abs(f[1] - f[2]) / abs(f[2] - f[3]))
    R1 = [2 * f[k + 1] - f[k] for k in range(3)]
    q1 = np.log2(abs(R1[0] - R1[1]) / abs(R1[1] - R1[2]))
    assert q == pytest.approx(1.0, abs=0.05)
    assert q1 == pytest.approx(2.0, abs=0.15)


def test_richardson_recovers_a_known_expansion():
    f = lambda h: 0.7 + 0.3 * h - 0.02 * h ** 2             # noqa: E731
    e = richardson(f(1.0), f(0.5), f(0.25))
    assert float(e.order) == pytest.approx(1.0, abs=0.1)
    e2 = richardson(f(1.0), f(0.5), f(0.25), q_assumed=1.0)
    assert float(e2.value) == pytest.approx(2 * f(0.25) - f(0.5), rel=1e-12)
    assert abs(float(e2.value) - 0.7) < abs(f(0.25) - 0.7) / 20     # the O(h) term is gone


@pytest.mark.parametrize("name,od", [(n, True) for n in CASES] + [("three_state_partial", False)])
def test_bbsolver_matches_the_oracle_limit(name, od):
    args = CASES[name]
    s = solve_block(*args, operation_dependent=od)
    _, lim = extrapolated(args, od)
    N = float(args[4])
    for q, scale in (("PR", 1.0), ("nbar", N), ("p_empty", 1.0), ("p_full", 1.0)):
        val, est = lim(q)
        assert abs(getattr(s, q) - val) <= 10 * est + 1e-9 * scale, (q, getattr(s, q), val, est)
    for q in ("p0", "pN", "pi_u", "pi_d"):
        val, est = lim(q)
        assert np.all(np.abs(getattr(s, q) - val) <= 10 * est + 1e-9), q
