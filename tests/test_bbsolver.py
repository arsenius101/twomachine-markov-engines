"""Tests of the two-machine building block (bbsolver.py).

Layers of evidence, from exact to statistical:
1. exact identities that need no simulation (reversibility, independent marginals
   with time-dependent transitions, N -> infinity limit, flow conservation);
2. regression values of the Tan & Gershwin Sec. 5 example;
3. agreement with the independent event-driven oracle (tests/oracle.py) within
   four standard errors (fixed seeds, hence deterministic);
4. input validation and diagnostics.
"""
import warnings

import numpy as np
import pytest

from tm_markov_engines import bbsolver
from tm_markov_engines.bbsolver import (BBsolverError, NumericalWarning, operation_dependent_psi,
                      solve_block, van_loan_integrals)
from oracle import replicate
from tm_markov_engines.markovgen import generator_from_rates, stationary_distribution


class MachineSpec:
    """Minimal isolated machine (stationary law and average rate) for the tests."""

    def __init__(self, name, mu, lam):
        self.name, self.mu, self.lam = name, np.asarray(mu, float), generator_from_rates(lam)
        self.pi = stationary_distribution(self.lam)
        self.avg_rate = float(self.pi @ self.mu)


# --- fixtures -------------------------------------------------------------------------------
def tg_case(mu_u, mu_d=1.0):
    """Example of TG Sec. 5: Mu with states {1, -1, D1, D-1, DQ}, Md with {1', 0'}.
    Parameters of the TG paper example (p=0.005, r=0.15, p'=0.015, r'=0.15, g=0.01, h=0.2, rQ=0.15).
    TG eqs. (49)-(50)."""
    p, g, h, r, rQ = 0.005, 0.01, 0.20, 0.15, 0.15
    lam_u = [[0, g, p, 0, 0], [0, 0, 0, p, h], [r, 0, 0, 0, 0], [0, r, 0, 0, 0], [rQ, 0, 0, 0, 0]]
    return [mu_u, mu_u, 0, 0, 0], lam_u, [mu_d, 0], [[0, 0.015], [0.15, 0]]


def random_machine(rng, n_states, n_zero=1):
    mu = np.r_[rng.choice([0.5, 0.8, 1.0, 1.2, 1.5], n_states - n_zero), np.zeros(n_zero)]
    lam = rng.uniform(0.01, 0.3, (n_states, n_states))
    np.fill_diagonal(lam, 0.0)
    return mu, lam


CASES = {
    "tg_mu1.2": (*tg_case(1.2), 17.0),
    "tg_mu0.9": (*tg_case(0.9), 17.0),
    "tg_balanced_Z": (*tg_case(1.0), 17.0),
    "two_state_Z": ([1, 0], [[0, .01], [.1, 0]], [1, 0], [[0, .015], [.15, 0]], 10.0),
    "three_state_partial": ([1.2, 0.6, 0], [[0, .05, .02], [.1, 0, .03], [.2, .1, 0]],
                            [1.0, 0.5, 0], [[0, .04, .03], [.15, 0, .02], [.1, .25, 0]], 8.0),
}


# --- 1. exact identities --------------------------------------------------------------------
def test_reversibility_of_the_block():
    """Swapping Mu and Md and reading the buffer from the other side leaves PR
    unchanged and maps nbar -> N - nbar, P(empty) <-> P(full)."""
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(40):
        Su, Sd = rng.integers(2, 6, 2)
        mu_u, lam_u = random_machine(rng, Su)
        mu_d, lam_d = random_machine(rng, Sd)
        N = float(rng.choice([1, 3, 10, 40]))
        a = solve_block(mu_u, lam_u, mu_d, lam_d, N)
        b = solve_block(mu_d, lam_d, mu_u, lam_u, N)
        worst = max(worst, abs(a.PR - b.PR), abs(a.nbar - (N - b.nbar)), abs(a.p_empty - b.p_full))
    assert worst < 1e-9


def test_time_dependent_transitions_give_independent_machines():
    """With psi = lam the machines evolve independently of the buffer: the marginals
    are the stationary laws of the isolated machines and the joint law is their product."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        mu_u, lam_u = random_machine(rng, 4)
        mu_d, lam_d = random_machine(rng, 3)
        N = float(rng.choice([2, 10, 30]))
        s = solve_block(mu_u, lam_u, mu_d, lam_d, N, operation_dependent=False)
        mu, md = MachineSpec("u", mu_u, lam_u), MachineSpec("d", mu_d, lam_d)
        np.testing.assert_allclose(s.pi_u, mu.pi, atol=1e-12)
        np.testing.assert_allclose(s.pi_d, md.pi, atol=1e-12)
        np.testing.assert_allclose(s.p_joint, np.outer(mu.pi, md.pi), atol=1e-12)


def test_large_buffer_limit_is_the_slower_machine():
    mu_u, lam_u, mu_d, lam_d = tg_case(1.2)
    eff_u = MachineSpec("u", mu_u, lam_u).avg_rate
    eff_d = MachineSpec("d", mu_d, lam_d).avg_rate
    assert eff_d < eff_u
    for N in (500.0, 2000.0):
        s = solve_block(mu_u, lam_u, mu_d, lam_d, N)       # no warning allowed (pytest.ini)
        assert s.PR == pytest.approx(eff_d, abs=1e-10)
        assert s.diag["th_mismatch"] < 1e-12 and abs(s.diag["total_mass"] - 1) < 1e-12


def test_production_rate_increases_with_buffer_size():
    mu_u, lam_u, mu_d, lam_d = tg_case(1.2)
    pr = [solve_block(mu_u, lam_u, mu_d, lam_d, N).PR for N in (1, 2, 5, 10, 20, 50)]
    assert all(b > a for a, b in zip(pr, pr[1:]))


@pytest.mark.parametrize("name", list(CASES))
def test_flow_conservation_mass_and_structure(name):
    mu_u, lam_u, mu_d, lam_d, N = CASES[name]
    s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
    assert s.diag["th_mismatch"] < 1e-12
    assert s.diag["total_mass"] == pytest.approx(1.0, abs=1e-12)
    assert s.diag["min_prob"] >= 0.0
    assert s.diag["max_imag"] < 1e-12
    assert s.pi_u.sum() == pytest.approx(1.0, abs=1e-12) and s.pi_d.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(s.p0 + s.pN + s.p_int, s.p_joint)
    assert s.p_empty == pytest.approx(s.p0.sum()) and s.p_full == pytest.approx(s.pN.sum())
    assert 0 <= s.nbar <= N
    # the buffer can only be empty (full) in states where it does not rise (fall)
    drift = np.subtract.outer(np.asarray(mu_u, float), np.asarray(mu_d, float))
    assert np.all(s.p0[drift > 1e-6] == 0) and np.all(s.pN[drift < -1e-6] == 0)


def test_explicit_psi_matches_default_operation_dependent_psi():
    mu_u, lam_u, mu_d, lam_d = tg_case(1.2)
    pu, pd = operation_dependent_psi(mu_u, generator_from_rates(lam_u), mu_d, generator_from_rates(lam_d))
    a = solve_block(mu_u, lam_u, mu_d, lam_d, 17.0)
    b = solve_block(mu_u, lam_u, mu_d, lam_d, 17.0, psi_u=pu, psi_d=pd)
    assert (a.PR, a.nbar) == (b.PR, b.nbar)


def test_operation_dependent_psi_values():
    """CG eq. (1) / TG Sec. 5: psi = lam * mu_slower / mu_slowed, 0 if completely starved/blocked."""
    lam_u = generator_from_rates([[0, 0.1], [0.2, 0]])
    lam_d = generator_from_rates([[0, 0.3], [0.4, 0]])
    psi_u, psi_d = operation_dependent_psi([1.0, 0.0], lam_u, [0.5, 0.0], lam_d)
    # Mu (state 0, mu=1) blocked by Md state 0 (mu=0.5): factor 0.5; by Md state 1 (mu=0): factor 0
    assert psi_u[0, 0, 1] == pytest.approx(0.05) and psi_u[1, 0, 1] == 0.0
    # Mu in its down state (mu=0) is never slowed
    assert psi_u[0, 1, 0] == pytest.approx(0.2) and psi_u[1, 1, 0] == pytest.approx(0.2)
    # Md state 0 (mu=0.5) starved by Mu state 0 (mu=1): not slowed; by Mu state 1 (mu=0): frozen
    assert psi_d[0, 0, 1] == pytest.approx(0.3) and psi_d[1, 0, 1] == 0.0


def test_van_loan_matches_closed_forms():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(4, 4))
    N = 1.7
    I1, I2, INms = van_loan_integrals(A, N)
    from scipy.integrate import quad_vec
    from scipy.linalg import expm
    ref1 = quad_vec(lambda s: expm(A * s), 0, N)[0]
    ref2 = quad_vec(lambda s: s * expm(A * s), 0, N)[0]
    refN = quad_vec(lambda s: (N - s) * expm(A * s), 0, N)[0]
    for got, ref in ((I1, ref1), (I2, ref2), (INms, refN)):
        np.testing.assert_allclose(got, ref, atol=1e-9)


def test_van_loan_singular_and_defective():
    """A = 0 (singular): int e^{As} = N I.  A nilpotent Jordan block (defective)."""
    N = 2.0
    I1, I2, _ = van_loan_integrals(np.zeros((2, 2)), N)
    np.testing.assert_allclose(I1, N * np.eye(2), atol=1e-14)
    np.testing.assert_allclose(I2, N ** 2 / 2 * np.eye(2), atol=1e-14)
    J = np.array([[0.0, 1.0], [0.0, 0.0]])
    I1, _, _ = van_loan_integrals(J, N)
    np.testing.assert_allclose(I1, [[N, N ** 2 / 2], [0, N]], atol=1e-14)


# --- 2. regression values (validated against the oracle below) ----------------------------------
@pytest.mark.parametrize("mu_u,PR,nbar,p_empty,p_full", [
    (1.2, 0.9011438158437453, 14.936008024876482, 0.008741802571879717, 0.6855699968911086),
    (0.9, 0.8107485403811123, 3.4040757149175347, 0.5280483917974581, 0.011944900523198902),
    (1.0, 0.87790437735907, 8.63610346834739, 0.2110901372151929, 0.22277115689147778),
])
def test_tan_gershwin_example_regression(mu_u, PR, nbar, p_empty, p_full):
    s = solve_block(*tg_case(mu_u), 17.0)
    assert s.PR == pytest.approx(PR, rel=1e-10)
    assert s.nbar == pytest.approx(nbar, rel=1e-10)
    assert s.p_empty == pytest.approx(p_empty, rel=1e-9)
    assert s.p_full == pytest.approx(p_full, rel=1e-9)


# --- stress: almost balanced machines (the case that motivated v5) ------------------------------
GRID = [0.80, 0.96, 0.99, 0.999, 1 - 1e-4, 1 - 1e-5, 1 - 2e-6, 1 - 1e-6, 1 - 1e-7, 1.0,
        1 + 1e-7, 1 + 1e-6, 1 + 2e-6, 1 + 1e-5, 1 + 1e-4, 1.001, 1.01, 1.2]


def test_sweep_across_the_balanced_point_is_smooth_and_clean():
    """No warning (pytest.ini turns them into errors), PR continuous across mu_u = mu_d."""
    sols = [solve_block(*tg_case(m), 17.0) for m in GRID]
    pr = np.array([s.PR for s in sols])
    nb = np.array([s.nbar for s in sols])
    assert np.all(np.diff(pr) > 0) and np.all(np.diff(nb) > 0)
    for s in sols:
        assert s.diag["th_mismatch"] < 1e-5          # O(drift_tol) at worst, see the docstring
        # mass error within the error indicator of the failure policy 20 eps cond(closure); a fixed 1e-9 was exceeded at
        # mu = 1 + 1e-7 (cond 7e7) after the exact-deflation fix, where both the old and the new basis are at the cond*eps
        # level against the oracle (3.1e-9 and 8.4e-10 on P)
        assert abs(s.diag["total_mass"] - 1) <= max(1e-12, s.diag["err_indicator"])
    i = GRID.index(1.0)
    assert abs(pr[i + 1] - pr[i]) < 1e-6 and abs(pr[i] - pr[i - 1]) < 1e-6
    assert abs(nb[i + 1] - nb[i]) < 1e-4 and abs(nb[i] - nb[i - 1]) < 1e-4


def test_quasi_z_states_are_reported():
    """|delta| below DRIFT_TOL (1e-8 since the heuristics study) -> quasi-Z states, flow gap O(delta)."""
    s = solve_block(*tg_case(1.0 + 1e-9), 17.0)
    assert s.diag["n_quasi_z"] == 2
    assert 0 < s.diag["th_mismatch"] < 1e-8
    # above the threshold the same states are Upsilon states (no quasi-Z)
    assert solve_block(*tg_case(1.0 + 1e-7), 17.0).diag["n_quasi_z"] == 0


# --- 3. agreement with the independent oracle ------------------------------------------------------
def _within(analytic, mean_se, floor):
    mean, se = mean_se
    return abs(analytic - mean) <= 4 * se + floor


@pytest.mark.parametrize("name", list(CASES))
def test_agrees_with_event_driven_oracle(name):
    mu_u, lam_u, mu_d, lam_d, N = CASES[name]
    s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
    o = replicate(mu_u, lam_u, mu_d, lam_d, N, n_reps=5, n_events=120_000)
    assert _within(s.TH_up, o["th_up"], 2e-4), (s.TH_up, o["th_up"])
    assert _within(s.TH_down, o["th_down"], 2e-4), (s.TH_down, o["th_down"])
    assert _within(s.nbar, o["nbar"], 2e-3 * N), (s.nbar, o["nbar"])
    assert _within(s.p_empty, o["p_empty"], 1e-3), (s.p_empty, o["p_empty"])
    assert _within(s.p_full, o["p_full"], 1e-3), (s.p_full, o["p_full"])
    np.testing.assert_allclose(s.pi_u, o["pi_u"][0], atol=4 * o["pi_u"][1].max() + 2e-3)
    np.testing.assert_allclose(s.pi_d, o["pi_d"][0], atol=4 * o["pi_d"][1].max() + 2e-3)
    np.testing.assert_allclose(s.p0, o["p0"][0], atol=4 * o["p0"][1].max() + 2e-3)
    np.testing.assert_allclose(s.pN, o["pN"][0], atol=4 * o["pN"][1].max() + 2e-3)


def test_agrees_with_oracle_on_random_multistate_case():
    rng = np.random.default_rng(11)
    mu_u, lam_u = random_machine(rng, 4)
    mu_d, lam_d = random_machine(rng, 3)
    N = 6.0
    s = solve_block(mu_u, lam_u, mu_d, lam_d, N)
    o = replicate(mu_u, lam_u, mu_d, lam_d, N, n_reps=5, n_events=120_000)
    assert _within(s.TH_up, o["th_up"], 2e-4)
    assert _within(s.nbar, o["nbar"], 2e-3 * N)
    assert _within(s.p_empty, o["p_empty"], 1e-3) and _within(s.p_full, o["p_full"], 1e-3)


def test_agrees_with_oracle_for_time_dependent_transitions():
    mu_u, lam_u, mu_d, lam_d, N = CASES["three_state_partial"]
    s = solve_block(mu_u, lam_u, mu_d, lam_d, N, operation_dependent=False)
    o = replicate(mu_u, lam_u, mu_d, lam_d, N, n_reps=5, n_events=120_000, operation_dependent=False)
    assert _within(s.TH_up, o["th_up"], 2e-4)
    assert _within(s.nbar, o["nbar"], 2e-3 * N)


# --- 4. input validation and diagnostics -------------------------------------------------------------
@pytest.mark.parametrize("kwargs,msg", [
    (dict(mu_u=[1.0, -0.1]), "invalid processing rates"),
    (dict(mu_u=[0.0, 0.0]), "all processing rates are zero"),
    (dict(mu_d=[np.nan, 0.0]), "invalid processing rates"),
    (dict(N=0.0), "invalid buffer size"),
    (dict(N=np.inf), "invalid buffer size"),
    (dict(lam_u=[[0, 0.1, 0.1], [0.1, 0, 0.1], [0.1, 0.1, 0]]), "shape mismatch"),
    (dict(lam_d=[[0, -0.1], [0.1, 0]]), "negative"),
])
def test_invalid_inputs(kwargs, msg):
    base = dict(mu_u=[1.0, 0.0], lam_u=[[0, 0.1], [0.1, 0]], mu_d=[1.0, 0.0],
                lam_d=[[0, 0.1], [0.1, 0]], N=5.0)
    base.update(kwargs)
    with pytest.raises(BBsolverError, match=msg):
        solve_block(**base)


def test_psi_must_be_given_together_and_with_the_right_shape():
    args = ([1.0, 0.0], [[0, 0.1], [0.1, 0]], [1.0, 0.0], [[0, 0.1], [0.1, 0]], 5.0)
    with pytest.raises(BBsolverError, match="together"):
        solve_block(*args, psi_u=np.zeros((2, 2, 2)))
    with pytest.raises(BBsolverError, match="shape"):
        solve_block(*args, psi_u=np.zeros((3, 2, 2)), psi_d=np.zeros((2, 2, 2)))
    bad = np.zeros((2, 2, 2)); bad[0, 0, 1] = -1.0
    with pytest.raises(BBsolverError, match="negative"):
        solve_block(*args, psi_u=bad, psi_d=np.zeros((2, 2, 2)))


def test_degenerate_block_is_rejected():
    """Md never down and never slower than Mu: the buffer can never fill."""
    with pytest.raises(BBsolverError, match="never fill"):
        solve_block([1.0, 0.0], [[0, 0.1], [0.1, 0]], [1.5], [[0.0]], 5.0)


def test_out_of_tolerance_diagnostics_warn_and_never_clip(monkeypatch):
    monkeypatch.setattr(bbsolver, "MASS_TOL", -1.0)          # every mass error is now "too large"
    with pytest.warns(NumericalWarning, match=r"\|mass - 1\|"):
        s = solve_block(*tg_case(1.2), 17.0)
    assert s.PR == pytest.approx(0.9011438158437453, rel=1e-10)      # results unchanged
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        assert solve_block(*tg_case(1.2), 17.0, warn=True).PR == s.PR
    assert solve_block(*tg_case(1.2), 17.0, warn=False).PR == s.PR   # silent when asked


def test_level_crossing_frequencies_close_boundary_balance():
    """hit0/hitN + boundary exchanges = 0 in every boundary state (TG eqs. 28, 41)."""
    from tm_markov_engines.bbsolver import _joint_generator, operation_dependent_psi
    from tm_markov_engines.markovgen import generator_from_rates
    rng = np.random.default_rng(5)
    for _ in range(5):
        Iu, Id = 3, 2
        mu_u = rng.uniform(0.5, 1.5, Iu); mu_u[-1] = 0.0
        mu_d = rng.uniform(0.5, 1.5, Id); mu_d[-1] = 0.0
        lu = generator_from_rates(rng.uniform(0.01, 0.2, (Iu, Iu)))
        ld = generator_from_rates(rng.uniform(0.01, 0.2, (Id, Id)))
        sol = solve_block(mu_u, lu, mu_d, ld, 5.0)
        pu, pd = operation_dependent_psi(mu_u, lu, mu_d, ld)
        d = np.repeat(mu_u, Id) - np.tile(mu_d, Iu)
        Q0 = _joint_generator(lu, ld, pu, pd, "0")
        QN = _joint_generator(lu, ld, pu, pd, "N")
        r0 = sol.hit0.ravel() + sol.p0.ravel() @ Q0
        rN = sol.hitN.ravel() + sol.pN.ravel() @ QN
        assert np.allclose(r0[d < 0], 0, atol=1e-12)
        assert np.allclose(rN[d > 0], 0, atol=1e-12)
        assert np.all(sol.hit0[(d >= 0).reshape(Iu, Id)] == 0)
        assert np.all(sol.hit0 >= -1e-15) and np.all(sol.hitN >= -1e-15)
