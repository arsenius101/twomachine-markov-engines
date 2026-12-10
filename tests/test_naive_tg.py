"""Literal TG transcription (validation/bbsolver/naive_tg, the literal-TG study): where it agrees, and how it breaks.

1. On well-conditioned blocks it equals bbsolver to round-off: the transcription is faithful,
   so the failures below are those of the formulas as written, not of a coding error.
2. It reproduces the three failure modes documented in validation/bbsolver/naive_tg/README.md.
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation", "bbsolver", "naive_tg"))

from tm_markov_engines.bbsolver import solve_block          # noqa: E402
from naive_tg import NaiveError, solve_naive  # noqa: E402
from test_bbsolver import CASES, tg_case  # noqa: E402

WELL_CONDITIONED = ["tg_mu1.2", "tg_balanced_Z", "three_state_partial"]


def naive(*args, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return solve_naive(*args, method=method)


@pytest.mark.parametrize("method", ["eig", "expm"])
@pytest.mark.parametrize("name", WELL_CONDITIONED)
def test_literal_transcription_equals_bbsolver_when_well_conditioned(name, method):
    args = CASES[name]
    s, r = solve_block(*args), naive(*args, method=method)
    assert r.PR == pytest.approx(s.PR, abs=1e-12)
    assert r.nbar == pytest.approx(s.nbar, abs=1e-10 * args[4])
    np.testing.assert_allclose(r.p0, s.p0, atol=1e-12)
    np.testing.assert_allclose(r.pN, s.pN, atol=1e-12)


@pytest.mark.parametrize("method", ["eig", "expm"])
def test_growing_mode_blows_up_at_moderate_buffer(method):
    """TG example, mu_u = 0.9: max Re z(Lambda) = 2.19, so e^{Lambda N} ~ 1e16 at N = 17."""
    args = CASES["tg_mu0.9"]
    s, r = solve_block(*args), naive(*args, method=method)
    assert abs(r.PR - s.PR) > 1e-4                      # bbsolver is exact here (oracle study)
    assert r.diag["cond_sys"] > 1e15
    assert abs(r.diag["mass"] - 1) > 1e-5               # the method's own check detects it


def test_defective_lambda_gives_a_silent_error_with_eigenvectors():
    """Equal capacities, two-state machines: Lambda has a double zero eigenvalue with one
    eigenvector. The eigendecomposition is singular (cond(V) ~ 1e16) and P is wrong by 1.6e-4
    while mass and flow balance are exact; expm handles it."""
    args = CASES["two_state_Z"]
    s = solve_block(*args)
    r = naive(*args, method="eig")
    assert r.diag["cond_V"] > 1e14
    assert abs(r.PR - s.PR) > 1e-5
    assert abs(r.diag["mass"] - 1) < 1e-12 and abs(r.TH_up - r.TH_down) < 1e-12   # silent
    assert naive(*args, method="expm").PR == pytest.approx(s.PR, abs=1e-12)


@pytest.mark.parametrize("method", ["eig", "expm"])
def test_nearly_balanced_upstream_slightly_slower_overflows(method):
    """mu_u = mu_d (1 - 1e-6): Lambda has an eigenvalue of order rate / 1e-6 > 0, e^{Lambda N}
    overflows. In floating point |d| is just above bbsolver's drift threshold, so bbsolver keeps
    the state in Delta and solves it with the growing mode anchored at N (dichotomic form)."""
    mu_u, lu, mu_d, ld = tg_case(1.0 - 1e-6)
    with pytest.raises(NaiveError, match="overflow|singular"):
        naive(mu_u, lu, mu_d, ld, 17.0, method=method)
    s = solve_block(mu_u, lu, mu_d, ld, 17.0)
    assert s.diag["n_quasi_z"] == 0 and np.real(s.diag["eig_Lambda"]).max() > 1e4
    assert abs(s.TH_up - s.TH_down) < 1e-8 and abs(s.diag["total_mass"] - 1) < 1e-10
