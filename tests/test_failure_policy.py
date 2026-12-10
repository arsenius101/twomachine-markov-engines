"""Failure policy of bbsolver (validation/bbsolver/failure_policy/README.md)."""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation", "bbsolver", "stress"))

from tm_markov_engines import bbsolver                                                     # noqa: E402
from tm_markov_engines.bbsolver import BBsolverError, NumericalWarning, solve_block  # noqa: E402
from families import make                                          # noqa: E402
from test_bbsolver import CASES, tg_case                            # noqa: E402


def test_clean_block_reports_ok_with_indicator():
    s = solve_block(*CASES["tg_mu1.2"])
    g = s.diag
    assert g["status"] == "ok" and g["issues"] == []
    assert g["err_indicator"] == pytest.approx(20 * np.finfo(float).eps * g["cond_sys"])
    assert abs(g["total_mass"] - 1) <= g["err_indicator"]          # the stress benchmark bound holds here too
    assert g["n_requalified"] == 0


def test_status_is_set_even_without_warnings():
    """Former threshold 1e-6 on a nearly balanced block: flow gap ~5e-7 > TH_RTOL; the decomposition solves
    with warn=False and must still see the status."""
    args = (np.array([1.0 + 1e-6, 0]), np.array([[0, .01], [.1, 0]]), np.array([1.0, 0]),
            np.array([[0, .015], [.15, 0]]), 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = solve_block(*args, drift_tol=1e-6, warn=False)         # no warning raised
    assert s.diag["status"] == "warning" and s.diag["issues"][0].startswith("flow_gap")
    with pytest.warns(NumericalWarning, match="flow_gap"):
        solve_block(*args, drift_tol=1e-6)


def test_thresholds_of_the_policy():
    assert bbsolver.TH_RTOL == 1e-7 and bbsolver.IMAG_TOL == 1e-6
    assert bbsolver.MASS_TOL == 1e-8 and bbsolver.NEG_TOL == 1e-9 and bbsolver.COND_WARN == 1e10


@pytest.mark.parametrize("seed", [229, 1323, 1333, 1560, 1619, 1911])
def test_formerly_refused_blocks_are_requalified(seed):
    """stress benchmark: these 6 valid blocks were refused (no filling state left after the threshold)."""
    b = make("balance", seed)
    s = solve_block(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], warn=False)
    assert s.diag["n_requalified"] >= 1 and s.diag["n_upsilon"] >= 1
    assert abs(s.diag["total_mass"] - 1) < 1e-8


def test_truly_degenerate_block_is_still_refused():
    """No state can fill the buffer even with exact classification: no steady state as posed."""
    mu = np.array([1.0, 0.0])
    lam = np.array([[0, .01], [.1, 0]])
    with pytest.raises(BBsolverError, match="degenerate"):
        solve_block(mu, lam, np.array([2.0, 1.0]), lam, 5.0)


def test_requalified_states_are_the_boundary_classification_used_by_pseudo():
    b = make("balance", 229)
    s = solve_block(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], warn=False)
    d = (b["mu_u"][:, None] - b["mu_d"][None, :]).ravel()
    U = set(np.flatnonzero(d > 0))
    assert U.isdisjoint(set(s.diag["S0"]))                          # requalified filling states cannot sit at 0
    assert U <= set(s.diag["SN"])


def test_per_state_thresholds():
    """Array thresholds (one per joint state) stay supported; the failure-policy study per-state rule is computed by the
    validation scripts (run_failure_policy.exit_rates), no longer by bbsolver (option removed 2026-12-08)."""
    mu_u, lu, mu_d, ld = tg_case(1.0 + 1e-9)
    lam = (np.sum(lu, 1) - np.diag(lu))[:, None] + (np.sum(ld, 1) - np.diag(ld))[None, :]
    tol = 10 * np.sqrt(np.finfo(float).eps) * lam.ravel()
    a = solve_block(mu_u, lu, mu_d, ld, 17.0, drift_tol=tol)
    b = solve_block(mu_u, lu, mu_d, ld, 17.0)
    assert abs(a.PR - b.PR) < 1e-9
    with pytest.raises(BBsolverError, match="drift_tol"):
        solve_block(mu_u, lu, mu_d, ld, 17.0, drift_tol=np.ones(3))


def test_drift_rule_is_absolute():
    """Decision 2026-12-08: absolute threshold 1e-8 only; the per-state option was removed after the exact-deflation fix
    showed no gain (failure_policy README §5)."""
    assert bbsolver.DRIFT_TOL == 1e-8 and not hasattr(bbsolver, "DRIFT_RULE")
