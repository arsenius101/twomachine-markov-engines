"""Random block families and the findings kept as regressions.

The full benchmark (12 326 blocks, oracle on 1 040) runs in validation/bbsolver/stress/run_stress.py; these tests use
a few blocks per family so that they run in seconds.
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation", "bbsolver", "stress"))
sys.path.insert(0, os.path.join(ROOT, "validation", "bbsolver", "fd_oracle"))

from tm_markov_engines.bbsolver import BBsolverError, operation_dependent_psi, solve_block  # noqa: E402
from families import FAMILIES, make                                      # noqa: E402
from fd_oracle import solve_fd                                           # noqa: E402


def solve(b, **kw):
    return solve_block(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], warn=False, **kw)


def test_families_are_reproducible_and_valid():
    for f in FAMILIES:
        a, b = make(f, 3), make(f, 3)
        for k in ("mu_u", "lam_u", "mu_d", "lam_d"):
            np.testing.assert_array_equal(a[k], b[k])
        d = a["mu_u"][:, None] - a["mu_d"][None, :]
        assert (d > 0).any() and (d < 0).any()
        np.testing.assert_allclose(a["lam_u"].sum(1), 0, atol=1e-12)


@pytest.mark.parametrize("family", FAMILIES)
def test_first_blocks_of_each_family_are_clean(family):
    """Seeds 0..9 of every family: no flag of the stress benchmark taxonomy (they are all clean in the full run)."""
    for seed in range(10):
        b = make(family, seed)
        s = solve(b)
        scale = max(1.0, b["mu_u"].max(), b["mu_d"].max())
        assert s.diag["th_mismatch"] <= 1e-8 * scale
        assert abs(s.diag["total_mass"] - 1) <= 1e-10
        assert s.diag["min_prob"] >= -1e-12


def test_oracle_accepts_explicit_psi_like_the_decomposition():
    """fd_oracle with the CG eq. 1 rates passed explicitly = its default path (used for decomposition blocks)."""
    b = make("dense", 11)
    pu, pd = operation_dependent_psi(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"])
    r1 = solve_fd(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], 100)
    r2 = solve_fd(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"], 100, psi_u=pu, psi_d=pd)
    assert r1.PR == r2.PR and r1.nbar == r2.nbar


def test_formerly_refused_valid_block_is_solved():
    """balance/229: the only filling states have a drift below DRIFT_TOL. Before failure-policy study they were turned into Z,
    Upsilon became empty and bbsolver refused the block; now they keep their exact drift (requalified)."""
    b = make("balance", 229)
    d = b["mu_u"][:, None] - b["mu_d"][None, :]
    assert (d > 0).any()                               # the exact model has filling states
    s = solve(b)
    assert s.diag["n_requalified"] > 0 and s.diag["n_upsilon"] == s.diag["n_requalified"]
    assert abs(s.diag["total_mass"] - 1) < 1e-8
