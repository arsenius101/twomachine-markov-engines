"""The ablation solver and the findings it supports."""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "validation", "bbsolver", "ablation"), os.path.join(ROOT, "validation", "bbsolver", "stress"),
          os.path.join(ROOT, "validation", "bbsolver")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ablate import VariantError, solve_variant  # noqa: E402
from families import make  # noqa: E402

import cases  # noqa: E402
from tm_markov_engines.bbsolver import solve_block  # noqa: E402


def _args(b):
    return b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"]


@pytest.mark.parametrize("family,seed", [("dense", 3), ("balance", 5), ("zheavy", 7), ("erlang", 2),
                                         ("identical", 4)])
def test_default_switches_are_bbsolver(family, seed):
    b = make(family, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_block(*_args(b), warn=False)
        v = solve_variant(*_args(b))
    assert v.PR == r.PR and v.nbar == r.nbar
    assert np.array_equal(v.p0, r.p0) and np.array_equal(v.pN, r.pN)


def test_single_anchor_overflows_on_long_buffer():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # overflow of e^{Lambda N} is the point
        with pytest.raises(VariantError, match="overflow"):
            solve_variant(*cases.tg_case(1.2), 1e4, anchor="single")


def test_closed_integrals_undefined_at_zero_mean_drift():
    b = make("identical", 4)                 # identical machines: double zero eigenvalue of Lambda
    with pytest.raises(VariantError, match="zero cluster"):
        solve_variant(*_args(b), integrals="closed")


def test_square_closure_gives_symmetric_nbar_for_identical_machines():
    b = make("identical", 373)               # S = 9, N = 2654; exact nbar = N/2 by symmetry
    s = solve_variant(*_args(b), closure="square", deflate=False)
    assert abs(s.nbar / b["N"] - 0.5) < 1e-8


@pytest.mark.parametrize("seed", [373, 48, 247, 399])
def test_bbsolver_symmetric_nbar_for_identical_machines(seed):
    """Ablation finding, fixed by the exact-deflation fix: before the deflation of the conservation zero |nbar/N - 1/2| was 1.1e-5,
    5.3e-4, 1.1e-6, 1.5e-5 on these blocks (the double zero eigenvalue split to +-sqrt(eps |Lambda|))."""
    b = make("identical", seed)
    s = solve_block(*_args(b))
    assert abs(s.nbar / b["N"] - 0.5) < 1e-8
    old = solve_block(*_args(b), legacy_basis=True, warn=False)
    assert abs(old.nbar / b["N"] - 0.5) > 1e-7          # the defect is still reproducible on request


def test_deflation_fixes_kept_drift_blocks():
    """balance/221, 349: kept drift ~1e-6, |Lambda| ~ 4e8; oracle P (adjudicate, estimate <= 3e-15)."""
    for seed, p_oracle in ((221, 0.6100594064762549), (349, 1.3313479636843562)):
        b = make("balance", seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert abs(solve_block(*_args(b), warn=False).PR - p_oracle) < 1e-9
            assert abs(solve_block(*_args(b), warn=False, legacy_basis=True).PR - p_oracle) > 5e-7


@pytest.mark.parametrize("seed", [229, 1323, 1333, 1560, 1619, 1911])
def test_column_equilibration_on_requalified_blocks(seed):
    """exact-deflation fix: the requalified blocks of the failure-policy study (kept drift 1e-14 .. 1e-10) have a closure that is ill-conditioned only by
    column scaling (raw cond 1e11 .. 1e16, equilibrated < 10). Block 1323 lost the normalisation (mass error 0.5)
    once the basis changed; with equilibrated columns every one is exact and its status is ok."""
    b = make("balance", seed)
    s = solve_block(*_args(b))
    assert s.diag["status"] == "ok" and s.diag["cond_sys"] < 10 and s.diag["cond_sys_raw"] > 1e10
    assert abs(s.diag["total_mass"] - 1) < 1e-14
