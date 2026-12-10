"""trsolver with the bbsolver numerics (deflation of the exact zeros, null-vector closure, requalification).
Exact references only: bbsolver, symmetry, model identities, and the values of two balance blocks computed with a
deterministic discretised-level oracle (error estimate <= 3e-15 on P; the oracle is not in this repository)."""
import warnings

import numpy as np
import pytest

from tm_markov_engines import bbsolver as bb
from tm_markov_engines import trsolver as tr
from families import make
from tm_markov_engines.numerics import conservation_vectors, deflated_modes


def _args(b):
    return b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"]


def _solve(model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tr.solve_tr(model, warn=False, **kw)


# ---------------------------------------------------------------- numerics
@pytest.mark.parametrize("fam,seed", [("dense", 3), ("erlang", 2), ("identical", 4), ("balance", 7)])
def test_single_zero_deflation_is_bbsolver_bit_for_bit(fam, seed):
    b = make(fam, seed)
    m = tr.tg_model(*_args(b))
    lay = m.layout
    rs = tr._RangeSol(m.ranges[0], lay.nu[0], lay.up[0], lay.dn[0], lay.zero[0])
    u = lay.nu[0][rs.psi]
    old = bb.dichotomic_modes(rs.L, u, b["N"])
    new = deflated_modes(rs.L, u[None, :], b["N"])
    for j in range(4):
        assert np.array_equal(old[j], new[j])


def test_one_exact_zero_per_closed_class():
    """Restart model: range 2 holds the 'on' and the 'off' classes, so its L has two exact zeros."""
    b = make("dense", 3)
    m = tr.restart_model(*_args(b)[:4], 20.0, 8.0)
    lay = m.layout
    counts = []
    for h, r in enumerate(m.ranges):
        rs = tr._RangeSol(r, lay.nu[h], lay.up[h], lay.dn[h], lay.zero[h])
        U = conservation_vectors(r.Q, lay.nu[h], rs.psi)
        assert np.linalg.norm(U @ rs.L) <= 1e-12 * np.linalg.norm(U) * np.linalg.norm(rs.L)
        counts.append(len(U))
    assert counts == [1, 2]


# ---------------------------------------------------------------- equals bbsolver
@pytest.mark.parametrize("fam", ["dense", "erlang", "zheavy", "balance", "identical"])
def test_tg_model_equals_bbsolver_with_and_without_transparent_thresholds(fam):
    for seed in range(12):
        b = make(fam, seed)
        try:
            r = bb.solve_block(*_args(b), warn=False)
        except bb.BBsolverError:
            continue
        for th in ((), (b["N"] / 2,), (b["N"] / 5, b["N"] / 2)):
            s = _solve(tr.tg_model(*_args(b), thresholds=th))
            assert abs(s.PR - r.PR) < 2e-7 and abs(s.nbar - r.nbar) / b["N"] < 2e-7, (fam, seed, th)


@pytest.mark.parametrize("seed", [229, 1323, 1333, 1560, 1619, 1911])
def test_requalified_blocks(seed):
    """Blocks whose only filling state has a drift of 1e-14 .. 1e-10 (requalification rule)."""
    b = make("balance", seed)
    r = bb.solve_block(*_args(b), warn=False)
    s = _solve(tr.tg_model(*_args(b)))
    assert abs(s.PR - r.PR) < 1e-12 and s.diag["mass_error"] < 1e-12


@pytest.mark.parametrize("seed,p_oracle", [(221, 0.6100594064762549), (349, 1.3313479636843562)])
def test_kept_drift_blocks_against_the_oracle(seed, p_oracle):
    b = make("balance", seed)
    for th in ((), (b["N"] / 2,)):
        assert abs(_solve(tr.tg_model(*_args(b), thresholds=th)).PR - p_oracle) < 1e-9


# ---------------------------------------------------------------- zero mean drift
@pytest.mark.parametrize("seed", [373, 48, 247, 399])
def test_identical_machines_symmetric_level_with_thresholds(seed):
    """Identical machines: nbar = N/2 exactly (x -> N - x with the machines exchanged). Without the deflation trsolver
    was off by up to 4.7e-4 N and refused block 48 with a threshold."""
    b = make("identical", seed)
    for th in ((), (b["N"] / 3,), (b["N"] / 5, b["N"] / 2)):
        s = _solve(tr.tg_model(*_args(b), thresholds=th))
        assert abs(s.nbar / b["N"] - 0.5) < 1e-8, th
    old = _solve(tr.tg_model(*_args(b), drift_tol=1e-6), legacy_basis=True)
    assert abs(old.nbar / b["N"] - 0.5) > 3e-7          # the defect stays reproducible


def test_shared_repairman_symmetry():
    """TR Sec. 3.2 with identical machines (zero mean drift): TH(t) = TH(N - t), nbar(t) + nbar(N - t) = N."""
    par = (0.05, 0.1, 1.0, 0.05, 0.1, 1.0)
    for t in (0, 7, 25, 40, 50):
        a = _solve(tr.shared_repairman_model(100.0, t, *par))
        c = _solve(tr.shared_repairman_model(100.0, 100.0 - t, *par))
        assert abs(a.PR - c.PR) < 1e-13 and abs(a.nbar + c.nbar - 100.0) < 1e-11
        assert a.diag["mass_error"] < 1e-13 and a.diag["balance"] < 1e-13


def test_shared_repairman_matches_the_paper_figures():
    """TR Figs. 2-4, read off the plots (about +-0.002): optimum and its position."""
    cases = [((0.05, 0.1, 1.0, 0.05, 0.1, 1.0), 0.5965, 50),
             ((0.025, 0.05, 1.0, 0.05, 0.1, 1.0), 0.5915, 33),
             ((0.05, 0.1, 0.9, 0.05, 0.1, 1.0), 0.564, 68)]
    for par, top, t_top in cases:
        th = [_solve(tr.shared_repairman_model(100.0, t, *par)).PR for t in range(101)]
        assert abs(max(th) - top) < 2e-3 and abs(int(np.argmax(th)) - t_top) <= 3


# ---------------------------------------------------------------- model identities
def test_gap_model_equals_shorter_tg_line():
    b = make("dense", 3)
    a, gap = 0.4 * b["N"], 0.25 * b["N"]
    s = _solve(tr.gap_model(*_args(b)[:4], b["N"], a, a + gap))
    r = bb.solve_block(*_args(b)[:4], b["N"] - gap, warn=False)
    assert abs(s.PR - r.PR) < 1e-9


def test_policies_conserve_flow():
    b = make("dense", 3)
    for m in (tr.scrap_model(*_args(b)[:4], 20.0, 5.0), tr.restart_model(*_args(b)[:4], 20.0, 8.0)):
        s = _solve(m)
        assert s.diag["balance"] < 1e-10 and s.diag["mass_error"] < 1e-12 and s.diag["min_prob"] > -1e-12
