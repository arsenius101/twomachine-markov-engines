"""Numerical checks of the propositions of the theory note.

P1  u^T Lambda = 0 with u = d on the UD states (flow conservation).
P2  Lambda r = 0 with r = pi restricted to UD, pi = pi_u (x) pi_d the stationary law of the free machines,
    and u^T r = mean drift m = sum_s pi_s d_s.
P3  m = 0  =>  the zero eigenvalue is not simple: Lambda w = r has a solution (Jordan chain).
P4  the closure rows satisfy one exact dependency: sum of the rows of (24) + sum of the rows of (37) = 0.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "validation", "bbsolver", "stress"), os.path.join(ROOT, "validation", "bbsolver", "ablation")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tm_markov_engines import bbsolver as bb  # noqa: E402
from families import make  # noqa: E402

CASES = [("dense", 3), ("dense", 11), ("erlang", 2), ("erlang", 9), ("zheavy", 5), ("identical", 4), ("identical", 373)]


def _stationary(L):
    L = np.asarray(L, float)
    G = L - np.diag(np.diag(L))
    G = G - np.diag(G.sum(1))
    A = np.vstack([G.T, np.ones(len(G))])
    b = np.zeros(len(G) + 1); b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _lambda(b):
    """Lambda of TG eq. (11) with exact classification (d = 0 exactly -> Z), as in solve_block."""
    mu_u, lam_u, mu_d, lam_d, N = bb._validate_inputs(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"])
    d = np.repeat(mu_u, len(mu_d)) - np.tile(mu_d, len(mu_u))
    U, D, Z = np.where(d > 0)[0], np.where(d < 0)[0], np.where(d == 0)[0]
    UD = np.r_[U, D]
    QT = bb._joint_generator(lam_u, lam_d, mode="int").T
    Om = -np.linalg.solve(QT[np.ix_(Z, Z)], QT[np.ix_(Z, UD)]) if len(Z) else np.zeros((0, len(UD)))
    Lam = np.diag(1 / d[UD]) @ (QT[np.ix_(UD, UD)] + (QT[np.ix_(UD, Z)] @ Om if len(Z) else 0.0))
    pi = np.kron(_stationary(lam_u), _stationary(lam_d))
    return Lam, d, UD, pi


@pytest.mark.parametrize("fam,seed", CASES)
def test_P1_conservation_left_null_vector(fam, seed):
    Lam, d, UD, _ = _lambda(make(fam, seed))
    u = d[UD]
    assert np.linalg.norm(u @ Lam) <= 1e-12 * np.linalg.norm(u) * np.linalg.norm(Lam)


@pytest.mark.parametrize("fam,seed", CASES)
def test_P2_right_null_vector_and_mean_drift(fam, seed):
    Lam, d, UD, pi = _lambda(make(fam, seed))
    r = pi[UD]
    assert np.linalg.norm(Lam @ r) <= 1e-10 * np.linalg.norm(Lam) * np.linalg.norm(r)
    m = float(pi @ d)                                   # d = 0 on Z, so u^T r = m
    assert abs(d[UD] @ r - m) <= 1e-14 * max(1.0, abs(d).max())


@pytest.mark.parametrize("seed", [4, 373, 48])
def test_P3_zero_mean_drift_gives_a_jordan_chain(seed):
    Lam, d, UD, pi = _lambda(make("identical", seed))
    r = pi[UD]
    assert abs(float(pi @ d)) < 1e-13                    # identical machines: zero mean drift
    w = np.linalg.lstsq(Lam, r, rcond=None)[0]          # u^T r = 0 makes Lambda w = r consistent
    assert np.linalg.norm(Lam @ w - r) <= 1e-8 * np.linalg.norm(r)


@pytest.mark.parametrize("fam,seed", [("dense", 3), ("erlang", 2), ("identical", 4)])
def test_P4_one_exact_dependency_in_the_closure(fam, seed):
    from ablate import solve_variant
    b = make(fam, seed)
    s = solve_variant(b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"])
    A, _, _, nU, nD = s.diag["system"]
    # rows were normalised in the closure: undo with the row norms of the unnormalised system is not available,
    # so test the dependency on the singular values: the boundary rows alone have rank n - 1
    H = A[:-1]
    sv = np.linalg.svd(H, compute_uv=False)
    assert sv[-1] <= 1e-10 * sv[0] and sv[-2] > 1e-10 * sv[0]
