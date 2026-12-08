# -*- coding: utf-8 -*-
"""
fd_oracle.py - deterministic reference solution of the two-machine / one-buffer block.

Purpose
-------
Independent check of bbsolver.solve_block without statistical noise. The buffer
level is discretised on the lattice x_n = n h, n = 0..M, h = N / M; the block becomes
a finite continuous-time Markov chain on (i, j, n) whose stationary distribution is
computed with a sparse direct solver. As h -> 0 the chain tends to the fluid model of
Tan & Gershwin (ORC-381-07, Sec. 3). The limit is estimated by Richardson
extrapolation on M, 2M, 4M, with the order of convergence measured, not assumed.

Independence from bbsolver
--------------------------
No code is shared with bbsolver.py: no Lambda, no Schur form, no Sylvester equation,
no Van Loan integrals, no level-crossing equations. The joint generator and the
operation-dependent rates are re-implemented here. What is shared is only the
definition of the model:

  - Mu, Md are CTMCs (generators lam_u, lam_d) with processing rates mu_u[i], mu_d[j];
  - the level moves with slope d = mu_u[i] - mu_d[j] inside (0, N)        (TG eq. 1);
  - at X = 0 with d < 0, Md produces at mu_u[i]; at X = N with d > 0, Mu produces
    at mu_d[j] (partial / complete starvation and blocking, TG Sec. 3);
  - operation-dependent transitions: a machine slowed by a factor f has its
    transition rates multiplied by f                          (CG eq. 1, TG Sec. 5).

Discretisation (inference: not in TG, a standard construction)
--------------------------------------------------------------
  (s, n) -> (s, n+1)   rate  d_s / h   if d_s > 0 and n < M
  (s, n) -> (s, n-1)   rate -d_s / h   if d_s < 0 and n > 0
  machine transitions  lam_u, lam_d                at 0 < n < M
                       lam_u, lam_d * f_d(i, j)    at n = 0  (f_d = min(1, mu_u[i]/mu_d[j]))
                       lam_u * f_u(i, j), lam_d    at n = M  (f_u = min(1, mu_d[j]/mu_u[i]))
The rates f only differ from 1 where the machine is actually slowed, so applying them to
every state of the boundary cell is the same as applying them to the binding states.
The level jumps are an upwind (first-order) discretisation of the transport term: the
chain has the same mean drift as the fluid model and a diffusion of order h, so the error
is expected O(h). The boundary cells hold an O(h) mass of states that the fluid model
leaves at once (e.g. d > 0 at n = 0): also O(h).

Flow conservation holds exactly in the discrete chain (up-jump flux = down-jump flux in
steady state), so TH_up = TH_down up to the linear solver's round-off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


@dataclass
class FDResult:
    """Stationary performance of the discretised block for one lattice size M.

    PR = TH_down; nbar = E[X]; p0 / pN = P(n = 0) / P(n = M) per joint state (Iu, Id);
    pi_u, pi_d = marginal state probabilities; p_empty, p_full = totals.
    """
    M: int
    PR: float
    TH_up: float
    TH_down: float
    nbar: float
    p0: np.ndarray
    pN: np.ndarray
    pi_u: np.ndarray
    pi_d: np.ndarray
    p_empty: float
    p_full: float
    diag: dict = field(default_factory=dict)


def _offdiag(lam):
    lam = np.array(lam, dtype=float)
    np.fill_diagonal(lam, 0.0)
    if np.any(lam < 0):
        raise ValueError("negative off-diagonal transition rate")
    return lam


def slow_down_factors(mu_u, mu_d):
    """f_d[i, j] = min(1, mu_u[i] / mu_d[j]) and f_u[i, j] = min(1, mu_d[j] / mu_u[i]).

    CG eq. 1. A machine whose processing rate is 0 in a state is never slowed (factor 1).
    """
    mu_u, mu_d = np.asarray(mu_u, float), np.asarray(mu_d, float)
    U, D = np.meshgrid(mu_u, mu_d, indexing="ij")
    with np.errstate(divide="ignore", invalid="ignore"):
        f_d = np.where(D > 0, np.minimum(1.0, U / D), 1.0)
        f_u = np.where(U > 0, np.minimum(1.0, D / U), 1.0)
    return f_u, f_d


def _machine_part(off_u, off_d, f_u, f_d):
    """Off-diagonal generator on the joint states s = i * Id + j, with Mu rates scaled by
    f_u[i, j] and Md rates scaled by f_d[i, j] (row scaling: the state of origin)."""
    Iu, Id = off_u.shape[0], off_d.shape[0]
    rows, cols, vals = [], [], []
    for i in range(Iu):
        for j in range(Id):
            s = i * Id + j
            for k in np.nonzero(off_u[i])[0]:
                rows.append(s); cols.append(k * Id + j); vals.append(off_u[i, k] * f_u[i, j])
            for k in np.nonzero(off_d[j])[0]:
                rows.append(s); cols.append(i * Id + k); vals.append(off_d[j, k] * f_d[i, j])
    return sp.csr_matrix((vals, (rows, cols)), shape=(Iu * Id, Iu * Id))


def _machine_part_psi(U, D):
    """Off-diagonal generator on s = i * Id + j from per-state rate matrices:
    U[j] (Iu x Iu) = Mu rates while Md is in state j; D[i] (Id x Id) = Md rates while Mu is in i.
    Same layout as bbsolver's psi_u (Id, Iu, Iu) and psi_d (Iu, Id, Id) (TG eqs. 17, 30)."""
    Iu, Id = U.shape[1], D.shape[1]
    rows, cols, vals = [], [], []
    for i in range(Iu):
        for j in range(Id):
            s = i * Id + j
            for k in range(Iu):
                if k != i and U[j, i, k] != 0:
                    rows.append(s); cols.append(k * Id + j); vals.append(U[j, i, k])
            for k in range(Id):
                if k != j and D[i, j, k] != 0:
                    rows.append(s); cols.append(i * Id + k); vals.append(D[i, j, k])
    return sp.csr_matrix((vals, (rows, cols)), shape=(Iu * Id, Iu * Id))


def build_generator(mu_u, lam_u, mu_d, lam_d, N, M, operation_dependent=True, psi_u=None, psi_d=None):
    """Sparse generator of the chain on (n, i, j), index n * S + i * Id + j, S = Iu * Id.

    psi_u (Id, Iu, Iu), psi_d (Iu, Id, Id): optional explicit boundary rates, same meaning as in
    bbsolver.solve_block (TG eqs. 17, 30): at n = 0 Md uses psi_d[i], at n = M Mu uses psi_u[j].
    They replace the CG eq. 1 factors (used by the decomposition, the stress benchmark)."""
    mu_u, mu_d = np.asarray(mu_u, float), np.asarray(mu_d, float)
    off_u, off_d = _offdiag(lam_u), _offdiag(lam_d)
    Iu, Id = mu_u.size, mu_d.size
    S, h = Iu * Id, float(N) / M
    ones = np.ones((Iu, Id))
    if operation_dependent:
        f_u, f_d = slow_down_factors(mu_u, mu_d)
    else:
        f_u = f_d = ones
    A_int = _machine_part(off_u, off_d, ones, ones)
    if psi_u is not None or psi_d is not None:
        if psi_u is None or psi_d is None:
            raise ValueError("psi_u and psi_d must be given together")
        psi_u, psi_d = np.asarray(psi_u, float), np.asarray(psi_d, float)
        A_0 = _machine_part_psi(np.broadcast_to(off_u, (Id, Iu, Iu)), psi_d)
        A_N = _machine_part_psi(psi_u, np.broadcast_to(off_d, (Iu, Id, Id)))
    else:
        A_0 = _machine_part(off_u, off_d, ones, f_d)
        A_N = _machine_part(off_u, off_d, f_u, ones)

    d = (mu_u[:, None] - mu_d[None, :]).ravel()
    up = np.where(d > 0, d / h, 0.0)
    dn = np.where(d < 0, -d / h, 0.0)

    # block-diagonal machine part: cell 0, M-1 interior cells, cell M
    blocks = [A_0] + [A_int] * (M - 1) + [A_N]
    Q = sp.block_diag(blocks, format="csr")
    # level jumps
    n_up = np.tile(up, M)                     # from cells 0..M-1 to 1..M
    n_dn = np.tile(dn, M)                     # from cells 1..M to 0..M-1
    idx = np.arange(S * M)
    J = sp.csr_matrix((n_up, (idx, idx + S)), shape=(S * (M + 1),) * 2) \
        + sp.csr_matrix((n_dn, (idx + S, idx)), shape=(S * (M + 1),) * 2)
    Q = (Q + J).tocsr()
    Q = Q - sp.diags(np.asarray(Q.sum(axis=1)).ravel())
    return Q, d


def stationary(Q):
    """Solve p Q = 0, sum p = 1.

    One unknown is fixed, p_r = 1, its balance equation is dropped (it is implied by the
    others for an irreducible chain), the reduced sparse system is solved and p is then
    normalised. r = the state with the largest exit rate |Q_rr|. This keeps the matrix
    sparse; replacing a row with the normalisation (all ones) would create a dense row
    and a large fill-in of the LU factors."""
    n = Q.shape[0]
    r = int(np.argmax(-Q.diagonal()))
    keep = np.r_[0:r, r + 1:n]
    QT = Q.T.tocsc()
    A = QT[keep][:, keep]
    b = -np.asarray(QT[keep][:, [r]].todense()).ravel()
    x = spsolve(A.tocsc(), b)
    p = np.empty(n)
    p[keep] = x
    p[r] = 1.0
    p /= p.sum()
    resid = np.abs(Q.T @ p).max()
    return p, resid


def solve_fd(mu_u, lam_u, mu_d, lam_d, N, M, operation_dependent=True, psi_u=None, psi_d=None) -> FDResult:
    """Stationary performance of the discretised block with M lattice steps (psi: see build_generator)."""
    mu_u, mu_d = np.asarray(mu_u, float), np.asarray(mu_d, float)
    Iu, Id = mu_u.size, mu_d.size
    S = Iu * Id
    Q, d = build_generator(mu_u, lam_u, mu_d, lam_d, N, M, operation_dependent, psi_u, psi_d)
    p, resid = stationary(Q)
    P = p.reshape(M + 1, Iu, Id)
    h = float(N) / M

    U, D = np.meshgrid(mu_u, mu_d, indexing="ij")
    out = np.broadcast_to(D, (M + 1, Iu, Id)).copy()        # rate leaving the buffer
    inn = np.broadcast_to(U, (M + 1, Iu, Id)).copy()        # rate entering the buffer
    out[0] = np.where(U < D, U, D)                          # empty: starved Md
    inn[M] = np.where(U > D, D, U)                          # full: blocked Mu
    th_down = float((P * out).sum())
    th_up = float((P * inn).sum())
    levels = np.arange(M + 1) * h
    nbar = float((P.sum(axis=(1, 2)) * levels).sum())
    pj = P.sum(axis=0)
    return FDResult(M=M, PR=th_down, TH_up=th_up, TH_down=th_down, nbar=nbar,
                    p0=P[0].copy(), pN=P[M].copy(), pi_u=pj.sum(axis=1), pi_d=pj.sum(axis=0),
                    p_empty=float(P[0].sum()), p_full=float(P[M].sum()),
                    diag=dict(states=S * (M + 1), residual=float(resid),
                              mass=float(p.sum()), min_p=float(p.min())))


SCALARS = ("PR", "nbar", "p_empty", "p_full")
ARRAYS = ("p0", "pN", "pi_u", "pi_d")


@dataclass
class Extrapolation:
    """Richardson extrapolation of a quantity computed at M, 2M, 4M.

    value     extrapolated limit  f4 + (f4 - f2) / (2^q - 1)
    order     measured order q = log2(|f1 - f2| / |f2 - f4|)  (nan if undetermined)
    err_est   |extrapolated - f4| = a-posteriori error estimate of the finest grid
    """
    value: object
    order: object
    err_est: object
    raw: tuple


def richardson(f1, f2, f4, q_assumed=None, tiny=1e-14):
    """Three-level Richardson extrapolation, element-wise.

    If q_assumed is None the order is measured from the three levels; where the
    differences are below `tiny` (already converged) the finest value is returned.
    """
    f1, f2, f4 = (np.asarray(v, float) for v in (f1, f2, f4))
    d12, d24 = f1 - f2, f2 - f4
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.log2(np.abs(d12) / np.abs(d24)) if q_assumed is None else np.full(f4.shape, q_assumed, float)
        ext = f4 - d24 / (2.0 ** q - 1.0)
    flat = (np.abs(d24) < tiny) | ~np.isfinite(ext)
    ext = np.where(flat, f4, ext)
    q = np.where(np.abs(d24) < tiny, np.nan, q)
    return Extrapolation(ext, q, np.abs(ext - f4), (f1, f2, f4))


def extrapolate(mu_u, lam_u, mu_d, lam_d, N, M0, operation_dependent=True, q_assumed=None):
    """Solve at M0, 2 M0, 4 M0 and extrapolate every output. Returns (dict, list of FDResult)."""
    runs = [solve_fd(mu_u, lam_u, mu_d, lam_d, N, M0 * k, operation_dependent) for k in (1, 2, 4)]
    res = {}
    for name in SCALARS + ARRAYS:
        res[name] = richardson(*(getattr(r, name) for r in runs), q_assumed=q_assumed)
    return res, runs
