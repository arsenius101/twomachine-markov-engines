# -*- coding: utf-8 -*-
"""
naive_tg.py - literal transcription of the Tan & Gershwin solution (ORC-381-07, Sec. 4).

Baseline for the literal-TG study: it shows what happens when the paper's formulas are evaluated as
written, without the reformulation of bbsolver.py (ordered Schur + Sylvester dichotomic
form, drift threshold, least-squares closure). It is NOT used by bbsolver.

What is shared with bbsolver: only the model construction (joint generators of the interior
and boundary processes, operation-dependent psi; `bbsolver._joint_generator`,
`bbsolver.operation_dependent_psi`), so that any difference comes from the linear algebra.

Transcription (TG equation numbers):
  classification    Upsilon / Delta / Z by exact comparison mu_u = mu_d              (Sec. 3)
  Omega, Lambda     Omega = -A4^-1 A3, Lambda = A1 - A2 A4^-1 A3                     (9), (10)
  interior          [f_Ups; f_Del](x) = e^{Lambda x} w,  f_Z = Omega e^{Lambda x} w   (11), (12)
  empty buffer      A0, B0, E[T0], G0 = columns Delta of -B0 A0^-1, -A0^-1          (18)-(28)
  full buffer       AN, BN, E[TN], GN                                               (31)-(41)
  closure           eq. (25) and eq. (38), each minus its LAST row (TG: I_Ups - 1 and
                    I_Del - 1 independent rows; which row to drop is not specified ->
                    inference: the last one), plus eq. (44) and eq. (46); square
                    system solved with numpy.linalg.solve
  outputs           (28), (29), (41), (42), (47), (48)

Matrix functions (TG does not say how to evaluate them; two choices):
  method="eig"   Lambda = V diag(z) V^-1: e^{Lambda N}, int_0^N e^{Lambda x} dx,
                 int_0^N x e^{Lambda x} dx element-wise on the eigenvalues, with the series
                 limit only where |z N| < 1e-8 (the zero eigenvalue of flow conservation).
                 This is the form f(x) = sum_k c_k v_k e^{z_k x} used by the classical
                 two-machine papers.
  method="expm"  scipy.linalg.expm for e^{Lambda N}; the two integrals from the exponential
                 of the block matrix [[Lambda, I, 0], [0, 0, I], [0, 0, 0]] N (Van Loan 1978).
                 A strong baseline: robust matrix functions, but still the paper's
                 single-anchor form e^{Lambda x} w.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tm_markov_engines.bbsolver import _joint_generator, operation_dependent_psi, time_dependent_psi  # noqa: E402


class NaiveError(RuntimeError):
    """The literal method could not produce a result (singular matrix, degenerate block)."""


@dataclass
class NaiveResult:
    PR: float
    TH_up: float
    TH_down: float
    nbar: float
    p_empty: float
    p_full: float
    p0: np.ndarray
    pN: np.ndarray
    pi_u: np.ndarray
    pi_d: np.ndarray
    diag: dict = field(default_factory=dict)


def _phi(z, N):
    """g1 = int_0^N e^{zx} dx, g2 = int_0^N x e^{zx} dx (element-wise, complex z)."""
    z = np.asarray(z, complex)
    zN = z * N
    small = np.abs(zN) < 1e-8
    zs = np.where(small, 1.0, z)
    e = np.exp(zN)
    g1 = np.where(small, N + z * N ** 2 / 2, np.expm1(zN) / zs)
    g2 = np.where(small, N ** 2 / 2 + z * N ** 3 / 3, (N * e) / zs - np.expm1(zN) / zs ** 2)
    return e, g1, g2


def matrix_functions(Lam, N, method):
    """E = e^{Lam N}, I1 = int_0^N e^{Lam x} dx, I2 = int_0^N x e^{Lam x} dx."""
    n = Lam.shape[0]
    if method == "eig":
        z, V = np.linalg.eig(Lam)
        Vinv = np.linalg.inv(V)
        e, g1, g2 = _phi(z, N)
        E, I1, I2 = (V @ np.diag(v) @ Vinv for v in (e, g1, g2))
        return E, I1, I2, dict(cond_V=float(np.linalg.cond(V)), eig=z)
    if method == "expm":
        M = np.zeros((3 * n, 3 * n))
        M[:n, :n] = Lam
        M[:n, n:2 * n] = np.eye(n)
        M[n:2 * n, 2 * n:] = np.eye(n)
        B = expm(M * N)
        E = B[:n, :n]
        I1 = B[:n, n:2 * n]
        I2 = N * I1 - B[:n, 2 * n:]
        return E, I1, I2, dict(eig=np.linalg.eigvals(Lam))
    raise ValueError(f"unknown method {method!r}")


def solve_naive(mu_u, lam_u, mu_d, lam_d, N, method="eig", operation_dependent=True) -> NaiveResult:
    """TG Sec. 4, evaluated literally. See the module docstring for the equation map."""
    mu_u, mu_d = np.asarray(mu_u, float), np.asarray(mu_d, float)
    lam_u, lam_d = np.asarray(lam_u, float), np.asarray(lam_d, float)
    lam_u = lam_u - np.diag(np.diag(lam_u)); lam_u -= np.diag(lam_u.sum(1))
    lam_d = lam_d - np.diag(np.diag(lam_d)); lam_d -= np.diag(lam_d.sum(1))
    Iu, Id = mu_u.size, mu_d.size
    N = float(N)
    psi_u, psi_d = (operation_dependent_psi(mu_u, lam_u, mu_d, lam_d) if operation_dependent
                    else time_dependent_psi(lam_u, lam_d, Iu, Id))

    muU, muD = np.repeat(mu_u, Id), np.tile(mu_d, Iu)
    d = muU - muD
    U, D, Z = np.where(d > 0)[0], np.where(d < 0)[0], np.where(d == 0)[0]     # exact (TG Sec. 3)
    nU, nD = len(U), len(D)
    if nU == 0 or nD == 0:
        raise NaiveError("degenerate block")
    UD = np.r_[U, D]
    S0, SN = np.r_[D, Z], np.r_[U, Z]
    mU, mD = d[U], -d[D]                                                         # m_Ups, m_Del > 0

    QT = _joint_generator(lam_u, lam_d, mode="int").T
    Q0 = _joint_generator(lam_u, lam_d, psi_u, psi_d, mode="0")
    QN = _joint_generator(lam_u, lam_d, psi_u, psi_d, mode="N")

    try:
        # eq. (6)-(10): rows scaled by 1/d of the UD states
        A1 = np.diag(1 / d[UD]) @ QT[np.ix_(UD, UD)]
        A2 = np.diag(1 / d[UD]) @ QT[np.ix_(UD, Z)]
        A3, A4 = QT[np.ix_(Z, UD)], QT[np.ix_(Z, Z)]
        Omega = -np.linalg.solve(A4, A3) if len(Z) else np.zeros((0, len(UD)))   # (9)
        Lam = A1 + (A2 @ Omega if len(Z) else 0.0)                                 # (10)
        E, I1, I2, md = matrix_functions(Lam, N, method)

        # empty buffer, eqs. (18)-(28): A0 = Q0[S0,S0]^T, B0 = Q0[S0,U]^T
        A0inv = np.linalg.inv(Q0[np.ix_(S0, S0)].T)
        B0 = Q0[np.ix_(S0, U)].T
        G0 = (-B0 @ A0inv)[:, :nD]                     # columns of S0 that are in Delta
        ET0 = (-A0inv)[:, :nD]
        # full buffer, eqs. (31)-(41)
        ANinv = np.linalg.inv(QN[np.ix_(SN, SN)].T)
        BN = QN[np.ix_(SN, D)].T
        GN = (-BN @ ANinv)[:, :nU]
        ETN = (-ANinv)[:, :nU]
    except np.linalg.LinAlgError as exc:
        raise NaiveError(f"singular matrix: {exc}") from None

    n = nU + nD
    PU = np.hstack([np.diag(mU), np.zeros((nU, nD))])        # [diag(m_Ups) 0]
    PD = np.hstack([np.zeros((nD, nU)), np.diag(mD)])        # [0 diag(m_Del)]
    eq25 = PU - G0 @ PD                                      # (25)
    eq38 = (PD - GN @ PU) @ E                                # (38)
    eq44 = np.r_[mU, -mD] @ I1                               # (44)
    nu = np.ones(n) + (np.ones(len(Z)) @ Omega if len(Z) else 0.0)
    eq46 = np.ones(len(S0)) @ ET0 @ PD + nu @ I1 + np.ones(len(SN)) @ ETN @ PU @ E   # (46)
    A = np.vstack([eq25[:-1], eq38[:-1], eq44, eq46])
    if not np.all(np.isfinite(A)):
        raise NaiveError("overflow: non-finite entries in the closure system (e^{Lambda N})")
    b = np.zeros(n, complex); b[-1] = 1.0
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise NaiveError(f"singular closure system: {exc}") from None

    S = Iu * Id
    p0, pN, dens, xdens = np.zeros(S, complex), np.zeros(S, complex), np.zeros(S, complex), np.zeros(S, complex)
    p0[S0] = ET0 @ PD @ w                                    # (28)
    pN[SN] = ETN @ PU @ E @ w                                # (41)
    dens[UD] = I1 @ w
    xdens[UD] = I2 @ w
    if len(Z):
        dens[Z] = Omega @ I1 @ w                             # (12)
        xdens[Z] = Omega @ I2 @ w
    imag = float(max(np.abs(v.imag).max() for v in (p0, pN, dens, xdens)))
    p0, pN, dens, xdens = (v.real for v in (p0, pN, dens, xdens))
    mn = np.minimum(muU, muD)
    th_up = muU @ dens + muU @ p0 + mn @ pN                  # (47)
    th_down = muD @ dens + mn @ p0 + muD @ pN
    nbar = float(xdens.sum() + N * pN.sum())                 # (48)
    joint = (p0 + pN + dens).reshape(Iu, Id)
    sv = np.linalg.svd(A, compute_uv=False)
    diag = dict(cond_sys=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
                max_abs_w=float(np.abs(w).max()), min_abs_w=float(np.abs(w).min()),
                max_imag=imag, mass=float(joint.sum()),
                min_prob=float(min(dens.min(), p0.min(), pN.min())),
                n_upsilon=nU, n_delta=nD, n_z=len(Z),
                max_re_eig=float(np.max(md["eig"].real)), min_re_eig=float(np.min(md["eig"].real)))
    if "cond_V" in md:
        diag["cond_V"] = md["cond_V"]
    return NaiveResult(PR=float(0.5 * (th_up + th_down)), TH_up=float(th_up), TH_down=float(th_down),
                       nbar=nbar, p_empty=float(p0.sum()), p_full=float(pN.sum()),
                       p0=p0.reshape(Iu, Id), pN=pN.reshape(Iu, Id),
                       pi_u=joint.sum(1), pi_d=joint.sum(0), diag=diag)
