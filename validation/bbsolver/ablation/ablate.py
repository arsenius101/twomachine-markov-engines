# -*- coding: utf-8 -*-
"""
ablate.py - bbsolver with each numerical component switchable.

`solve_variant` repeats the steps of `bbsolver.solve_block` (TG eqs. 5-48) and lets one
component at a time be replaced by the textbook alternative. With the default switches it
is the same computation as `solve_block` (checked in tests/test_ablation.py). It is NOT
used by bbsolver.

Switches (bbsolver choice first):
  anchor     "dichotomic" decaying modes anchored at 0, growing modes at N, only stable
                          exponentials (Akar & Sohraby 2004; Kankaya & Akar 2008)
             "single"     every mode anchored at 0, f(x) = W e^{T x} c (TG eq. 11 form)
  split      "schur"      ordered complex Schur + Sylvester block-diagonalisation (Kankaya & Akar 2008)
             "eig"        eigenvectors of Lambda, each mode anchored at its own end; with
                          anchor="dichotomic" this is the per-mode scaling of Tolio & Ratti 2018
                          (Appendix 1); needs independent eigenvectors
  integrals  "vanloan"    int e^{As}, int s e^{As} from one block exponential (Van Loan 1978);
                          valid for singular and defective A
             "closed"     A^{-1} (e^{AN} - I) and A^{-1} (N e^{AN} - I1) on the nonzero part; the
                          eigenvalues with |z| N < ZERO_TOL are split off by a second ordered
                          Schur + Sylvester step and integrated exactly if they form a single
                          1x1 block (inference: our reading of the zero/stable/antistable split
                          of Akar & Sohraby, whose zero part is simple); a larger zero cluster
                          (zero mean drift, excluded by Kankaya & Akar assumption A6) raises
                          VariantError
  closure    "lstsq"      all boundary equations (TG 24, 37) + normalisation (46), rows
                          normalised, least squares
             "lstsq44"    lstsq, plus TG eq. (44) (flow conservation) as an explicit row
             "square"     TG's square system: eq. (24) and (37) each minus its last row, plus
                          eq. (44) and (46), rows normalised, numpy.linalg.solve
  drift_tol  None (bbsolver default) | 0.0 (exact classification, TG Sec. 3) | any value
  deflate    True (bbsolver after the exact-deflation fix): exact zero eigenvalue of flow conservation deflated before
             the Schur form (bbsolver.dichotomic_modes) and closure columns equilibrated before least
             squares | False: bbsolver before the exact-deflation fix (the first ablation run)
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, lstsq, schur, solve_sylvester, svd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tm_markov_engines import bbsolver as bb  # noqa: E402

ZERO_TOL = 1e-6          # |z| N below this: eigenvalue treated as the zero of flow conservation (my pick)
FULL = dict(anchor="dichotomic", split="schur", integrals="vanloan", closure="lstsq", drift_tol=None, deflate=True)


class VariantError(RuntimeError):
    """The variant is not defined for this block (singular matrix, excluded spectrum)."""


@dataclass
class VariantResult:
    PR: float
    TH_up: float
    TH_down: float
    nbar: float
    p0: np.ndarray
    pN: np.ndarray
    pi_u: np.ndarray
    pi_d: np.ndarray
    diag: dict = field(default_factory=dict)


# --- integrals --------------------------------------------------------------------------------
def _closed_scalar(z, N):
    """I1, I2, INms of a 1x1 block, closed form with the series limit at z N -> 0."""
    zN = z * N
    if abs(zN) < 1e-8:
        I1 = N + z * N ** 2 / 2
        I2 = N ** 2 / 2 + z * N ** 3 / 3
    else:
        I1 = np.expm1(zN) / z
        I2 = N * np.exp(zN) / z - np.expm1(zN) / z ** 2
    return I1, I2, N * I1 - I2


def _closed_integrals(A, N):
    """Same outputs as bbsolver.van_loan_integrals, by A^{-1} formulas (see module docstring)."""
    k = A.shape[0]
    if k == 0:
        z = np.zeros((0, 0), dtype=complex)
        return z, z, z
    T, Qz, m = schur(A.astype(complex), output="complex", sort=lambda z: abs(z) * N < ZERO_TOL)
    if m > 1:
        raise VariantError(f"zero cluster of size {m}: closed form not defined (zero mean drift)")
    if m == 1 and k > 1:
        A0, C, B = T[:1, :1], T[:1, 1:], T[1:, 1:]
        X = solve_sylvester(A0, -B, -C)              # T = S diag(A0, B) S^-1, S = [[I, X], [0, I]]
        S = np.eye(k, dtype=complex); S[:1, 1:] = X
        Si = np.eye(k, dtype=complex); Si[:1, 1:] = -X
    else:
        B = T if m == 0 else np.zeros((0, 0), dtype=complex)
        S = Si = np.eye(k, dtype=complex)
    out = [np.zeros((k, k), dtype=complex) for _ in range(3)]
    if m == 1:
        for o, v in zip(out, _closed_scalar(T[0, 0], N)):
            o[0, 0] = v
    if B.shape[0]:
        E = expm(B * N)
        I = np.eye(B.shape[0])
        try:
            I1 = np.linalg.solve(B, E - I)
            I2 = np.linalg.solve(B, N * E - I1)
        except np.linalg.LinAlgError:
            raise VariantError("singular block in the closed-form integrals") from None
        out[0][m:, m:], out[1][m:, m:], out[2][m:, m:] = I1, I2, N * I1 - I2
    return tuple(Qz @ S @ o @ Si @ Qz.conj().T for o in out)


def _integrals(A, N, how):
    return bb.van_loan_integrals(A, N) if how == "vanloan" else _closed_integrals(A, N)


# --- solver -----------------------------------------------------------------------------------
def solve_variant(mu_u, lam_u, mu_d, lam_d, N, *, psi_u=None, psi_d=None, operation_dependent=True,
                  anchor="dichotomic", split="schur", integrals="vanloan", closure="lstsq",
                  drift_tol=None, deflate=True) -> VariantResult:
    """bbsolver.solve_block with switchable components; TG equation numbers as there."""
    mu_u, lam_u, mu_d, lam_d, N = bb._validate_inputs(mu_u, lam_u, mu_d, lam_d, N)
    Iu, Id = mu_u.size, mu_d.size
    S = Iu * Id
    if psi_u is None and psi_d is None:
        psi_u, psi_d = (bb.operation_dependent_psi(mu_u, lam_u, mu_d, lam_d) if operation_dependent
                        else bb.time_dependent_psi(lam_u, lam_d, Iu, Id))
    else:
        psi_u, psi_d = np.asarray(psi_u, float), np.asarray(psi_d, float)

    # classification and requalification exactly as solve_block
    muU, muD = np.repeat(mu_u, Id), np.tile(mu_d, Iu)
    d = muU - muD
    scale = max(1.0, mu_u.max(), mu_d.max())
    if drift_tol is None:
        drift_tol = bb.DRIFT_TOL
    tol = drift_tol * scale if np.ndim(drift_tol) == 0 else np.asarray(drift_tol, float).ravel()
    U, D, Z = np.where(d > tol)[0], np.where(d < -tol)[0], np.where(np.abs(d) <= tol)[0]
    if len(U) == 0 and np.any(d[Z] > 0):
        U, Z = np.sort(np.r_[U, Z[d[Z] > 0]]).astype(int), Z[d[Z] <= 0]
    if len(D) == 0 and np.any(d[Z] < 0):
        D, Z = np.sort(np.r_[D, Z[d[Z] < 0]]).astype(int), Z[d[Z] >= 0]
    nU, nD = len(U), len(D)
    if nU == 0 or nD == 0:
        raise VariantError("degenerate block")
    UD = np.r_[U, D].astype(int)
    S0, SN = np.r_[D, Z].astype(int), np.r_[U, Z].astype(int)
    n = nU + nD

    Q = bb._joint_generator(lam_u, lam_d, mode="int")
    Q0 = bb._joint_generator(lam_u, lam_d, psi_u, psi_d, mode="0")
    QN = bb._joint_generator(lam_u, lam_d, psi_u, psi_d, mode="N")
    QT = Q.T
    try:
        Omega = -np.linalg.solve(QT[np.ix_(Z, Z)], QT[np.ix_(Z, UD)]) if len(Z) else np.zeros((0, n))
    except np.linalg.LinAlgError:
        raise VariantError("singular Z-Z block") from None
    Lam = np.diag(1.0 / d[UD]) @ (QT[np.ix_(UD, UD)] + (QT[np.ix_(UD, Z)] @ Omega if len(Z) else 0.0))

    # --- modes: (W1, T11) anchored at 0, (W2, T22) anchored at N ------------------------------
    if anchor not in ("dichotomic", "single"):
        raise ValueError(anchor)
    tau_c = None if anchor == "dichotomic" else np.array([np.inf])
    if split == "schur":
        W1, W2, T11, T22, k, tau, ev, _ = bb.dichotomic_modes(Lam, d[UD], N, tau_c, deflate)
        cond_modes = float(np.linalg.cond(np.hstack([W1, W2])))
    elif split == "eig":
        ev = np.linalg.eigvals(Lam)
        if anchor == "dichotomic":
            cands = np.linspace(0.25 / N, 2.0 / N, 50)
            tau = cands[int(np.argmax([np.min(np.abs(ev.real - t)) for t in cands]))]
        else:
            tau = np.inf
        z, V = np.linalg.eig(Lam)
        sel = z.real <= tau
        k = int(sel.sum())
        W1, W2 = V[:, sel].astype(complex), V[:, ~sel].astype(complex)
        T11, T22 = np.diag(z[sel]).astype(complex), np.diag(z[~sel]).astype(complex)
        cond_modes = float(np.linalg.cond(V))
    else:
        raise ValueError(split)
    E1N = expm(T11 * N) if k > 0 else np.zeros((0, 0), dtype=complex)
    E2N = expm(-T22 * N) if k < n else np.zeros((0, 0), dtype=complex)
    F0 = np.hstack([W1, W2 @ E2N])
    FN = np.hstack([W1 @ E1N, W2])

    def full(F):                                 # TG eq. (12)
        out = np.zeros((S, F.shape[1]), dtype=complex)
        out[UD] = F
        if len(Z):
            out[Z] = Omega @ F
        return out

    f0, fN = full(F0), full(FN)
    try:
        flux0 = np.zeros((len(S0), n), dtype=complex)
        flux0[:nD] = (-d[D])[:, None] * f0[D]
        P0 = -np.linalg.solve(Q0[np.ix_(S0, S0)].T, flux0)          # TG eq. (28)
        eqA = d[U][:, None] * f0[U] - Q0[np.ix_(S0, U)].T @ P0      # TG eq. (24)
        fluxN = np.zeros((len(SN), n), dtype=complex)
        fluxN[:nU] = d[U][:, None] * fN[U]
        PN = -np.linalg.solve(QN[np.ix_(SN, SN)].T, fluxN)          # TG eq. (41)
        eqB = (-d[D])[:, None] * fN[D] - QN[np.ix_(SN, D)].T @ PN   # TG eq. (37)
    except np.linalg.LinAlgError:
        raise VariantError("singular boundary process") from None

    I1a, I2a, _ = _integrals(T11, N, integrals)
    I1b, _, INb = _integrals(-T22, N, integrals)
    Int = np.hstack([W1 @ I1a, W2 @ I1b])
    IntX = np.hstack([W1 @ I2a, W2 @ INb])
    FI, FIX = full(Int), full(IntX)

    norm = FI.sum(0) + P0.sum(0) + PN.sum(0)                         # TG eq. (46)
    nn = np.linalg.norm(norm)
    if closure == "lstsq":
        H = np.vstack([eqA, eqB])
    elif closure == "lstsq44":                   # as lstsq, plus TG eq. (44) as an explicit row
        H = np.vstack([eqA, eqB, d[UD] @ Int])
    elif closure == "square":                    # TG: drop one row of (24) and of (37), add (44)
        H = np.vstack([eqA[:-1], eqB[:-1], d[UD] @ Int])
    else:
        raise ValueError(closure)
    rs = np.linalg.norm(H, axis=1)
    rs[rs == 0] = 1.0
    A = np.vstack([H / rs[:, None], norm / nn])
    b = np.zeros(A.shape[0], dtype=complex); b[-1] = 1.0 / nn
    if not np.all(np.isfinite(A)):
        raise VariantError("overflow: non-finite entries in the closure system")
    # columns equilibrated as in bbsolver after the exact-deflation fix (deflate=True); LU (square) is scale invariant
    cs = np.linalg.norm(A, axis=0) if (deflate and closure != "square") else np.ones(A.shape[1])
    cs[cs == 0] = 1.0
    sv = svd(A / cs, compute_uv=False)
    try:
        c = (lstsq(A / cs, b)[0] if closure in ("lstsq", "lstsq44") else np.linalg.solve(A / cs, b)) / cs
    except np.linalg.LinAlgError:
        raise VariantError("singular closure system") from None

    imag = []

    def re(v):
        imag.append(float(np.max(np.abs(np.imag(v)), initial=0.0)))
        return np.real(v)

    p0 = np.zeros(S); pN = np.zeros(S)
    p0[S0] = re(P0 @ c); pN[SN] = re(PN @ c)
    dens = re(FI @ c)
    mn = np.minimum(muU, muD)
    th_up = muU @ dens + muU @ p0 + mn @ pN      # TG eq. (47)
    th_down = muD @ dens + mn @ p0 + muD @ pN
    nbar = float(re(FIX @ c).sum() + N * pN.sum())                  # TG eq. (48)
    joint = (dens + p0 + pN).reshape(Iu, Id)
    diag = dict(mass=float(joint.sum()), min_prob=float(min(dens.min(), p0.min(), pN.min())),
                max_imag=max(imag), cond_sys=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
                cond_modes=cond_modes, k_left=k, n_z=len(Z), scale=scale,
                system=(A, b, c, nU, nD), eig_Lambda=ev)
    return VariantResult(PR=float(0.5 * (th_up + th_down)), TH_up=float(th_up), TH_down=float(th_down),
                         nbar=nbar, p0=p0.reshape(Iu, Id), pN=pN.reshape(Iu, Id),
                         pi_u=joint.sum(1), pi_d=joint.sum(0), diag=diag)
