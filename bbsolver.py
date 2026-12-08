# -*- coding: utf-8 -*-
"""
bbsolver.py - two-machine / one-buffer building block (BBsolver).

Analytical solution of a Markovian continuous-flow line made of an upstream
machine Mu, a finite buffer of size N and a downstream machine Md, following
Tan & Gershwin, ORC-381-07 (referred to as "TG" below):

    interior density      TG eqs. (5)-(12)
    empty-buffer process  TG eqs. (17)-(20), (26)-(29)
    full-buffer process   TG eqs. (30)-(33), (39)-(42)
    level crossing        TG eqs. (14)-(16), (21)-(25), (34)-(38)
    closure               TG eqs. (44), (46)
    performance           TG eqs. (47), (48)

The numerical formulation is the one of BBsolver_Opus_v5 (ordered Schur form +
Sylvester equation + Van Loan integrals, absolute drift threshold), with the
zero eigenvalue of flow conservation deflated and the closure columns
equilibrated (task T15). It is NOT in TG: it re-expresses the same equations so
that no exponential larger than e^(tau*N) is ever evaluated and defective
(balanced) dynamics are handled. The dichotomic form and the Schur + Sylvester
engine are known for Markov fluid queues (Akar & Sohraby 2004, J. Appl. Prob.
41:557-569; Kankaya & Akar 2008, Stoch. Models 24:425-450).
Deviations of this implementation from the paper are marked "inference" below.

Contract: `solve_block(mu_u, lam_u, mu_d, lam_d, N)` returns a `BlockSolution`
with PR, nbar, p0, pN and the marginal probabilities of every state of both
(pseudo-)machines. No decomposition logic lives here.

State ordering: the joint state (i, j) of (Mu, Md) is stored as a matrix of shape
(Iu, Id); the flattened index is k = i * Id + j.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.linalg import expm, lstsq, schur, solve_sylvester, svd

from markovgen import generator_from_rates  # was: from spec import (split-merge-flowline)

DRIFT_TOL = 1e-8     # |mu_u - mu_d| <= DRIFT_TOL * scale  ->  state treated as Z (inference; T7: was 1e-6)
# Failure policy (task T9, validation/failure_policy). Thresholds are inference from the T2 benchmark
# (12 320 solved blocks, oracle on 718): no block produced by the decomposition exceeds any of them, and the
# only T2 block with |dP| > 1e-8 exceeds two of them.
TH_RTOL = 1e-7       # issue if |TH_up - TH_down| > TH_RTOL * scale   (T9: was 1e-5, never reached in T2)
MASS_TOL = 1e-8      # issue if |total mass - 1| > MASS_TOL
NEG_TOL = 1e-9       # issue if a probability is below -NEG_TOL (never clipped)
IMAG_TOL = 1e-6      # issue if the imaginary part of a result exceeds this (T9: was 1e-9, 473 false alarms in T2)
COND_WARN = 1e10     # issue if the closure system is worse conditioned than this
ERR_IND_FACTOR = 20.0  # err_indicator = ERR_IND_FACTOR * eps * cond(closure): indicator of |mass - 1| (T2, T15)


class BBsolverError(ValueError):
    """The block cannot be solved (invalid input or singular structure)."""


class NumericalWarning(UserWarning):
    """A numerical diagnostic of the block solution is outside its tolerance."""


# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockSolution:
    """Result of one building block. All probabilities are joint (i, j) matrices
    of shape (Iu, Id) unless stated otherwise.

    PR            production rate, mean of TH_up and TH_down (TG eq. 47)
    nbar          expected buffer level (TG eq. 48)
    TH_up/TH_down throughput computed from each side (must agree)
    p0, pN        probability of {X = 0} and {X = N} per joint state (TG eqs. 28, 41)
    p_int         probability of {0 < X < N} per joint state
    p_joint       p0 + pN + p_int
    pi_u, pi_d    marginal probability of each state of Mu and Md, shape (Iu,), (Id,)
    p_empty       P(X = 0) (TG eq. 29);   p_full  P(X = N) (TG eq. 42)
    hit0, hitN    frequency with which the buffer reaches 0 / N from the
                  interior, per joint state (level crossing, TG eqs. 21-25, 34-38)
    diag          diagnostics (see `_diagnostics`)
    """
    PR: float
    nbar: float
    TH_up: float
    TH_down: float
    p0: np.ndarray
    pN: np.ndarray
    p_int: np.ndarray
    p_joint: np.ndarray
    pi_u: np.ndarray
    pi_d: np.ndarray
    p_empty: float
    p_full: float
    hit0: np.ndarray = None
    hitN: np.ndarray = None
    diag: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
def van_loan_integrals(A: np.ndarray, N: float):
    """I1 = int_0^N e^{As} ds,  I2 = int_0^N s e^{As} ds,  INms = int_0^N (N-s) e^{As} ds.

    Van Loan (1978), exp of the block matrix [[A, I, 0], [0, 0, I], [0, 0, 0]] N.
    Valid for singular and defective A (no inverse of A is needed).
    Not in TG: it replaces the closed forms with A^-1 used implicitly by TG eqs. (44), (46), (48).
    """
    k = A.shape[0]
    if k == 0:
        z = np.zeros((0, 0), dtype=complex)
        return z, z, z
    M = np.zeros((3 * k, 3 * k), dtype=complex)
    M[:k, :k] = A
    M[:k, k:2 * k] = np.eye(k)
    M[k:2 * k, 2 * k:] = np.eye(k)
    E = expm(M * N)
    I1 = E[:k, k:2 * k]
    I_Nms = E[:k, 2 * k:]
    return I1, N * I1 - I_Nms, I_Nms


def operation_dependent_psi(mu_u, lam_u, mu_d, lam_d):
    """Transition rates under operation-dependent failures.

    psi_u[j, i, i'] = lam_u[i, i'] * min(1, mu_d[j] / mu_u[i])   (Mu while blocked by Md in j)
    psi_d[i, j, j'] = lam_d[j, j'] * min(1, mu_u[i] / mu_d[j])   (Md while starved by Mu in i)

    CG eq. (1) with mu^q_j the rate of the machine causing the starvation/blocking;
    TG Sec. 5 gives the same proportionality. The ratio is 1 where the machine
    is not slowed down and the rates are 0 where it is completely starved/blocked.
    A state with mu = 0 is never slowed (the ratio is not applied to it).
    """
    mu_u, mu_d = np.asarray(mu_u, float), np.asarray(mu_d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ru = np.where(mu_u[None, :] > 0, np.minimum(1.0, mu_d[:, None] / mu_u[None, :]), 1.0)  # (Id, Iu)
        rd = np.where(mu_d[None, :] > 0, np.minimum(1.0, mu_u[:, None] / mu_d[None, :]), 1.0)  # (Iu, Id)
    psi_u = ru[:, :, None] * lam_u[None, :, :]
    psi_d = rd[:, :, None] * lam_d[None, :, :]
    return psi_u, psi_d


def time_dependent_psi(lam_u, lam_d, Iu, Id):
    """psi = lam: transitions do not depend on starvation/blocking (CG: Time Dependent Transitions)."""
    return (np.broadcast_to(lam_u, (Id,) + lam_u.shape).copy(),
            np.broadcast_to(lam_d, (Iu,) + lam_d.shape).copy())


def _joint_generator(lam_u, lam_d, psi_u=None, psi_d=None, mode="int") -> np.ndarray:
    """Generator Q[from, to] of the joint chain (i, j).

    mode 'int': interior, TG eq. (5): rates lam_u, lam_d.
    mode '0'  : empty buffer, TG eq. (17): Mu keeps lam_u, Md uses psi_d[i].
    mode 'N'  : full buffer,  TG eq. (30): Md keeps lam_d, Mu uses psi_u[j].
    """
    Iu, Id = lam_u.shape[0], lam_d.shape[0]
    off_u = lam_u - np.diag(np.diag(lam_u))
    off_d = lam_d - np.diag(np.diag(lam_d))
    Q4 = np.zeros((Iu, Id, Iu, Id))
    for j in range(Id):
        Q4[:, j, :, j] += off_u if mode != "N" else psi_u[j] - np.diag(np.diag(psi_u[j]))
    for i in range(Iu):
        Q4[i, :, i, :] += off_d if mode != "0" else psi_d[i] - np.diag(np.diag(psi_d[i]))
    Q = Q4.reshape(Iu * Id, Iu * Id)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


def dichotomic_modes(Lam: np.ndarray, u: np.ndarray, N: float, tau_candidates=None, deflate: bool = True):
    """Basis of the interior solution f_UD(x) = W1 e^{T11 x} c1 + W2 e^{T22 (x - N)} c2 (TG eq. 11 rewritten).

    Spectrum of T11: Re z <= tau (anchored at 0); of T22: Re z > tau (anchored at N); Lam W1 = W1 T11 and
    Lam W2 = W2 T22. Ordered complex Schur form + Sylvester decoupling (Kankaya & Akar 2008, App. B).

    deflate (task T15, inference): u = (mu_u - mu_d) on the UD states is an exact left null vector of Lambda
    (u^T Lambda = 0 follows from the zero row sums of Q and the definition of Omega, TG eqs. 9-10: it is flow
    conservation, sum_s d_s f_s(x) constant). A pivoted Gauss transform E with row p equal to u^T / u_p gives
    E Lambda E^-1 = [[L2, g], [r, 0]] (coordinate p last) with r = 0 in exact arithmetic; r is set to zero and
    its size returned as `conservation_residual` (relative to |Lambda|). The Schur form is then computed on
    L2 only, so the zero eigenvalue of Lambda is exact. Without it the zero is computed with an error of order eps |Lambda| for a
    simple zero and sqrt(eps |Lambda|) for the double zero of zero mean drift; the error grows like (z N)^2 in
    nbar (task T6: |nbar/N - 1/2| up to 5.3e-4 on identical machines).

    Returns W1, W2, T11, T22, k, tau, eigenvalues, conservation_residual.
    """
    n = Lam.shape[0]
    cands = (np.linspace(0.25 / N, 2.0 / N, 50) if tau_candidates is None
             else np.atleast_1d(np.asarray(tau_candidates, dtype=float)))
    if not deflate:
        ev = np.linalg.eigvals(Lam)
        tau = cands[int(np.argmax([np.min(np.abs(ev.real - t)) for t in cands]))]
        T, Qs, k = schur(Lam.astype(complex), output="complex", sort=lambda z: z.real <= tau)
        T11, T12, T22 = T[:k, :k], T[:k, k:], T[k:, k:]
        X = solve_sylvester(T11, -T22, -T12) if 0 < k < n else np.zeros((k, n - k), dtype=complex)
        return Qs[:, :k], Qs[:, :k] @ X + Qs[:, k:], T11, T22, k, tau, ev, np.nan

    # Pivoted Gauss transform E = I + e_p a^T, a = u / u_p - e_p, p = argmax |u| (|a| <= 1): the new
    # coordinate p is u^T f / u_p. E Lambda E^-1 changes row p (u^T Lambda / u_p = 0) and subtracts from every
    # row a bounded multiple of its column p, so a graded Lambda (one huge row from a tiny kept drift) stays
    # graded. A dense orthogonal reflector would spread an absolute error eps |Lambda| over the slow block
    # (block balance/1323 of T9: |Lambda| = 3e15, mass error 0.6).
    pv = int(np.argmax(np.abs(u)))
    a = u / u[pv]
    a[pv] = 0.0
    Lr = Lam - np.outer(Lam[:, pv], a)              # Lambda E^-1, E^-1 = I - e_p a^T
    row_p = (u @ Lam) / u[pv]                       # row p of E Lambda: zero in exact arithmetic
    residual = float(np.linalg.norm(row_p - row_p @ np.outer(np.eye(n)[pv], a)) /
                     max(np.linalg.norm(Lam), np.finfo(float).tiny))
    perm = np.r_[np.delete(np.arange(n), pv), pv]   # coordinate p last
    Lp = Lr[np.ix_(perm, perm)]
    L2, g = Lp[:-1, :-1], Lp[:-1, -1]
    ev2 = np.linalg.eigvals(L2) if n > 1 else np.zeros(0)
    ev = np.r_[ev2, 0.0]
    tau = cands[int(np.argmax([np.min(np.abs(ev.real - t)) for t in cands]))]
    # Schur form of L2: L2 = Q2 T2 Q2^H, Re z <= tau first (group L, size kl), then group R
    if n > 1:
        T2, Q2, kl = schur(L2.astype(complex), output="complex", sort=lambda z: z.real <= tau)
    else:
        T2, Q2, kl = np.zeros((0, 0), complex), np.zeros((0, 0), complex), 0
    q = Q2.conj().T @ g
    TLL, TLR, TRR = T2[:kl, :kl], T2[:kl, kl:], T2[kl:, kl:]
    qL, qR = q[:kl], q[kl:]
    # In coordinates [L, R, 0] the matrix is [[TLL, TLR, qL], [0, TRR, qR], [0, 0, 0]]. The similarity
    # I + E (E: block R x 0 equal to y, y = -TRR^-1 qR) removes qR; then the order [L, 0, R] is upper block
    # triangular with T11 = [[TLL, qL'], [0, 0]], T12 = [[TLR], [0]], T22 = TRR.
    try:
        y = np.linalg.solve(TRR, -qR) if TRR.shape[0] else np.zeros(0, complex)
    except np.linalg.LinAlgError:
        raise BBsolverError("singular growing block in the dichotomic form") from None
    qLp = qL + TLR @ y
    k = kl + 1
    T11 = np.zeros((k, k), complex)
    T11[:kl, :kl], T11[:kl, kl] = TLL, qLp
    T12 = np.zeros((k, n - k), complex)
    T12[:kl] = TLR
    T22 = TRR
    P = np.eye(n)[:, perm]                          # f-coordinates <- permuted y-coordinates
    Einv = np.eye(n) - np.outer(np.eye(n)[pv], a)
    G = (Einv @ P).astype(complex) @ np.block([[Q2, np.zeros((n - 1, 1))], [np.zeros((1, n - 1)), np.ones((1, 1))]])
    GL, GR, G0 = G[:, :kl], G[:, kl:n - 1], G[:, n - 1:]
    B1 = np.hstack([GL, G0 + GR @ y[:, None]])          # basis of the [L, 0] group
    X = solve_sylvester(T11, -T22, -T12) if k < n else np.zeros((k, 0), dtype=complex)
    return B1, B1 @ X + GR, T11, T22, k, tau, ev, residual


def _validate_inputs(mu_u, lam_u, mu_d, lam_d, N):
    mu_u = np.asarray(mu_u, float).ravel()
    mu_d = np.asarray(mu_d, float).ravel()
    for name, mu in (("mu_u", mu_u), ("mu_d", mu_d)):
        if mu.size == 0 or not np.all(np.isfinite(mu)) or np.any(mu < 0):
            raise BBsolverError(f"{name}: invalid processing rates {mu}")
        if not np.any(mu > 0):
            raise BBsolverError(f"{name}: all processing rates are zero")
    try:
        lam_u = generator_from_rates(lam_u)
        lam_d = generator_from_rates(lam_d)
    except ValueError as e:
        raise BBsolverError(str(e)) from None
    if lam_u.shape != (mu_u.size,) * 2 or lam_d.shape != (mu_d.size,) * 2:
        raise BBsolverError(f"shape mismatch: mu_u {mu_u.shape}, lam_u {lam_u.shape}, "
                            f"mu_d {mu_d.shape}, lam_d {lam_d.shape}")
    if not np.isfinite(N) or N <= 0:
        raise BBsolverError(f"invalid buffer size N = {N}")
    return mu_u, lam_u, mu_d, lam_d, float(N)


def solve_block(mu_u, lam_u, mu_d, lam_d, N, *, psi_u=None, psi_d=None,
                operation_dependent: bool = True, drift_tol=None,
                tau_candidates=None, legacy_basis: bool = False, warn: bool = True) -> BlockSolution:
    """Solve the two-machine one-buffer block (TG eqs. 5-48).

    Parameters
    ----------
    mu_u, mu_d : processing rate of each state of Mu / Md, shape (Iu,), (Id,)
    lam_u, lam_d : transition rates between states (off-diagonal; the diagonal
        is ignored and rebuilt so that rows sum to zero)
    N : buffer size
    psi_u : optional, shape (Id, Iu, Iu): Mu rates psi_u[j, i, i'] while the
        buffer is full and Md is in state j (TG eq. 30)
    psi_d : optional, shape (Iu, Id, Id): Md rates psi_d[i, j, j'] while the
        buffer is empty and Mu is in state i (TG eq. 17)
    operation_dependent : when psi is not given, True builds the operation
        dependent rates (`operation_dependent_psi`), False uses psi = lam.
    drift_tol : states with |mu_u - mu_d| <= drift_tol * scale are treated as
        Z states (inference, from v5), scale = max(1, mu). Two errors compete
        (task T7, validation/drift_tau): treating a drift delta as zero costs
        about 4 |delta| on nbar/N; keeping a tiny drift in Upsilon/Delta puts
        entries of order lambda/delta in Lambda and costs about eps/|delta|.
        The default 1e-8 (~ sqrt(eps)) minimises the worst case: <= 7.1e-8 on
        nbar/N, 5.9e-9 on P over the T7 blocks (it was 1e-6: 4.2e-6, 1.2e-7).
        The flow gap |TH_up - TH_down| measures the first error: in the T7 runs
        |dP| <= 0.4 gap and |dnbar|/N = 2.4 .. 8.7 gap.
        An array of Iu*Id values gives one absolute threshold per joint state
        (not scaled; used by the per-state experiment of task T9).
    tau_candidates : optional candidate values of the spectral cut tau of the
        dichotomic form; the one farthest from every Re(eigenvalue) of Lambda is
        used. Default (None): 50 values in [0.25/N, 2/N] (inference, v4).
        Exposed for the sensitivity study of task T7 (validation/drift_tau).
    legacy_basis : True reproduces the solver before task T15 (Schur form of the whole Lambda, closure
        columns not equilibrated). Default False: the zero eigenvalue of flow conservation is deflated
        (`dichotomic_modes`) and the closure columns are equilibrated before least squares. Kept for the
        ablation and regression studies only.
    warn : emit `NumericalWarning` when a diagnostic is out of tolerance.
        Results are never clipped or corrected.

    Failure policy (task T9, validation/failure_policy)
    ---------------------------------------------------
    raise `BBsolverError` : invalid input (shapes, negative rates, N <= 0), a structure
        that has no steady state as posed (no filling or no draining state even with
        exact classification; a Z block or a boundary process that cannot be left),
        a singular linear system.
    status "warning"      : the block is solved but a diagnostic is outside tolerance;
        diag['issues'] lists them (flow_gap, mass, negative, imag, cond, see the
        constants at the top of the module). A `NumericalWarning` is emitted when
        warn=True. In the T2 benchmark (12 326 blocks) no decomposition block and
        0.6 % of the random blocks were in this state.
    status "ok"           : every diagnostic within tolerance.
    diag['err_indicator'] : 20 * eps * cond(closure), cond of the column-equilibrated system that is
        solved (task T15; `cond_sys_raw` is the unscaled value). Before T15 it bounded |mass - 1| on every T2
        block; after T15 on 12 323 of 12 326, the other 3 exceed it by up to 100x at |mass - 1| <= 1.1e-12
        (well-conditioned closures, error from other stages). An indicator, not a bound on the error of P.
    diag['n_requalified'] : nearly balanced states kept with their exact drift because
        the threshold would have left no filling (or no draining) state.
    """
    mu_u, lam_u, mu_d, lam_d, N = _validate_inputs(mu_u, lam_u, mu_d, lam_d, N)
    Iu, Id = mu_u.size, mu_d.size
    S = Iu * Id

    if psi_u is None and psi_d is None:
        psi_u, psi_d = (operation_dependent_psi(mu_u, lam_u, mu_d, lam_d) if operation_dependent
                        else time_dependent_psi(lam_u, lam_d, Iu, Id))
    elif psi_u is None or psi_d is None:
        raise BBsolverError("psi_u and psi_d must be given together")
    else:
        psi_u, psi_d = np.asarray(psi_u, float), np.asarray(psi_d, float)
        if psi_u.shape != (Id, Iu, Iu) or psi_d.shape != (Iu, Id, Id):
            raise BBsolverError(f"psi_u must have shape {(Id, Iu, Iu)} and psi_d {(Iu, Id, Id)}; "
                                f"got {psi_u.shape} and {psi_d.shape}")
        off_u = ~np.eye(Iu, dtype=bool)
        off_d = ~np.eye(Id, dtype=bool)
        if np.any(psi_u[:, off_u] < 0) or np.any(psi_d[:, off_d] < 0):
            raise BBsolverError("negative off-diagonal psi rates")

    # --- state classification (TG Sec. 3): Upsilon / Delta / Z ----------------
    muU = np.repeat(mu_u, Id)
    muD = np.tile(mu_d, Iu)
    d = muU - muD
    scale = max(1.0, mu_u.max(), mu_d.max())
    if drift_tol is None:
        drift_tol = DRIFT_TOL
    if np.ndim(drift_tol) == 0:
        tol = drift_tol * scale
    else:                                        # T9 experiment: one absolute threshold per joint state
        tol = np.asarray(drift_tol, dtype=float).ravel()
        if tol.shape != (S,):
            raise BBsolverError(f"drift_tol: expected a scalar or {S} values, got shape {np.shape(drift_tol)}")
    U = np.where(d > tol)[0]
    D = np.where(d < -tol)[0]
    Z = np.where(np.abs(d) <= tol)[0]
    UD = np.concatenate([U, D]).astype(int)
    S0 = np.concatenate([D, Z]).astype(int)      # states allowed at X = 0
    SN = np.concatenate([U, Z]).astype(int)      # states allowed at X = N
    nU, nD, n = len(U), len(D), len(UD)
    # T9 (inference): the threshold must not remove every filling (or every draining) state. If it would,
    # the nearly balanced states of that sign keep their exact drift; the block is then solved as in TG with
    # exact classification for them (the kept-drift error of task T7 applies). Without this rule 6 of the
    # 10 000 random T2 blocks were refused although the exact model is well defined.
    n_requalified = 0
    if nU == 0 and np.any(d[Z] > 0):
        move = Z[d[Z] > 0]
        U, Z = np.sort(np.r_[U, move]).astype(int), Z[d[Z] <= 0]
        n_requalified += len(move)
    if nD == 0 and np.any(d[Z] < 0):
        move = Z[d[Z] < 0]
        D, Z = np.sort(np.r_[D, move]).astype(int), Z[d[Z] >= 0]
        n_requalified += len(move)
    if n_requalified:
        UD = np.concatenate([U, D]).astype(int)
        S0 = np.concatenate([D, Z]).astype(int)
        SN = np.concatenate([U, Z]).astype(int)
        nU, nD, n = len(U), len(D), len(UD)
    if nU == 0 or nD == 0:
        raise BBsolverError(f"degenerate block: |Upsilon| = {nU}, |Delta| = {nD} "
                            f"(the buffer can never {'fill' if nU == 0 else 'empty'})")
    n_quasi_z = int(np.count_nonzero(d[Z] != 0.0))
    diag = dict(n_upsilon=nU, n_delta=nD, n_z=len(Z), n_quasi_z=n_quasi_z,
                drift_threshold=tol if np.ndim(tol) == 0 else float(np.max(tol)),
                n_requalified=n_requalified,
                S0=S0.copy(), SN=SN.copy())   # joint states allowed at X = 0 / X = N (used by pseudo.py)

    Q = _joint_generator(lam_u, lam_d, mode="int")
    Q0 = _joint_generator(lam_u, lam_d, psi_u, psi_d, mode="0")
    QN = _joint_generator(lam_u, lam_d, psi_u, psi_d, mode="N")
    QT = Q.T

    # --- interior: algebraic elimination of Z, TG eqs. (9)-(12) ----------------
    try:
        if len(Z):
            Omega = -np.linalg.solve(QT[np.ix_(Z, Z)], QT[np.ix_(Z, UD)])
        else:
            Omega = np.zeros((0, n))
    except np.linalg.LinAlgError:
        raise BBsolverError("singular Z-Z block: some zero-drift states cannot leave Z") from None
    Lam = np.diag(1.0 / d[UD]) @ (QT[np.ix_(UD, UD)] + (QT[np.ix_(UD, Z)] @ Omega if len(Z) else 0.0))

    # --- dichotomic form (inference, v5): f = W1 e^{T11 x} c1 + W2 e^{T22 (x-N)} c2 ----
    # with the exact zero eigenvalue of flow conservation deflated (task T15)
    W1, W2, T11, T22, k, tau, ev, cons_res = dichotomic_modes(Lam, d[UD], N, tau_candidates, not legacy_basis)
    diag["conservation_residual"] = cons_res
    E1N = expm(T11 * N) if k > 0 else np.zeros((0, 0), dtype=complex)
    E2N = expm(-T22 * N) if k < n else np.zeros((0, 0), dtype=complex)
    F0 = np.hstack([W1, W2 @ E2N])               # f_UD(0) = F0 c
    FN = np.hstack([W1 @ E1N, W2])               # f_UD(N) = FN c

    def full(F):                                 # extend to Z states, TG eq. (12)
        out = np.zeros((S, F.shape[1]), dtype=complex)
        out[UD] = F
        if len(Z):
            out[Z] = Omega @ F
        return out

    f0, fN = full(F0), full(FN)

    # --- empty buffer, TG eqs. (17)-(28) --------------------------------------
    flux0 = np.zeros((len(S0), n), dtype=complex)
    flux0[:nD] = (-d[D])[:, None] * f0[D]        # downward crossings at 0+
    try:
        P0 = -np.linalg.solve(Q0[np.ix_(S0, S0)].T, flux0)         # p0 = E[T0] * flux, TG eq. (28)
    except np.linalg.LinAlgError:
        raise BBsolverError("singular empty-buffer process (A0): some states in S0 never reach Upsilon") from None
    eqA = d[U][:, None] * f0[U] - Q0[np.ix_(S0, U)].T @ P0         # exit flux = upward crossings, TG eq. (24)

    # --- full buffer, TG eqs. (30)-(41) ---------------------------------------
    fluxN = np.zeros((len(SN), n), dtype=complex)
    fluxN[:nU] = d[U][:, None] * fN[U]           # upward crossings at N-
    try:
        PN = -np.linalg.solve(QN[np.ix_(SN, SN)].T, fluxN)         # pN = E[TN] * flux, TG eq. (41)
    except np.linalg.LinAlgError:
        raise BBsolverError("singular full-buffer process (AN): some states in SN never reach Delta") from None
    eqB = (-d[D])[:, None] * fN[D] - QN[np.ix_(SN, D)].T @ PN      # TG eq. (37)

    # --- integrals and closure ------------------------------------------------
    I1a, I2a, _ = van_loan_integrals(T11, N)
    I1b, _, INb = van_loan_integrals(-T22, N)
    Int = np.hstack([W1 @ I1a, W2 @ I1b])        # int_0^N f_UD dx
    IntX = np.hstack([W1 @ I2a, W2 @ INb])       # int_0^N x f_UD dx
    FI, FIX = full(Int), full(IntX)

    # Closure (inference): the rows of eqA and eqB each sum to the constant
    # sum_s (mu_u - mu_d) f(x) (TG eq. 16), so together with the normalisation
    # (TG eq. 46) they determine c; TG eq. (44) is contained in them.
    # Rows are normalised and the system is solved in the least-squares sense,
    # with no pruning of equations.
    norm = FI.sum(0) + P0.sum(0) + PN.sum(0)
    H = np.vstack([eqA, eqB])
    rs = np.linalg.norm(H, axis=1)
    rs[rs == 0] = 1.0
    nn = np.linalg.norm(norm)
    A = np.vstack([H / rs[:, None], norm / nn])
    b = np.zeros(A.shape[0], dtype=complex)
    b[-1] = 1.0 / nn
    # Columns equilibrated (task T15, inference): the least-squares solver truncates singular values below
    # eps * s_max, which is not invariant to column scaling. A boundary-layer mode (huge |z| from a tiny
    # kept drift) has a tiny column and a huge coefficient; unscaled, its singular value fell below the cut
    # (raw cond up to 1e16 on the T9 requalified blocks, scaled cond < 4) and lstsq dropped part of the
    # normalisation (block balance/1323: mass error 0.54).
    sv_raw = svd(A, compute_uv=False)
    if legacy_basis:
        cs = np.ones(A.shape[1])
    else:
        cs = np.linalg.norm(A, axis=0)
        cs[cs == 0] = 1.0
    sv = svd(A / cs, compute_uv=False)
    c = lstsq(A / cs, b)[0] / cs

    # --- results ----------------------------------------------------------------
    def real_part(z):
        diag["max_imag"] = max(diag.get("max_imag", 0.0), float(np.max(np.abs(np.imag(z)), initial=0.0)))
        return np.real(z)

    p0 = np.zeros(S); pN = np.zeros(S)
    p0[S0] = real_part(P0 @ c)
    pN[SN] = real_part(PN @ c)
    dens = real_part(FI @ c)
    mn = np.minimum(muU, muD)
    th_up = muU @ dens + muU @ p0 + mn @ pN      # TG eq. (47)
    th_down = muD @ dens + mn @ p0 + muD @ pN
    nbar = float(real_part(FIX @ c).sum() + N * pN.sum())          # TG eq. (48)
    # Level-crossing frequencies (TG eqs. 21-25 and 34-38): rate at which the
    # buffer reaches 0 (resp. N) from the interior in each joint state.
    hit0 = np.zeros(S); hitN = np.zeros(S)
    hit0[D] = real_part((-d[D])[:, None] * f0[D] @ c)
    hitN[U] = real_part(d[U][:, None] * fN[U] @ c)
    joint = dens + p0 + pN

    diag.update(
        eig_Lambda=ev, tau=tau, k_left=k, cond_W=float(np.linalg.cond(np.hstack([W1, W2]))),
        cond_sys=float(sv[0] / sv[-1]), cond_sys_raw=float(sv_raw[0] / sv_raw[-1]), residual=float(np.linalg.norm(A @ c - b) * nn),
        total_mass=float(joint.sum()), min_prob=float(min(dens.min(), p0.min(), pN.min())),
        th_mismatch=float(abs(th_up - th_down)),
    )
    diag["err_indicator"] = ERR_IND_FACTOR * np.finfo(float).eps * diag["cond_sys"]
    diag["issues"] = _issues(diag, scale)
    diag["status"] = "warning" if diag["issues"] else "ok"
    sol = BlockSolution(
        PR=float(0.5 * (th_up + th_down)), nbar=nbar, TH_up=float(th_up), TH_down=float(th_down),
        p0=p0.reshape(Iu, Id), pN=pN.reshape(Iu, Id), p_int=dens.reshape(Iu, Id),
        p_joint=joint.reshape(Iu, Id),
        pi_u=joint.reshape(Iu, Id).sum(axis=1), pi_d=joint.reshape(Iu, Id).sum(axis=0),
        p_empty=float(p0.sum()), p_full=float(pN.sum()),
        hit0=hit0.reshape(Iu, Id), hitN=hitN.reshape(Iu, Id), diag=diag)
    if warn:
        _check(sol, scale)
    return sol


def _issues(g: dict, scale: float) -> list:
    """Diagnostics outside tolerance (failure policy, task T9). Each entry is 'name: value'.

    The same list is stored in diag['issues'] whether or not warnings are emitted, so callers that
    solve with warn=False (the decomposition) can still read diag['status'].
    """
    out = []
    if g["th_mismatch"] > TH_RTOL * scale:
        out.append(f"flow_gap: |TH_up - TH_down| = {g['th_mismatch']:.2e}")
    if abs(g["total_mass"] - 1) > MASS_TOL:
        out.append(f"mass: |mass - 1| = {abs(g['total_mass'] - 1):.2e}")
    if g["min_prob"] < -NEG_TOL:
        out.append(f"negative: min probability {g['min_prob']:.2e}")
    if g.get("max_imag", 0.0) > IMAG_TOL:
        out.append(f"imag: imaginary part {g['max_imag']:.2e}")
    if g["cond_sys"] > COND_WARN:
        out.append(f"cond: cond(closure system) = {g['cond_sys']:.2e}")
    return out


def _check(sol: BlockSolution, scale: float) -> None:
    """Emit one NumericalWarning listing diag['issues'] (rule: log, never clip)."""
    if sol.diag["issues"]:
        warnings.warn("BBsolver diagnostics out of tolerance: " + "; ".join(sol.diag["issues"])
                      + f" (err_indicator {sol.diag['err_indicator']:.1e})",
                      NumericalWarning, stacklevel=3)
