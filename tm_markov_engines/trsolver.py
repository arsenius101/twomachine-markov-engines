# -*- coding: utf-8 -*-
"""
trsolver.py - two-machine continuous-flow line with generalised thresholds.

Tolio, T.A.M., Ratti, A. (2018) "Performance evaluation of two-machine lines with
generalized thresholds", Int. J. Prod. Res., doi 10.1080/00207543.2017.1420922 ("TR").
Full TR model, no restriction:

- H buffer ranges X_h = (x_h^-, x_h^+) (TR Sec. 2.1); contiguous or with gaps
  (x_h^+ != x_{h+1}^-, TR Sec. 2.2). In each range its own joint state set S_h, speeds of the
  two machines, drift nu = u - d, and joint generator (Kronecker sum or any joint chain,
  TR p. 9). Interior rates = operation-dependent at nominal speed + time-dependent
  (TR: Q_h = Q-hat + Q-double-arrow).
- Threshold states Theta_h = [Theta_h^+, Theta_h^-] of every range (on its upper / lower
  threshold, both machines at the same speed mu(Theta)).
- Exiting states Lambda_h = [Upsilon_h^+; Delta_h^-] (hitting the upper threshold with nu > 0,
  the lower with nu < 0) and entering states Omega_h = [Delta_h^+; Upsilon_h^-].
- Global matrices (TR Sec. 2.2): W (Lambda => Omega, probabilities), V (Lambda => Theta,
  probabilities), T (Theta -> Omega, rates), O (Theta -> Theta, rates), between ANY ranges
  (level jumps are allowed: e.g. scrap of a buffer, batches, gaps).

Solution (TR Secs. 2.4.1-2.4.3, App. 1):
  interior  f'(x, Psi_h) = L_h f(x, Psi_h),  f(x, Phi_h) = -(Q_PhiPhi^T)^-1 Q_PsiPhi^T f(x, Psi_h)
            L_h = diag(nu_Psi)^-1 [Q_PsiPsi^T - Q_PhiPsi^T (Q_PhiPhi^T)^-1 Q_PsiPhi^T]
            f(x, S_h) = A_h diag(exp(Gamma_h x)) C_h  (eigenvectors Xi_h, TR p. 8)
  threshold pi(Theta) = B1 g(Lambda),  B1 = [diag(T 1) - (O^T - diag(O 1))]^-1 V^T
            g(Omega) = B2 g(Lambda),   B2 = W^T + T^T B1
  scaling   C_h[r] = exp(alpha_h[r]) C~_h[r], alpha_h = -max(Gamma_h x_h^+, Gamma_h x_h^-) (App. 1,
            Step 1): every exponential evaluated at a threshold is <= 1 in modulus
  closure   B3 C~ = 0; remove one row (Step 3); fix one constant (Step 4); solve; normalise with
            sum_h F(x_h^+, S_h) 1 + sum_h pi(Theta_h) 1 = 1 (Sec. 2.4.3, Step 7).
  Inference (numerical choice inside Step 4): the fixed constant is the one of largest modulus in
  the null vector of B3 (SVD), so that it is not a constant that is zero in the solution; TR only
  asks that its eigenvalue be non-zero. The SVD also gives the diagnostics (smallest and second
  singular value of B3) and the residual of the removed row is reported.

Performance: interior and threshold probabilities, TH of each machine (TR Sec. 2.3), mean level,
and the net rate of level change by jumps J (W, V, T, O between different levels):
TH_up - TH_down + J = 0 is checked.

Interior numerics: TR p. 8 needs independent eigenvectors of L_h; near zero mean drift the
eigenbasis is near-defective (cond ~ 1/eps) and the mean level loses accuracy although TH and mass
checks stay clean. Default method "schur" (inference): the numerics of bbsolver inside each range
(ordered Schur + Sylvester + Van Loan, with every exact zero of L_h deflated, see numerics.py), the
threshold equations B1, B2, B3 of TR, and a null-vector closure (_closure_null_mass) in place of
App. 1 Steps 3-4. method="eig" keeps the paper's eigenvector form (with the App. 1 scaling).
Validation status: see README.md (further independent validation is welcome).
Paper typo: p. 9, f(x, Delta_h) is written with [A_h]_Upsilon_h; it must be [A_h]_Delta_h.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, schur, solve_sylvester

from .numerics import conservation_vectors, deflated_modes

DRIFT_TOL = 1e-8        # |nu| <= DRIFT_TOL * scale -> zero drift (as bbsolver.DRIFT_TOL)
SMALL_GAMMA = 1e-10     # |Gamma| * width below this: integrals by series
XI_COND_MAX = 1e10      # eigenvector matrix worse than this: dependent eigenvectors
XI_COND_WARN = 1e6      # method 'eig': warn above this (nbar error ~ cond * eps, measured, stress tests)
NULL_RATIO_MAX = 1e-9   # smallest / largest singular value of B3 must be below this
GAP_RATIO_MIN = 1e-12   # second smallest / largest must be above this (unique solution)
IMAG_TOL = 1e-9
NEG_TOL = 1e-9


class TRSolverError(ValueError):
    pass


def classify_drift(nu_raw, tol):
    """Drift of each joint state with the zero-drift threshold (|nu| <= tol -> 0) and the requalification rule
    of bbsolver (inference): if no state of the range fills the buffer (or none drains it) while
    nearly balanced states of that sign exist, those states keep their exact drift. Without it a tiny drift
    zeroed by the threshold can make the buffer unable to rise at all and the boundary chain closed."""
    nu_raw = np.asarray(nu_raw, float)
    z = np.abs(nu_raw) <= tol
    nu = np.where(z, 0.0, nu_raw)
    if not np.any(nu > 0) and np.any(z & (nu_raw > 0)):
        nu = np.where(z & (nu_raw > 0), nu_raw, nu)
    if not np.any(nu < 0) and np.any(z & (nu_raw < 0)):
        nu = np.where(z & (nu_raw < 0), nu_raw, nu)
    return nu


@dataclass
class TRRange:
    """Range (lo, hi): joint states with speeds u, d and interior generator Q (rows sum 0)."""
    lo: float
    hi: float
    u: np.ndarray
    d: np.ndarray
    Q: np.ndarray
    labels: tuple = ()


class TRLayout:
    """Index sets of a model (TR notation): Lambda, Omega, Theta, in the order
    Lambda = [Upsilon_1^+; Delta_1^-; ...; Upsilon_H^+; Delta_H^-]
    Omega  = [Delta_1^+;   Upsilon_1^-; ...]
    Theta  = [Theta_1^+;   Theta_1^-;   ...]
    lam[(h, '+', k)], omg[(h, '+', k)], th[(h, '+', j)] give the positions."""

    def __init__(self, ranges, theta_hi, theta_lo, drift_tol=DRIFT_TOL):
        self.ranges = ranges
        self.H = len(ranges)
        scale = max(max(np.max(r.u), np.max(r.d)) for r in ranges) or 1.0
        self.tol = drift_tol * scale
        self.nu, self.up, self.dn, self.zero = [], [], [], []
        for r in ranges:
            nu = classify_drift(np.asarray(r.u, float) - np.asarray(r.d, float), self.tol)
            self.nu.append(nu)
            self.up.append(np.where(nu > 0)[0])
            self.dn.append(np.where(nu < 0)[0])
            self.zero.append(np.where(nu == 0)[0])
        self.theta_hi = [np.asarray(t, float).ravel() for t in theta_hi]
        self.theta_lo = [np.asarray(t, float).ravel() for t in theta_lo]
        self.lam, self.lam_list = {}, []
        self.omg, self.omg_list = {}, []
        self.th, self.th_list = {}, []
        for h in range(self.H):
            for k in self.up[h]:
                self.lam[(h, "+", int(k))] = len(self.lam_list)
                self.lam_list.append((h, "+", int(k)))
            for k in self.dn[h]:
                self.lam[(h, "-", int(k))] = len(self.lam_list)
                self.lam_list.append((h, "-", int(k)))
            for k in self.dn[h]:
                self.omg[(h, "+", int(k))] = len(self.omg_list)
                self.omg_list.append((h, "+", int(k)))
            for k in self.up[h]:
                self.omg[(h, "-", int(k))] = len(self.omg_list)
                self.omg_list.append((h, "-", int(k)))
            for j in range(len(self.theta_hi[h])):
                self.th[(h, "+", j)] = len(self.th_list)
                self.th_list.append((h, "+", j))
            for j in range(len(self.theta_lo[h])):
                self.th[(h, "-", j)] = len(self.th_list)
                self.th_list.append((h, "-", j))
        self.nL, self.nO, self.nT = len(self.lam_list), len(self.omg_list), len(self.th_list)

    def x_of(self, h, side):
        return self.ranges[h].hi if side == "+" else self.ranges[h].lo

    def mu_theta(self):
        out = np.zeros(self.nT)
        for i, (h, s, j) in enumerate(self.th_list):
            out[i] = (self.theta_hi[h] if s == "+" else self.theta_lo[h])[j]
        return out

    def zeros(self):
        """Empty W, V, T, O of the right shapes."""
        return (np.zeros((self.nL, self.nO)), np.zeros((self.nL, self.nT)),
                np.zeros((self.nT, self.nO)), np.zeros((self.nT, self.nT)))

    def entering(self, h, side, k):
        """Column of the target 'joint state k of range h at its threshold `side`':
        ('W', column) if k has the entering drift, ('V', None) if it would need a mass state
        (zero drift or wrong direction), to be resolved by the caller."""
        key = (h, side, int(k))
        if key in self.omg:
            return "W", self.omg[key]
        return "V", None


@dataclass
class TRModel:
    ranges: list
    theta_hi: list
    theta_lo: list
    W: np.ndarray
    V: np.ndarray
    T: np.ndarray
    O: np.ndarray
    drift_tol: float = DRIFT_TOL

    @property
    def layout(self):
        return TRLayout(self.ranges, self.theta_hi, self.theta_lo, self.drift_tol)


@dataclass
class TRSolution:
    PR: float
    TH_up: float
    TH_down: float
    nbar: float
    p_int: list            # per range: interior probability of each joint state
    p_theta_hi: list       # per range: probability of each Theta_h^+ state
    p_theta_lo: list       # per range: probability of each Theta_h^- state
    g_lambda: np.ndarray   # hitting frequencies of the Lambda states
    jump: float            # net rate of level increase by instantaneous jumps
    diag: dict = field(default_factory=dict)


def van_loan_integrals(A: np.ndarray, w: float):
    """I1 = int_0^w e^{As} ds, I2 = int_0^w s e^{As} ds (Van Loan 1978, exp of
    [[A, I, 0], [0, 0, I], [0, 0, 0]] w). Valid for singular and defective A.
    Same construction as bbsolver.van_loan_integrals; not in TR."""
    k = A.shape[0]
    if k == 0:
        z = np.zeros((0, 0), dtype=complex)
        return z, z
    M = np.zeros((3 * k, 3 * k), dtype=complex)
    M[:k, :k] = A
    M[:k, k:2 * k] = np.eye(k)
    M[k:2 * k, 2 * k:] = np.eye(k)
    E = expm(M * w)
    I1 = E[:k, k:2 * k]
    return I1, w * I1 - E[:k, 2 * k:]


class _RangeSol:
    """Interior solution of one range (TR Sec. 2.4.1): f(x, S_h) = F(x) c, c = constants.

    Exposes, for the closure, F(side) (n x m: f at x_h^+ / x_h^- per constant) and Int, IntX
    (n x m: int f dx and int x f dx over the range per constant).

    method 'eig'  : TR p. 8 literally: eigenvectors Xi_h, f = A_h diag(exp(Gamma_h x)) C_h, with the
                    App. 1 Step 1 scaling (reference end x_h^+ for Re gamma > 0, x_h^- otherwise).
                    Fails (TRSolverError) when the eigenvectors are not independent.
    method 'schur': inference, the numerics of bbsolver applied to the range: ordered complex Schur L = Q T Q^H with the eigenvalues Re <= tau first,
                    tau in (0.25/w, 2/w) at the largest gap; the Sylvester equation
                    T11 X - X T22 = -T12 decouples the blocks, so that
                        f_Psi(x) = W1 e^{T11 (x - x^-)} c1 + W2 e^{T22 (x - x^+)} c2,
                        W1 = Q1,  W2 = Q1 X + Q2.
                    Every exponential has modulus <= e^{tau w} <= e^2 (no App. 1 scaling needed);
                    W1 and W2 have orthonormal (W1) or Sylvester-conditioned (W2) columns also when
                    L is (near-)defective, because eigenvalues that coalesce fall in the same block.
                    Integrals by Van Loan (no inverse of T11 / T22, valid at zero eigenvalues).
    """

    def __init__(self, r: TRRange, nu, up, dn, zero, method="schur", legacy_basis=False):
        n = len(nu)
        self.r, self.nu, self.method = r, nu, method
        self.psi = np.concatenate([up, dn]).astype(int)
        P, Z = self.psi, np.asarray(zero, int)
        m = len(P)
        QT = np.asarray(r.Q, float).T
        if len(Z):
            try:
                Kz = -np.linalg.solve(QT[np.ix_(Z, Z)], QT[np.ix_(Z, P)])
            except np.linalg.LinAlgError:
                raise TRSolverError(f"range ({r.lo}, {r.hi}): the zero-drift states form a closed "
                                    f"class (Q_PhiPhi singular)") from None
            L = QT[np.ix_(P, P)] + QT[np.ix_(P, Z)] @ Kz
        else:
            Kz = np.zeros((0, m))
            L = QT[np.ix_(P, P)]
        L = L / nu[P][:, None] if m else L
        self.L = L
        w = r.hi - r.lo

        def full(Fp):                                   # extend to the zero-drift states
            out = np.zeros((n, Fp.shape[1]), complex)
            out[P] = Fp
            if len(Z):
                out[Z] = Kz @ Fp
            return out

        if m == 0:
            self.gamma, self.cond, self.k_left, self.tau = np.zeros(0, complex), 1.0, 0, None
            z = np.zeros((n, 0), complex)
            self._F = {"+": z, "-": z}
            self.Int, self.IntX = z, z
            return
        if method == "eig":
            g, Xi = np.linalg.eig(L)
            cond = np.linalg.cond(Xi)
            if not np.isfinite(cond) or cond > XI_COND_MAX:
                raise TRSolverError(f"range ({r.lo}, {r.hi}): eigenvectors not independent "
                                    f"(cond {cond:.3e}); defective dynamics, e.g. zero mean drift "
                                    f"(TR p. 8)")
            A = full(Xi.astype(complex))
            ref = np.where(g.real > 0, r.hi, r.lo)      # App. 1 Step 1
            e_lo, e_hi = np.exp(g * (r.lo - ref)), np.exp(g * (r.hi - ref))
            small = np.abs(g) * w < SMALL_GAMMA
            gs = np.where(small, 1.0, g)
            I = np.where(small, w, (e_hi - e_lo) / gs)
            Jx = lambda x, e: (x / gs - 1.0 / gs ** 2) * e
            J = np.where(small, 0.5 * (r.hi ** 2 - r.lo ** 2), Jx(r.hi, e_hi) - Jx(r.lo, e_lo))
            self.A = A
            self._F = {"+": A * e_hi[None, :], "-": A * e_lo[None, :]}
            self.Int, self.IntX = A * I[None, :], A * J[None, :]
            self.gamma, self.cond, self.k_left, self.tau = g, cond, None, None
            return
        if method != "schur":
            raise TRSolverError(f"unknown interior method {method!r}")
        Ucons = np.zeros((0, m)) if legacy_basis else conservation_vectors(r.Q, nu, P)
        self.n_conservation, self.conservation_residual = len(Ucons), float("nan")
        if len(Ucons):
            # the exact zeros of L (one per closed class of the interior chain) deflated before Schur
            W1, W2, T11, T22, k, tau, g, res, _ = deflated_modes(L, Ucons, w)
            self.conservation_residual = res
        else:                                          # legacy: Schur of the whole L, no deflation
            g = np.linalg.eigvals(L)
            cands = np.linspace(0.25 / w, 2.0 / w, 50)
            tau = cands[int(np.argmax([np.min(np.abs(g.real - t)) for t in cands]))]
            Ts, Qs, k = schur(L.astype(complex), output="complex", sort=lambda z: z.real <= tau)
            T11, T12, T22 = Ts[:k, :k], Ts[:k, k:], Ts[k:, k:]
            X = solve_sylvester(T11, -T22, -T12) if 0 < k < m else np.zeros((k, m - k), complex)
            W1 = Qs[:, :k]
            W2 = Qs[:, :k] @ X + Qs[:, k:]
        E1 = expm(T11 * w) if k else np.zeros((0, 0), complex)
        E2 = expm(-T22 * w) if k < m else np.zeros((0, 0), complex)
        self._F = {"-": full(np.hstack([W1, W2 @ E2])), "+": full(np.hstack([W1 @ E1, W2]))}
        I1a, I2a = van_loan_integrals(T11, w)           # int_0^w e^{T11 s}, int_0^w s e^{T11 s}
        I1b, I2b = van_loan_integrals(-T22, w)          # x = x^+ - s
        self.Int = full(np.hstack([W1 @ I1a, W2 @ I1b]))
        self.IntX = full(np.hstack([W1 @ (r.lo * I1a + I2a), W2 @ (r.hi * I1b - I2b)]))
        self.gamma, self.k_left, self.tau = g, k, tau
        self.cond = float(np.linalg.cond(np.hstack([W1, W2])))

    def F(self, side):
        return self._F[side]


def _check(model: TRModel, lay: TRLayout):
    W, V, T, O = (np.asarray(a, float) for a in (model.W, model.V, model.T, model.O))
    for name, a, sh in (("W", W, (lay.nL, lay.nO)), ("V", V, (lay.nL, lay.nT)),
                        ("T", T, (lay.nT, lay.nO)), ("O", O, (lay.nT, lay.nT))):
        if a.shape != sh:
            raise TRSolverError(f"{name} has shape {a.shape}, expected {sh}")
        if np.any(a < 0):
            raise TRSolverError(f"{name} has negative entries")
    rows = W.sum(axis=1) + V.sum(axis=1)
    bad = np.where(np.abs(rows - 1.0) > 1e-12)[0]
    if len(bad):
        raise TRSolverError(f"rows of [W V] are not probability vectors for Lambda states "
                            f"{[lay.lam_list[i] for i in bad[:5]]}")
    for h, r in enumerate(model.ranges):
        if not r.hi > r.lo:
            raise TRSolverError(f"range {h}: empty ({r.lo}, {r.hi})")
        if h and r.lo < model.ranges[h - 1].hi - 1e-12:
            raise TRSolverError(f"ranges {h - 1} and {h} overlap")
    return W, V, T, O


def _mass_row(B1, G_L, rs, off, nC):
    """Contribution of each constant to the total probability (TR Sec. 2.4.3, normalisation equation)."""
    nrow = np.zeros(nC, complex)
    for h, s in enumerate(rs):
        nrow[off[h]:off[h] + len(s.psi)] = s.Int.sum(axis=0)
    return nrow + (B1 @ G_L).sum(axis=0)


def _closure_app1(B3, B1, G_L, rs, off, nC):
    """TR App. 1 Steps 3-7 as in the first version of trsolver (legacy): remove the first row of B3, fix the constant of
    largest modulus in the SVD null vector (inference), solve, normalise."""
    U, sv, Vh = np.linalg.svd(B3)
    s_max = sv[0] if len(sv) and sv[0] > 0 else 1.0
    null_ratio = sv[-1] / s_max if len(sv) else 0.0
    gap_ratio = sv[-2] / s_max if len(sv) > 1 else 1.0
    if null_ratio > NULL_RATIO_MAX:
        raise TRSolverError(f"threshold equations have no non-trivial solution "
                            f"(smallest singular value ratio {null_ratio:.3e})")
    if gap_ratio < GAP_RATIO_MIN:
        raise TRSolverError(f"solution not unique (second singular value ratio {gap_ratio:.3e}): "
                            f"reducible model?")
    null = Vh[-1].conj()
    jstar = int(np.argmax(np.abs(null)))
    keep = [c for c in range(nC) if c != jstar]
    B3r = B3[1:]                                    # Step 3: remove the first row
    C = np.zeros(nC, complex)
    C[jstar] = 1.0                                  # Step 4
    if nC > 1:
        C[keep] = np.linalg.solve(B3r[:, keep], -B3r[:, jstar])
    removed_res = abs(B3[0] @ C) / max(1.0, float(np.max(np.abs(B3[0]))) * float(np.max(np.abs(C))))
    pi = B1 @ (G_L @ C)                             # Step 6
    norm = (_mass_row(B1, G_L, rs, off, nC) @ C)
    return C / norm, pi / norm, null_ratio, gap_ratio, float(removed_res), float("nan")


def _closure_lstsq(B3, B1, G_L, rs, off, nC):
    """Ablation V2 (the closure of bbsolver): the threshold equations B3 C = 0 (one exact
    dependency, TR p. 10) and the normalisation (TR Sec. 2.4.3) in one system, rows normalised, columns
    equilibrated, least squares. Equilibration matters because the SVD rank cut is not invariant to the scale of
    the constants (a boundary-layer mode has a tiny column and a huge constant); the normalisation row keeps every
    column away from zero (a column of B3 alone can vanish in exact arithmetic).
    Returns C, pi, null_ratio and gap_ratio of the equilibrated B3, the residual and cond of the solved system."""
    nrow = _mass_row(B1, G_L, rs, off, nC)
    rn = np.linalg.norm(B3, axis=1)
    rn[rn == 0] = 1.0
    nn = np.linalg.norm(nrow)
    if nn == 0:
        raise TRSolverError("the constants carry no probability mass")
    A = np.vstack([B3 / rn[:, None], nrow / nn])
    b = np.zeros(A.shape[0], complex)
    b[-1] = 1.0 / nn
    cs = np.linalg.norm(A, axis=0)
    cs[cs == 0] = 1.0
    As = A / cs
    sv_all = np.linalg.svd(As, compute_uv=False)
    cond = float(sv_all[0] / sv_all[-1]) if sv_all[-1] > 0 else np.inf
    if sv_all[-1] < GAP_RATIO_MIN * sv_all[0]:
        raise TRSolverError(f"solution not unique (closure condition number {cond:.3e}): reducible model?")
    sv3 = np.linalg.svd(As[:-1], compute_uv=False)
    null_ratio = float(sv3[-1] / sv3[0]) if len(sv3) and sv3[0] > 0 else 0.0
    gap_ratio = float(sv3[-2] / sv3[0]) if len(sv3) > 1 and sv3[0] > 0 else 1.0
    if len(sv3) >= nC and null_ratio > NULL_RATIO_MAX:
        raise TRSolverError(f"threshold equations have no non-trivial solution "
                            f"(smallest singular value ratio {null_ratio:.3e})")
    y = np.linalg.lstsq(As, b, rcond=None)[0]
    res = float(np.max(np.abs(As @ y - b)) * nn)
    C = y / cs
    pi = B1 @ (G_L @ C)
    norm = nrow @ C
    return C / norm, pi / norm, null_ratio, gap_ratio, res, cond


def _equilibrated(B3, floor=None):
    """Column scales of B3 (norms), with columns below floor * max norm left unscaled relative to that floor
    (a column that is zero in exact arithmetic must not be blown up to O(1))."""
    cs = np.linalg.norm(B3, axis=0)
    top = cs.max() if len(cs) else 1.0
    f = np.finfo(float).eps * 1e3 if floor is None else floor
    return np.maximum(cs, f * top) if top > 0 else np.ones_like(cs)


def _closure_app1_eq(B3, B1, G_L, rs, off, nC):
    """Ablation V1: App. 1 Steps 3-7 on the column-equilibrated B3 (columns scaled by their own norm, floored).
    Accurate at zero mean drift with thresholds, but refuses blocks where a column of B3 vanishes in exact
    arithmetic (docs/trsolver-numerics.md, Sec. 3)."""
    cs = _equilibrated(B3)
    Bs = B3 / cs
    U, sv, Vh = np.linalg.svd(Bs)
    null_ratio = sv[-1] / sv[0]
    gap_ratio = sv[-2] / sv[0] if len(sv) > 1 else 1.0
    if null_ratio > NULL_RATIO_MAX:
        raise TRSolverError(f"threshold equations have no non-trivial solution ({null_ratio:.3e})")
    if gap_ratio < GAP_RATIO_MIN:
        raise TRSolverError(f"solution not unique (second singular value ratio {gap_ratio:.3e})")
    jstar = int(np.argmax(np.abs(Vh[-1])))
    keep = [c_ for c_ in range(nC) if c_ != jstar]
    C = np.zeros(nC, complex); C[jstar] = 1.0
    if nC > 1:
        C[keep] = np.linalg.solve(Bs[1:][:, keep], -Bs[1:][:, jstar])
    res = abs(Bs[0] @ C) / max(1.0, float(np.max(np.abs(C))))
    C = C / cs
    pi = B1 @ (G_L @ C)
    norm = _mass_row(B1, G_L, rs, off, nC) @ C
    return C / norm, pi / norm, null_ratio, gap_ratio, float(res), float(sv[0] / sv[-2])


def _closure_null(B3, B1, G_L, rs, off, nC):
    """Ablation V3: null vector of the column-equilibrated B3 (own norms, floored) by SVD, then normalisation.
    Same refusals as V1 (docs/trsolver-numerics.md, Sec. 3)."""
    cs = _equilibrated(B3)
    Bs = B3 / cs
    U, sv, Vh = np.linalg.svd(Bs)
    null_ratio = sv[-1] / sv[0]
    gap_ratio = sv[-2] / sv[0] if len(sv) > 1 else 1.0
    if null_ratio > NULL_RATIO_MAX:
        raise TRSolverError(f"threshold equations have no non-trivial solution ({null_ratio:.3e})")
    if gap_ratio < GAP_RATIO_MIN:
        raise TRSolverError(f"solution not unique (second singular value ratio {gap_ratio:.3e})")
    C = Vh[-1].conj() / cs
    pi = B1 @ (G_L @ C)
    norm = _mass_row(B1, G_L, rs, off, nC) @ C
    return C / norm, pi / norm, null_ratio, gap_ratio, float(sv[-1] / sv[0]), float(sv[0] / sv[-2])


def _closure_null_mass(B3, B1, G_L, rs, off, nC):
    """Default closure (inference). TR App. 1 fixes one constant and solves the threshold equations with one
    row removed; here the null vector of B3 (one exact dependency, TR p. 10) is taken from the SVD of B3 / cs and
    then normalised (TR Sec. 2.4.3). Column scales cs_c = max(|B3_c|, (max|B3| / max|m|) |m_c|), m = mass of each
    constant: a column that is zero in B3 in exact arithmetic but carries mass (a mode that satisfies the
    threshold equations by itself) keeps its mass scale, while a column small in both (a boundary-layer mode of a
    tiny kept drift) is equilibrated. Measured against the other closures in docs/trsolver-numerics.md."""
    m = np.abs(_mass_row(B1, G_L, rs, off, nC))
    nb = np.linalg.norm(B3, axis=0)
    cs = np.maximum(nb, (nb.max() / max(m.max(), np.finfo(float).tiny)) * m)
    cs[cs == 0] = 1.0
    Bs = B3 / cs
    U, sv, Vh = np.linalg.svd(Bs)
    null_ratio = sv[-1] / sv[0]
    gap_ratio = sv[-2] / sv[0] if len(sv) > 1 else 1.0
    if null_ratio > NULL_RATIO_MAX:
        raise TRSolverError(f"threshold equations have no non-trivial solution ({null_ratio:.3e})")
    if gap_ratio < GAP_RATIO_MIN:
        raise TRSolverError(f"solution not unique (second singular value ratio {gap_ratio:.3e})")
    C = Vh[-1].conj() / cs
    pi = B1 @ (G_L @ C)
    norm = _mass_row(B1, G_L, rs, off, nC) @ C
    return C / norm, pi / norm, null_ratio, gap_ratio, float(sv[-1] / sv[0]), float(sv[0] / sv[-2])


CLOSURES = {"lstsq": "_closure_lstsq", "app1_eq": "_closure_app1_eq", "null": "_closure_null",
            "null_mass": "_closure_null_mass"}


def solve_tr(model: TRModel, *, method: str = "schur", legacy_basis: bool = False,
             warn: bool = True, closure: str = "null_mass") -> TRSolution:
    """Solve the TR model (Secs. 2.4.1-2.4.3, App. 1). `method` selects the interior solution of
    each range (see _RangeSol): "schur" (default) or "eig" (TR p. 8 / App. 1).

    Numerics (inference, the same as bbsolver): with method "schur" the exact zeros of each range's L are deflated
    (numerics.deflated_modes) and the closure is `closure` (default "null_mass", see _closure_null_mass;
    "lstsq", "app1_eq", "null" are the ablation variants). legacy_basis=True gives the first version:
    Schur of the whole L and the App. 1 closure (to be combined with drift_tol=1e-6 in the builders for the
    old classification; the requalification rule of classify_drift is always applied)."""
    lay = model.layout
    W, V, T, O = _check(model, lay)
    rs = [_RangeSol(r, lay.nu[h], lay.up[h], lay.dn[h], lay.zero[h], method, legacy_basis)
          for h, r in enumerate(model.ranges)]
    off, k = [], 0
    for s in rs:
        off.append(k)
        k += len(s.psi)
    nC = k
    if nC != lay.nO:
        raise TRSolverError(f"{nC} constants for {lay.nO} entering states")
    # g(Lambda) = G_L C,  g(Omega) = G_O C   (TR Sec. 2.3)
    G_L = np.zeros((lay.nL, nC), complex)
    for i, (h, s, kk) in enumerate(lay.lam_list):
        G_L[i, off[h]:off[h] + len(rs[h].psi)] = abs(rs[h].nu[kk]) * rs[h].F(s)[kk]
    G_O = np.zeros((lay.nO, nC), complex)
    for i, (h, s, kk) in enumerate(lay.omg_list):
        G_O[i, off[h]:off[h] + len(rs[h].psi)] = abs(rs[h].nu[kk]) * rs[h].F(s)[kk]
    Od = O.copy()
    np.fill_diagonal(Od, 0.0)
    if lay.nT:
        Mth = np.diag(T.sum(axis=1)) + np.diag(Od.sum(axis=1)) - Od.T
        try:
            B1 = np.linalg.solve(Mth, V.T)
        except np.linalg.LinAlgError:
            raise TRSolverError("threshold states with no exit (absorbing): "
                                "diag(T 1) - (O^T - diag(O 1)) is singular") from None
    else:
        B1 = np.zeros((0, lay.nL))
    B2 = W.T + T.T @ B1
    B3 = G_O - B2 @ G_L
    if legacy_basis:
        C, pi, null_ratio, gap_ratio, removed_res, cond_closure = _closure_app1(B3, B1, G_L, rs, off, nC)
    else:
        C, pi, null_ratio, gap_ratio, removed_res, cond_closure = globals()[CLOSURES[closure]](
            B3, B1, G_L, rs, off, nC)
    # performance
    p_int, TH_u, TH_d, nbar, imag = [], 0.0, 0.0, 0.0, 0.0
    for h, s in enumerate(rs):
        c = C[off[h]:off[h] + len(s.psi)]
        P = s.Int @ c
        X = s.IntX @ c
        imag = max([imag] + ([float(np.max(np.abs(P.imag)))] if len(P) else []))
        P = P.real
        p_int.append(P)
        TH_u += float(P @ np.asarray(s.r.u, float))
        TH_d += float(P @ np.asarray(s.r.d, float))
        nbar += float(np.sum(X.real))
    imag = max([imag] + ([float(np.max(np.abs(pi.imag)))] if len(pi) else []))
    pi = pi.real
    mu_th = lay.mu_theta()
    TH_u += float(pi @ mu_th)
    TH_d += float(pi @ mu_th)
    x_th = np.array([lay.x_of(h, s) for (h, s, _) in lay.th_list])
    x_om = np.array([lay.x_of(h, s) for (h, s, _) in lay.omg_list])
    x_la = np.array([lay.x_of(h, s) for (h, s, _) in lay.lam_list])
    nbar += float(pi @ x_th) if lay.nT else 0.0
    gL = (G_L @ C).real
    jump = float(gL @ (W @ x_om - W.sum(axis=1) * x_la) + gL @ (V @ x_th - V.sum(axis=1) * x_la))
    if lay.nT:
        jump += float(pi @ (T @ x_om - T.sum(axis=1) * x_th) + pi @ (Od @ x_th - Od.sum(axis=1) * x_th))
    p_hi, p_lo = [], []
    for h in range(lay.H):
        p_hi.append(np.array([pi[lay.th[(h, "+", j)]] for j in range(len(lay.theta_hi[h]))]))
        p_lo.append(np.array([pi[lay.th[(h, "-", j)]] for j in range(len(lay.theta_lo[h]))]))
    mass = sum(p.sum() for p in p_int) + float(pi.sum())
    neg = min([float(p.min()) for p in p_int + [pi] if len(p)] + [0.0])
    diag = dict(null_ratio=null_ratio, gap_ratio=gap_ratio, removed_row_residual=float(removed_res),
                cond_closure=cond_closure,
                imag=imag, mass_error=abs(mass - 1.0), min_prob=neg,
                balance=abs(TH_u - TH_d + jump), xi_cond=max(s.cond for s in rs), n_constants=nC,
                method=method, legacy_basis=legacy_basis,
                conservation_residual=float(np.nanmax([getattr(s, "conservation_residual", np.nan)
                                                        for s in rs] + [0.0])),
                n_conservation=[getattr(s, "n_conservation", 0) for s in rs])
    if warn:
        if method == "eig" and diag["xi_cond"] > XI_COND_WARN:
            warnings.warn(f"TR: eigenvector condition number {diag['xi_cond']:.2e} (near-defective "
                          f"range); the mean level may be inaccurate, use method='schur'",
                          RuntimeWarning, 2)
        if imag > IMAG_TOL:
            warnings.warn(f"TR: imaginary part {imag:.2e} in the probabilities", RuntimeWarning, 2)
        if neg < -NEG_TOL:
            warnings.warn(f"TR: negative probability {neg:.2e} (not clipped)", RuntimeWarning, 2)
    return TRSolution(0.5 * (TH_u + TH_d), TH_u, TH_d, nbar, p_int, p_hi, p_lo, gL, jump, diag)


# ======================================================================================
# Builders
# ======================================================================================
def _gen(lam):
    lam = np.asarray(lam, float).copy()
    np.fill_diagonal(lam, 0.0)
    np.fill_diagonal(lam, -lam.sum(axis=1))
    return lam


def _split(mu, lam, time_dep):
    """Operation-dependent and time-dependent off-diagonal rates (TR Q-hat, Q-double-arrow).
    Default (bbsolver / CG convention): transitions out of states with mu > 0 are
    operation-dependent, those out of states with mu = 0 time-dependent."""
    off = np.asarray(lam, float).copy()
    np.fill_diagonal(off, 0.0)
    if time_dep is None:
        td = np.where((np.asarray(mu) == 0)[:, None], off, 0.0)
    else:
        td = np.asarray(time_dep, float).copy()
        np.fill_diagonal(td, 0.0)
        if np.any(td > off + 1e-15):
            raise TRSolverError("time-dependent rates larger than the total rates")
    return off - td, td


class TwoMachines:
    """Joint chain of two independent machines, k = i * Id + j (bbsolver ordering)."""

    def __init__(self, mu_u, lam_u, mu_d, lam_d, time_dep_u=None, time_dep_d=None):
        self.mu_u, self.mu_d = np.asarray(mu_u, float), np.asarray(mu_d, float)
        self.Iu, self.Id = len(self.mu_u), len(self.mu_d)
        self.n = self.Iu * self.Id
        self.u = np.repeat(self.mu_u, self.Id)
        self.d = np.tile(self.mu_d, self.Iu)
        self.opu, self.tdu = _split(self.mu_u, lam_u, time_dep_u)
        self.opd, self.tdd = _split(self.mu_d, lam_d, time_dep_d)
        self.Q = np.kron(_gen(self.opu + self.tdu), np.eye(self.Id)) + \
            np.kron(np.eye(self.Iu), _gen(self.opd + self.tdd))

    def moves(self, k, ru=1.0, rd=1.0, freeze_up_op=False):
        """Transitions out of joint state k: list of (k2, rate); operation-dependent rates of the
        upstream / downstream machine scaled by ru / rd (TR: Q-hat * mu_eff / mu)."""
        i, j = divmod(k, self.Id)
        out = []
        for i2 in range(self.Iu):
            if i2 != i:
                r = (0.0 if freeze_up_op else ru) * self.opu[i, i2] + self.tdu[i, i2]
                if r > 0:
                    out.append((i2 * self.Id + j, r))
        for j2 in range(self.Id):
            if j2 != j:
                r = rd * self.opd[j, j2] + self.tdd[j, j2]
                if r > 0:
                    out.append((i * self.Id + j2, r))
        return out


def _standard_lower(lay, W, V, T, O, h, m2, idx_map=None):
    """TG lower boundary on range h (x = lo): Theta_h^- = joint states with nu <= 0, speed u;
    downstream operation-dependent rates scaled by u / d (TG eq. 17)."""
    nu = lay.nu[h]
    mass = [k for k in range(len(nu)) if nu[k] <= 0]
    pos = {k: j for j, k in enumerate(mass)}
    for k in lay.dn[h]:
        V[lay.lam[(h, "-", int(k))], lay.th[(h, "-", pos[int(k)])]] = 1.0
    for j, k in enumerate(mass):
        i, jj = divmod(k, m2.Id)
        rd = min(1.0, m2.mu_u[i] / m2.mu_d[jj]) if m2.mu_d[jj] > 0 else 1.0
        for k2, r in m2.moves(k, rd=rd):
            if k2 in pos:
                O[lay.th[(h, "-", j)], lay.th[(h, "-", pos[k2])]] += r
            else:
                T[lay.th[(h, "-", j)], lay.omg[(h, "-", k2)]] += r
    return np.array([m2.u[k] for k in mass])


def _standard_upper(lay, W, V, T, O, h, m2):
    """TG upper boundary on range h (x = hi): Theta_h^+ = joint states with nu >= 0, speed d;
    upstream operation-dependent rates scaled by d / u (TG eq. 30)."""
    nu = lay.nu[h]
    mass = [k for k in range(len(nu)) if nu[k] >= 0]
    pos = {k: j for j, k in enumerate(mass)}
    for k in lay.up[h]:
        V[lay.lam[(h, "+", int(k))], lay.th[(h, "+", pos[int(k)])]] = 1.0
    for j, k in enumerate(mass):
        i, jj = divmod(k, m2.Id)
        ru = min(1.0, m2.mu_d[jj] / m2.mu_u[i]) if m2.mu_u[i] > 0 else 1.0
        for k2, r in m2.moves(k, ru=ru):
            if k2 in pos:
                O[lay.th[(h, "+", j)], lay.th[(h, "+", pos[k2])]] += r
            else:
                T[lay.th[(h, "+", j)], lay.omg[(h, "+", k2)]] += r
    return np.array([m2.d[k] for k in mass])


def _theta_sizes(m2, tol, lower=True, upper=True):
    nu = classify_drift(m2.u - m2.d, tol)
    return (int(np.sum(nu <= 0)) if lower else 0), (int(np.sum(nu >= 0)) if upper else 0)


def tg_model(mu_u, lam_u, mu_d, lam_d, N, thresholds=(), *, time_dep_u=None, time_dep_d=None,
             drift_tol=DRIFT_TOL) -> TRModel:
    """TG line as a TR model; `thresholds` adds transparent thresholds (W maps every arrival
    to the same joint state entering the adjacent range)."""
    m2 = TwoMachines(mu_u, lam_u, mu_d, lam_d, time_dep_u, time_dep_d)
    tol = drift_tol * max(m2.mu_u.max(), m2.mu_d.max())
    xs = [0.0] + sorted(float(t) for t in thresholds) + [float(N)]
    H = len(xs) - 1
    ranges = [TRRange(xs[h], xs[h + 1], m2.u, m2.d, m2.Q) for h in range(H)]
    n0, nN = _theta_sizes(m2, tol)
    th_hi = [np.zeros(0)] * (H - 1) + [np.zeros(nN)]
    th_lo = [np.zeros(n0)] + [np.zeros(0)] * (H - 1)
    lay = TRLayout(ranges, th_hi, th_lo, drift_tol)
    W, V, T, O = lay.zeros()
    th_lo[0] = _standard_lower(lay, W, V, T, O, 0, m2)
    th_hi[-1] = _standard_upper(lay, W, V, T, O, H - 1, m2)
    for h in range(H - 1):
        for k in lay.up[h]:
            W[lay.lam[(h, "+", int(k))], lay.omg[(h + 1, "-", int(k))]] = 1.0
        for k in lay.dn[h + 1]:
            W[lay.lam[(h + 1, "-", int(k))], lay.omg[(h, "+", int(k))]] = 1.0
    return TRModel(ranges, th_hi, th_lo, W, V, T, O, drift_tol)


def gap_model(mu_u, lam_u, mu_d, lam_d, N, a, b, *, drift_tol=DRIFT_TOL) -> TRModel:
    """Ranges (0, a) and (b, N) with a gap (a, b): arrivals at a from below jump to b, arrivals
    at b from above jump to a (TR Sec. 2.2, x_1^+ != x_2^-). Same dynamics as the TG line of
    size N - (b - a) with the second part shifted by b - a."""
    m2 = TwoMachines(mu_u, lam_u, mu_d, lam_d)
    tol = drift_tol * max(m2.mu_u.max(), m2.mu_d.max())
    ranges = [TRRange(0.0, a, m2.u, m2.d, m2.Q), TRRange(b, float(N), m2.u, m2.d, m2.Q)]
    n0, nN = _theta_sizes(m2, tol)
    th_hi, th_lo = [np.zeros(0), np.zeros(nN)], [np.zeros(n0), np.zeros(0)]
    lay = TRLayout(ranges, th_hi, th_lo, drift_tol)
    W, V, T, O = lay.zeros()
    th_lo[0] = _standard_lower(lay, W, V, T, O, 0, m2)
    th_hi[1] = _standard_upper(lay, W, V, T, O, 1, m2)
    for k in lay.up[0]:
        W[lay.lam[(0, "+", int(k))], lay.omg[(1, "-", int(k))]] = 1.0
    for k in lay.dn[1]:
        W[lay.lam[(1, "-", int(k))], lay.omg[(0, "+", int(k))]] = 1.0
    return TRModel(ranges, th_hi, th_lo, W, V, T, O, drift_tol)


def scrap_model(mu_u, lam_u, mu_d, lam_d, N, a, *, drift_tol=DRIFT_TOL) -> TRModel:
    """Scrap policy: when the buffer becomes full, the material above level a is scrapped
    instantly (the level jumps from N to a, 0 <= a < N). Non-local W (jump between levels).
    a > 0: ranges (0, a), (a, N) with a transparent threshold at a."""
    m2 = TwoMachines(mu_u, lam_u, mu_d, lam_d)
    tol = drift_tol * max(m2.mu_u.max(), m2.mu_d.max())
    xs = [0.0, float(N)] if a == 0 else [0.0, float(a), float(N)]
    H = len(xs) - 1
    ranges = [TRRange(xs[h], xs[h + 1], m2.u, m2.d, m2.Q) for h in range(H)]
    n0, _ = _theta_sizes(m2, tol)
    th_hi = [np.zeros(0)] * H
    th_lo = [np.zeros(n0)] + [np.zeros(0)] * (H - 1)
    lay = TRLayout(ranges, th_hi, th_lo, drift_tol)
    W, V, T, O = lay.zeros()
    th_lo[0] = _standard_lower(lay, W, V, T, O, 0, m2)
    for h in range(H - 1):
        for k in lay.up[h]:
            W[lay.lam[(h, "+", int(k))], lay.omg[(h + 1, "-", int(k))]] = 1.0
        for k in lay.dn[h + 1]:
            W[lay.lam[(h + 1, "-", int(k))], lay.omg[(h, "+", int(k))]] = 1.0
    for k in lay.up[H - 1]:                         # full: jump to a, still nu > 0 -> enters going up
        W[lay.lam[(H - 1, "+", int(k))], lay.omg[(H - 1 if a == 0 else 1, "-", int(k))]] = 1.0
    return TRModel(ranges, th_hi, th_lo, W, V, T, O, drift_tol)


def restart_model(mu_u, lam_u, mu_d, lam_d, N, h, *, drift_tol=DRIFT_TOL) -> TRModel:
    """Restart (hysteresis) policy: when the buffer becomes full the upstream machine is switched
    off; it is switched on again when the level falls to h (0 < h < N). While off it does not
    produce; its operation-dependent transitions are frozen, the time-dependent ones continue.
    Range 1 (0, h): on states; range 2 (h, N): on states (0..n-1) and off states (n..2n-1).
    Theta_1^-: TG lower boundary; Theta_1^+: on states with zero drift (they stay at h);
    Theta_2^+: off states with the downstream machine down (they stay at N)."""
    m2 = TwoMachines(mu_u, lam_u, mu_d, lam_d)
    n = m2.n
    tol = drift_tol * max(m2.mu_u.max(), m2.mu_d.max())
    Q_off = np.zeros((n, n))
    for k in range(n):
        for k2, r in m2.moves(k, freeze_up_op=True):
            Q_off[k, k2] += r
    np.fill_diagonal(Q_off, -Q_off.sum(axis=1))
    r1 = TRRange(0.0, float(h), m2.u, m2.d, m2.Q)
    Q2 = np.zeros((2 * n, 2 * n))
    Q2[:n, :n], Q2[n:, n:] = m2.Q, Q_off
    r2 = TRRange(float(h), float(N), np.concatenate([m2.u, np.zeros(n)]), np.concatenate([m2.d, m2.d]), Q2)
    nu_on = classify_drift(m2.u - m2.d, tol)
    zero_on = [k for k in range(n) if nu_on[k] == 0]
    pos_h = {k: j for j, k in enumerate(zero_on)}
    stuck_N = [k for k in range(n) if m2.d[k] <= tol]
    pos_N = {k: j for j, k in enumerate(stuck_N)}
    n0, _ = _theta_sizes(m2, tol)
    th_hi = [m2.u[zero_on], np.zeros(len(stuck_N))]
    th_lo = [np.zeros(n0), np.zeros(0)]
    lay = TRLayout([r1, r2], th_hi, th_lo, drift_tol)
    W, V, T, O = lay.zeros()
    th_lo[0] = _standard_lower(lay, W, V, T, O, 0, m2)

    def on_at_h(row_W, row_V, k):
        """'on state k at level h': up into range 2, down into range 1, or stays (Theta_1^+)."""
        if nu_on[k] > 0:
            row_W[lay.omg[(1, "-", k)]] += 1.0
        elif nu_on[k] < 0:
            row_W[lay.omg[(0, "+", k)]] += 1.0
        else:
            row_V[lay.th[(0, "+", pos_h[k])]] += 1.0

    for k in lay.up[0]:                                         # on, from below at h: passes
        W[lay.lam[(0, "+", int(k))], lay.omg[(1, "-", int(k))]] = 1.0
    for k in lay.dn[1]:                                         # range 2 reaching h from above
        k = int(k)
        i = lay.lam[(1, "-", k)]
        on_at_h(W[i], V[i], k if k < n else k - n)              # off states are switched on
    for k in lay.up[1]:                                         # on reaching N: switched off
        k = int(k)
        i = lay.lam[(1, "+", k)]
        if k in pos_N:
            V[i, lay.th[(1, "+", pos_N[k])]] = 1.0
        else:
            W[i, lay.omg[(1, "+", n + k)]] = 1.0
    for j, k in enumerate(zero_on):                             # Theta_1^+ (on, zero drift at h)
        rowT, rowO = T[lay.th[(0, "+", j)]], O[lay.th[(0, "+", j)]]
        for k2, r in m2.moves(k):
            if nu_on[k2] > 0:
                rowT[lay.omg[(1, "-", k2)]] += r
            elif nu_on[k2] < 0:
                rowT[lay.omg[(0, "+", k2)]] += r
            else:
                rowO[lay.th[(0, "+", pos_h[k2])]] += r
    for j, k in enumerate(stuck_N):                             # Theta_2^+ (off, Md down, at N)
        rowT, rowO = T[lay.th[(1, "+", j)]], O[lay.th[(1, "+", j)]]
        for k2, r in m2.moves(k, freeze_up_op=True):
            if k2 in pos_N:
                rowO[lay.th[(1, "+", pos_N[k2])]] += r
            else:
                rowT[lay.omg[(1, "+", n + k2)]] += r
    return TRModel([r1, r2], th_hi, th_lo, W, V, T, O, drift_tol)


def shared_repairman_model(N, t, p_u, r_u, mu_u, p_d, r_d, mu_d, *, drift_tol=DRIFT_TOL) -> TRModel:
    """Shared repairman (TR Sec. 3.2): two machines with states O (up) / F (failed), one repairman. When both
    are failed, the upstream machine is repaired if the level is below the threshold t, the downstream one
    otherwise. Joint states k = 0 OF, 1 FO, 2 OO, 3 FF (upstream letter first), u = mu_u [1, 0, 1, 0],
    d = mu_d [0, 1, 1, 0]. Failures are operation-dependent (TR Q-hat), repairs time-dependent (TR Q-double
    arrow; range 1 repairs FF -> OF, range 2 FF -> FO). t = 0 or t = N gives a single range.

    Boundaries (inference, TG Sec. 5 applied to the joint chain): at x = 0 the mass states are those with
    nu <= 0, the downstream machine works at min(d, u) and its operation-dependent rates are scaled by
    min(d, u) / d; at x = N symmetrically with nu >= 0 and the upstream machine.
    """
    u = mu_u * np.array([1.0, 0.0, 1.0, 0.0])
    d = mu_d * np.array([0.0, 1.0, 1.0, 0.0])
    OF, FO, OO, FF = range(4)
    op_u = np.zeros((4, 4)); op_u[OO, FO] = p_u; op_u[OF, FF] = p_u          # upstream failures
    op_d = np.zeros((4, 4)); op_d[OO, OF] = p_d; op_d[FO, FF] = p_d          # downstream failures
    td = np.zeros((4, 4)); td[OF, OO] = r_d; td[FO, OO] = r_u                # single failures: repaired
    td1, td2 = td.copy(), td.copy()
    td1[FF, OF] = r_u                                                       # range 1: repair upstream
    td2[FF, FO] = r_d                                                       # range 2: repair downstream

    def gen(tdh):
        Q = op_u + op_d + tdh
        return Q - np.diag(Q.sum(axis=1))

    if t <= 0:
        xs, tds = [0.0, float(N)], [td2]
    elif t >= N:
        xs, tds = [0.0, float(N)], [td1]
    else:
        xs, tds = [0.0, float(t), float(N)], [td1, td2]
    H = len(xs) - 1
    ranges = [TRRange(xs[h], xs[h + 1], u, d, gen(tds[h])) for h in range(H)]
    tol = drift_tol * max(mu_u, mu_d)
    nu = classify_drift(u - d, tol)
    lo_mass = [k for k in range(4) if nu[k] <= 0]
    hi_mass = [k for k in range(4) if nu[k] >= 0]
    th_lo = [np.array([u[k] for k in lo_mass])] + [np.zeros(0)] * (H - 1)
    th_hi = [np.zeros(0)] * (H - 1) + [np.array([d[k] for k in hi_mass])]
    lay = TRLayout(ranges, th_hi, th_lo, drift_tol)
    W, V, T, O = lay.zeros()

    def boundary(h, side, mass, tdh):
        pos = {k: j for j, k in enumerate(mass)}
        for k in (lay.dn[h] if side == "-" else lay.up[h]):
            V[lay.lam[(h, side, int(k))], lay.th[(h, side, pos[int(k)])]] = 1.0
        for j, k in enumerate(mass):
            if side == "-":
                su, sd = 1.0, (min(d[k], u[k]) / d[k] if d[k] > 0 else 1.0)
            else:
                su, sd = (min(u[k], d[k]) / u[k] if u[k] > 0 else 1.0), 1.0
            rates = su * op_u[k] + sd * op_d[k] + tdh[k]
            for k2 in range(4):
                if k2 == k or rates[k2] <= 0:
                    continue
                if k2 in pos:
                    O[lay.th[(h, side, j)], lay.th[(h, side, pos[k2])]] += rates[k2]
                else:
                    T[lay.th[(h, side, j)], lay.omg[(h, side, k2)]] += rates[k2]

    boundary(0, "-", lo_mass, tds[0])
    boundary(H - 1, "+", hi_mass, tds[-1])
    for h in range(H - 1):                                                  # transparent threshold
        for k in lay.up[h]:
            W[lay.lam[(h, "+", int(k))], lay.omg[(h + 1, "-", int(k))]] = 1.0
        for k in lay.dn[h + 1]:
            W[lay.lam[(h + 1, "-", int(k))], lay.omg[(h, "+", int(k))]] = 1.0
    return TRModel(ranges, th_hi, th_lo, W, V, T, O, drift_tol)
