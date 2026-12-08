# -*- coding: utf-8 -*-
"""
numerics.py - shared numerics of the two-machine engines (task T16).

conservation_vectors : the exact left null vectors of an interior matrix Lambda (one per closed class of the
                       interior chain), from the generator alone.
deflated_modes       : basis of the interior solution with every exact zero of Lambda deflated before the
                       ordered Schur form (generalises bbsolver.dichotomic_modes from one to k zeros).

Theory (docs/theory-tr.md, inference extended from split-merge-flowline docs/bbsolver-theory.md, P1):
Lambda = D^-1 (Q^T_PsiPsi + Q^T_PsiZ Omega), Omega = -(Q^T_ZZ)^-1 Q^T_ZPsi, D = diag(nu_Psi). For every y with
Q y = 0 (a harmonic function of the interior chain), u = nu_Psi * y_Psi satisfies u^T Lambda = 0: the proof of
P1 goes through with 1 replaced by y. The space {y : Q y = 0} has one dimension per closed communicating class;
a basis is given by the absorption probabilities into each closed class.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import schur, solve_sylvester
from scipy.sparse.csgraph import connected_components


def closed_class_harmonics(Q: np.ndarray, rel_tol: float = 0.0) -> np.ndarray:
    """Basis of {y : Q y = 0} for a generator Q (rows sum to zero): one column per closed class, equal to the
    probability of absorption into that class (1 on the class, 0 on the other closed classes, solved on the
    transient states). Rates <= rel_tol * max|Q| are treated as absent when building the graph."""
    Q = np.asarray(Q, float)
    n = Q.shape[0]
    off = Q - np.diag(np.diag(Q))
    adj = off > rel_tol * max(np.abs(Q).max(), np.finfo(float).tiny)
    ncomp, lab = connected_components(adj, directed=True, connection="strong")
    closed = []
    for c in range(ncomp):
        members = np.where(lab == c)[0]
        out = np.where(lab != c)[0]
        if not np.any(adj[np.ix_(members, out)]):
            closed.append(members)
    in_closed = np.zeros(n, bool)
    for m in closed:
        in_closed[m] = True
    trans = np.where(~in_closed)[0]
    Y = np.zeros((n, len(closed)))
    for j, m in enumerate(closed):
        Y[m, j] = 1.0
        if len(trans):
            Y[trans, j] = np.linalg.solve(Q[np.ix_(trans, trans)], -Q[np.ix_(trans, m)].sum(axis=1))
    return Y


def conservation_vectors(Q: np.ndarray, nu: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Exact left null vectors of Lambda (rows, k x |Psi|): u_c = nu_Psi * y_c,Psi for each closed class c.
    Classes whose vector vanishes on Psi (all their states have zero drift) are dropped: such a class makes
    Q_ZZ singular and is rejected by the caller."""
    Y = closed_class_harmonics(Q)
    U = (np.asarray(nu, float)[psi][:, None] * Y[psi]).T
    keep = np.linalg.norm(U, axis=1) > 0
    return U[keep]


def deflated_modes(Lam: np.ndarray, U: np.ndarray, w: float, tau_candidates=None):
    """f(x) = W1 e^{T11 (x - lo)} c1 + W2 e^{T22 (x - hi)} c2 on a range of width w, with the k exact zeros of
    Lam (left null vectors = rows of U) deflated before the ordered Schur form.

    Steps (k = 1: identical to bbsolver.dichotomic_modes, checked in tests/test_numerics.py):
    1. Gauss-Jordan with complete pivoting on U gives pivot columns P and G = U_P^-1 U (G[:, P] = I, |G| moderate).
       E = I + S_P A, A = G - S_P^T: the coordinates P become G f. E Lam E^-1 has rows P equal to 0 in exact
       arithmetic (U Lam = 0); they are set to zero, their size is returned (relative to |Lam|).
       E changes only rows P and subtracts bounded multiples of the columns P: a graded Lam stays graded.
    2. With the P coordinates last, E Lam E^-1 = [[L2, g], [0, 0_k]]; ordered Schur form of L2 only.
    3. In coordinates [L, R, 0] the matrix is [[TLL, TLR, qL], [0, TRR, qR], [0, 0, 0]]; Y = -TRR^-1 qR moves the
       k exact zeros into the decaying group: T11 = [[TLL, qL'], [0, 0_k]], T22 = TRR.

    Returns W1, W2, T11, T22, k_left, tau, eigenvalues, residual, k_zero.
    """
    Lam = np.asarray(Lam, float)
    n = Lam.shape[0]
    U = np.atleast_2d(np.asarray(U, float))
    kz = U.shape[0]
    cands = (np.linspace(0.25 / w, 2.0 / w, 50) if tau_candidates is None
             else np.atleast_1d(np.asarray(tau_candidates, dtype=float)))
    # 1. Gauss-Jordan with complete pivoting
    G = U.copy()
    P = []
    free_rows = list(range(kz))
    for _ in range(kz):
        cols = [c for c in range(n) if c not in P]
        sub = np.abs(G[np.ix_(free_rows, cols)])
        r_i, c_i = np.unravel_index(int(np.argmax(sub)), sub.shape)
        r, c = free_rows[r_i], cols[c_i]
        if G[r, c] == 0.0:
            raise ValueError("conservation vectors are linearly dependent")
        G[r] /= G[r, c]
        for r2 in range(kz):
            if r2 != r:
                G[r2] -= G[r2, c] * G[r]
        P.append(c)
        free_rows.remove(r)
    # reorder the rows of G so that row i has its pivot at column P[i]
    order = [int(np.argmax(np.abs(G[:, c]))) for c in P]
    G = G[order]
    P = np.array(P)
    A = G.copy()
    A[np.arange(kz), P] = 0.0                     # A = G - S_P^T
    Lr = Lam - Lam[:, P] @ A                      # Lam E^-1, E^-1 = I - S_P A
    rows_P = G @ Lam                              # rows P of E Lam (zero in exact arithmetic)
    residual = float(np.linalg.norm(rows_P - rows_P[:, P] @ A) /
                     max(np.linalg.norm(Lam), np.finfo(float).tiny))
    rest = np.array([c for c in range(n) if c not in set(P.tolist())], int)
    perm = np.r_[rest, P]
    Lp = Lr[np.ix_(perm, perm)]
    m = n - kz
    L2, g = Lp[:m, :m], Lp[:m, m:]
    ev2 = np.linalg.eigvals(L2) if m else np.zeros(0)
    ev = np.r_[ev2, np.zeros(kz)]
    tau = cands[int(np.argmax([np.min(np.abs(ev.real - t)) for t in cands]))]
    if m:
        T2, Q2, kl = schur(L2.astype(complex), output="complex", sort=lambda z: z.real <= tau)
    else:
        T2, Q2, kl = np.zeros((0, 0), complex), np.zeros((0, 0), complex), 0
    q = Q2.conj().T @ g
    TLL, TLR, TRR = T2[:kl, :kl], T2[:kl, kl:], T2[kl:, kl:]
    qL, qR = q[:kl], q[kl:]
    Y = np.linalg.solve(TRR, -qR) if TRR.shape[0] else np.zeros((0, kz), complex)
    qLp = qL + TLR @ Y
    k = kl + kz
    T11 = np.zeros((k, k), complex)
    T11[:kl, :kl], T11[:kl, kl:] = TLL, qLp
    T12 = np.zeros((k, n - k), complex)
    T12[:kl] = TLR
    T22 = TRR
    Pm = np.eye(n)[:, perm]
    Einv = np.eye(n)
    Einv[P, :] -= A                               # I - S_P A
    Gb = (Einv @ Pm).astype(complex) @ np.block([[Q2, np.zeros((m, kz))], [np.zeros((kz, m)), np.eye(kz)]])
    GL, GR, G0 = Gb[:, :kl], Gb[:, kl:m], Gb[:, m:]
    B1 = np.hstack([GL, G0 + GR @ Y])
    X = solve_sylvester(T11, -T22, -T12) if k < n else np.zeros((k, 0), dtype=complex)
    return B1, B1 @ X + GR, T11, T22, k, tau, ev, residual, kz
