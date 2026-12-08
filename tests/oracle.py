# -*- coding: utf-8 -*-
"""
Independent test oracle for the two-machine / one-buffer block.

Event-driven simulation of the continuous-flow model of Tan & Gershwin
(ORC-381-07, Sec. 3), written without any reference to the analytical solver.
It is a validation tool for BBsolver tests, NOT the DES of the decomposition project (pyDEScont).

Model simulated:
- Mu and Md are continuous-time Markov chains with processing rates mu_u[i], mu_d[j];
- the buffer level moves with slope mu_u[i] - mu_d[j] and is clamped to [0, N];
- when the buffer is empty and mu_u[i] < mu_d[j], Md produces at mu_u[i]
  (partial/complete starvation); when it is full and mu_u[i] > mu_d[j], Mu produces
  at mu_d[j] (partial/complete blocking);
- operation dependent transitions: while slowed by a factor f the machine's
  transition rates are multiplied by f (CG eq. 1); f = 0 freezes the machine.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np


@dataclass
class OracleResult:
    th_up: float
    th_down: float
    nbar: float
    p_empty: float
    p_full: float
    pi_u: np.ndarray
    pi_d: np.ndarray
    p0: np.ndarray
    pN: np.ndarray


def _offdiag(lam):
    lam = np.asarray(lam, float)
    return [[(float(lam[i, k]), k) for k in range(lam.shape[0]) if k != i and lam[i, k] > 0]
            for i in range(lam.shape[0])]


def simulate(mu_u, lam_u, mu_d, lam_d, N, n_events=300_000, seed=0, warmup_events=5_000,
             operation_dependent=True) -> OracleResult:
    rng = random.Random(seed)
    mu_u = [float(v) for v in mu_u]
    mu_d = [float(v) for v in mu_d]
    ru, rd = _offdiag(lam_u), _offdiag(lam_d)
    tot_u = [sum(r for r, _ in row) for row in ru]
    tot_d = [sum(r for r, _ in row) for row in rd]
    Iu, Id = len(mu_u), len(mu_d)
    N = float(N)

    i = int(np.argmax(mu_u)); j = int(np.argmax(mu_d)); x = 0.0
    T = prod_u = prod_d = lvl = 0.0
    p0 = np.zeros((Iu, Id)); pN = np.zeros((Iu, Id)); pj = np.zeros((Iu, Id))
    t0 = tN = 0.0

    for ev in range(n_events + warmup_events):
        mui, mdj = mu_u[i], mu_d[j]
        d = mui - mdj
        at_empty = x <= 0.0 and d < 0.0
        at_full = x >= N and d > 0.0
        su = (mdj / mui) if (at_full and operation_dependent) else 1.0
        sd = (mui / mdj) if (at_empty and operation_dependent) else 1.0
        R = su * tot_u[i] + sd * tot_d[j]
        tau = -math.log(1.0 - rng.random()) / R
        if d > 0.0 and x < N:
            tb = (N - x) / d
        elif d < 0.0 and x > 0.0:
            tb = x / (-d)
        else:
            tb = math.inf
        dt = min(tau, tb)
        moving = tb != math.inf
        x_new = (N if d > 0 else 0.0) if (tb <= tau) else (x + d * dt if moving else x)

        if ev >= warmup_events:
            T += dt
            prod_u += (mdj if at_full else mui) * dt
            prod_d += (mui if at_empty else mdj) * dt
            lvl += 0.5 * (x + x_new) * dt
            if x <= 0.0 and x_new <= 0.0 and d <= 0.0:
                p0[i, j] += dt; t0 += dt
            elif x >= N and x_new >= N and d >= 0.0:
                pN[i, j] += dt; tN += dt
            pj[i, j] += dt

        x = x_new
        if tau < tb:                                    # a machine transition occurs
            u = rng.random() * R
            a = su * tot_u[i]
            if u < a:
                row, scale, which = ru[i], su, "u"
                u_in = u
            else:
                row, scale, which = rd[j], sd, "d"
                u_in = u - a
            acc = 0.0
            new = row[-1][1]
            for rate, k in row:
                acc += rate * scale
                if u_in < acc:
                    new = k
                    break
            if which == "u":
                i = new
            else:
                j = new

    return OracleResult(prod_u / T, prod_d / T, lvl / T, t0 / T, tN / T,
                        pj.sum(1) / T, pj.sum(0) / T, p0 / T, pN / T)


def replicate(mu_u, lam_u, mu_d, lam_d, N, n_reps=6, **kw):
    """Run independent replications; return dict of (mean, standard error) per scalar,
    and mean arrays for the vectors."""
    runs = [simulate(mu_u, lam_u, mu_d, lam_d, N, seed=1000 + r, **kw) for r in range(n_reps)]

    def ms(vals):
        v = np.asarray(vals, float)
        return float(v.mean(0)), float(v.std(0, ddof=1) / math.sqrt(len(v)))

    out = {k: ms([getattr(r, k) for r in runs]) for k in
           ("th_up", "th_down", "nbar", "p_empty", "p_full")}
    for k in ("pi_u", "pi_d", "p0", "pN"):
        arr = np.array([getattr(r, k) for r in runs])
        out[k] = (arr.mean(0), arr.std(0, ddof=1) / math.sqrt(len(runs)))
    return out
