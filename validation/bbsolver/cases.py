"""Two-machine validation blocks of bbsolver.

Each suite maps case name -> (mu_u, lam_u, mu_d, lam_d, N).
TG = Tan & Gershwin, ORC-381-07 (2007), published as IJPE 120 (2009) 327-339.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from tm_markov_engines.markovgen import generator_from_rates


# --- TG building blocks ---------------------------------------------------------------------
def tg_case(mu_u, mu_d=1.0):
    """TG Sec. 5-6 example (eqs. 49-50); same fixture as tests/test_bbsolver.tg_case."""
    p, g, h, r, rQ = 0.005, 0.01, 0.20, 0.15, 0.15
    Ru = np.array([[0, g, p, 0, 0], [0, 0, 0, p, h], [r, 0, 0, 0, 0], [0, r, 0, 0, 0], [rQ, 0, 0, 0, 0]])
    Rd = np.array([[0, 0.015], [0.15, 0]])
    return (np.array([mu_u, mu_u, 0, 0, 0.]), generator_from_rates(Ru),
            np.array([mu_d, 0.]), generator_from_rates(Rd))


def erlang(kf, MTTF, kr, MTTR, mu):
    """TG Sec. 6.3: kf up phases (rate kf/MTTF each), kr down phases (rate kr/MTTR each)."""
    S = kf + kr
    R = np.zeros((S, S))
    for i in range(S):
        R[i, (i + 1) % S] = kf / MTTF if i < kf else kr / MTTR
    return np.array([mu] * kf + [0.0] * kr), generator_from_rates(R)


def series(mus, ps, rs):
    """TG Sec. 6.4, eqs. 66-67: m machines in series as one machine (state 0 all up, k = machine k down)."""
    m = len(mus)
    mu_s = min(mus)
    R = np.zeros((m + 1, m + 1))
    for k in range(m):
        R[0, k + 1] = ps[k] * mu_s / mus[k]
        R[k + 1, 0] = rs[k]
    return np.array([mu_s] + [0.0] * m), generator_from_rates(R)


def block(mu_u, lu, mu_d, ld, N, name):
    """Two-machine block as a tuple (mu_u, lam_u, mu_d, lam_d, N); `name` is kept for readability."""
    return (np.asarray(mu_u, float), np.asarray(lu, float), np.asarray(mu_d, float), np.asarray(ld, float), float(N))


SCV = [1.0, 0.5, 1 / 3, 0.25, 0.2]


def suite_tg_example():
    return {f"tg_example_mu_u_{mu}": block(*tg_case(mu), 17, f"TG example mu_u={mu}")
            for mu in (0.9, 1.0, 1.2)}


def suite_tg_figures():
    out = {}
    for fig, which in ((12, "failure"), (13, "repair")):
        for a, su in enumerate(SCV):
            for b, sd in enumerate(SCV):
                ku, kd = round(1 / su), round(1 / sd)
                if which == "failure":
                    u, d = erlang(ku, 200, 1, 6.67, 1.0), erlang(kd, 100, 1, 10, 1.0)
                else:
                    u, d = erlang(1, 200, ku, 6.67, 1.0), erlang(1, 100, kd, 10, 1.0)
                out[f"fig{fig}_ku{ku}_kd{kd}"] = block(*u, *d, 10, f"TG Fig.{fig} {which} k_u={ku} k_d={kd}")
    for fig, mus in ((15, [1.0] * 10), (16, [1.0] * 8 + [4.0] * 2)):
        for k in range(1, 10):
            u = series(mus[:k], [0.01] * k, [0.9] * k)
            d = series(mus[k:], [0.01] * (10 - k), [0.9] * (10 - k))
            out[f"fig{fig}_k{k}"] = block(*u, *d, 1, f"TG Fig.{fig} buffer after machine {k}")
    p, g, h, r, rQ, pp, rp = 0.005, 0.01, 0.20, 0.15, 0.15, 0.015, 0.15
    Lu = np.zeros((5, 5))
    Lu[0, 1] = g; Lu[0, 2] = p; Lu[1, 3] = p; Lu[1, 4] = h; Lu[2, 0] = r; Lu[3, 1] = r; Lu[4, 0] = rQ
    for N in (1, 5, 10, 20):
        out[f"fig6_N{N}"] = block(np.array([1, 1, 0, 0, 0.]), generator_from_rates(Lu),
                                  np.array([1, 0.]), generator_from_rates(np.array([[0, pp], [rp, 0]])),
                                  N, f"TG Fig.6 N={N}")
    return out


def suite_tg_figures_des():
    """Fig. 12 corner cases also simulated (direction of E[X] vs scv)."""
    f = suite_tg_figures()
    return {k: f[k] for k in ("fig12_ku1_kd1", "fig12_ku5_kd1", "fig12_ku1_kd5")}


def suite_multistate():
    """Random multistate blocks with partial rates and Z states (seed 42)."""
    rng = np.random.default_rng(42)
    out = {}
    for t in range(3):
        Iu, Id = 5, 4
        mu_u = np.array([1.3, 1.0, 0.9, 0.0, 0.0]); mu_d = np.array([1.2, 1.0, 0.6, 0.0])
        Ru = rng.uniform(0.005, 0.08, (Iu, Iu)) * (rng.random((Iu, Iu)) < 0.6)
        Ru[np.arange(Iu), (np.arange(Iu) + 1) % Iu] += 0.02
        Rd = rng.uniform(0.005, 0.08, (Id, Id)) * (rng.random((Id, Id)) < 0.6)
        Rd[np.arange(Id), (np.arange(Id) + 1) % Id] += 0.02
        out[f"multistate_{t}"] = block(mu_u, generator_from_rates(Ru), mu_d, generator_from_rates(Rd),
                                       6, f"random multistate block {t}")
    return out


def suite_unit_test_blocks():
    """Blocks of tests/test_bbsolver.py (CASES), checked there against the event-driven oracle."""
    def b(mu_u, ru, mu_d, rd, N, name):
        return block(np.array(mu_u, float), generator_from_rates(np.array(ru, float)),
                     np.array(mu_d, float), generator_from_rates(np.array(rd, float)), N, name)
    out = {f"tg_mu{mu}": block(*tg_case(mu), 17, f"test_bbsolver tg_mu{mu}") for mu in (1.2, 0.9)}
    out["tg_balanced_Z"] = block(*tg_case(1.0), 17, "test_bbsolver tg_balanced_Z")
    out["two_state_Z"] = b([1, 0], [[0, .01], [.1, 0]], [1, 0], [[0, .015], [.15, 0]], 10, "test_bbsolver two_state_Z")
    out["three_state_partial"] = b([1.2, 0.6, 0], [[0, .05, .02], [.1, 0, .03], [.2, .1, 0]],
                                   [1.0, 0.5, 0], [[0, .04, .03], [.15, 0, .02], [.1, .25, 0]], 8,
                                   "test_bbsolver three_state_partial")
    return out
