"""Baseline: the two engines import and agree on a plain TG block (TR as a one-range model)."""
import warnings

import numpy as np

from tm_markov_engines.bbsolver import solve_block
from families import make
from tm_markov_engines import trsolver as tr


def test_tr_one_range_equals_bbsolver_on_regular_blocks():
    for fam, seed in (("dense", 3), ("erlang", 2), ("zheavy", 5)):
        b = make(fam, seed)
        a = (b["mu_u"], b["lam_u"], b["mu_d"], b["lam_d"], b["N"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = tr.solve_tr(tr.tg_model(*a), warn=False)
        r = solve_block(*a, warn=False)
        assert abs(s.PR - r.PR) < 1e-8, (fam, seed, s.PR, r.PR)
        assert abs(s.nbar - r.nbar) / b["N"] < 1e-7
