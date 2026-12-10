"""The closures of trsolver compared on exact references (docs/trsolver-numerics.md, Sec. 3).

Sets: identical machines with 0, 1, 2 transparent thresholds (nbar = N/2 exactly); shared repairman (TR Sec. 3.2,
three parameter sets, t = 0..100 step 5) against the legacy solver; balance 221 / 349 against the values of a
deterministic discretised-level oracle; the 6 requalified blocks and 5 families x 40 blocks (with and without a threshold)
against bbsolver. Prints, per closure, the worst deviation and the number of refused models.
Usage: python validation/closure_comparison.py
"""
import sys, warnings, numpy as np
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'validation', 'bbsolver', 'stress')]
warnings.simplefilter('ignore')
from tm_markov_engines import trsolver as tr
from families import make
from tm_markov_engines.bbsolver import solve_block
res = {c: {} for c in ("null_mass", "lstsq", "app1_eq", "null")}
def run(c,model):
    try: return tr.solve_tr(model,warn=False,closure=c)
    except Exception as e: return None
for c in res:
    w=0; fails=0
    for i in (373,48,247,399,4,120,300):
        b=make('identical',i); a=(b['mu_u'],b['lam_u'],b['mu_d'],b['lam_d'],b['N'])
        for th in [(),(b['N']/3,),(b['N']/5,b['N']/2)]:
            s=run(c,tr.tg_model(*a,thresholds=th))
            if s is None: fails+=1
            else: w=max(w,abs(s.nbar/b['N']-.5))
    res[c]['identical nbar']=(w,fails)
    w=0; fails=0
    for par in ((0.05,0.1,1,0.05,0.1,1),(0.025,0.05,1,0.05,0.1,1),(0.05,0.1,0.9,0.05,0.1,1)):
        for t in range(0,101,5):
            s=run(c,tr.shared_repairman_model(100,t,*par)); l=tr.solve_tr(tr.shared_repairman_model(100,t,*par,drift_tol=1e-6),legacy_basis=True,warn=False)
            if s is None: fails+=1
            else: w=max(w,abs(s.PR-l.PR))
    res[c]['repairman vs legacy']=(w,fails)
    w=0; fails=0
    for i,P in ((221,0.6100594064762549),(349,1.3313479636843562)):
        b=make('balance',i); a=(b['mu_u'],b['lam_u'],b['mu_d'],b['lam_d'],b['N'])
        for th in [(),(b['N']/2,)]:
            s=run(c,tr.tg_model(*a,thresholds=th))
            if s is None: fails+=1
            else: w=max(w,abs(s.PR-P))
    res[c]['balance oracle dP']=(w,fails)
    w=0; fails=0
    for i in (229,1323,1333,1560,1619,1911):
        b=make('balance',i); a=(b['mu_u'],b['lam_u'],b['mu_d'],b['lam_d'],b['N'])
        r=solve_block(*a,warn=False)
        s=run(c,tr.tg_model(*a))
        if s is None: fails+=1
        else: w=max(w,abs(s.PR-r.PR))
    res[c]['requalified vs bbsolver']=(w,fails)
    w=0; fails=0
    for fam in ['dense','erlang','zheavy','balance','identical']:
        for i in range(40):
            b=make(fam,i); a=(b['mu_u'],b['lam_u'],b['mu_d'],b['lam_d'],b['N'])
            try: r=solve_block(*a,warn=False)
            except Exception: continue
            for th in [(),(b['N']/2,)]:
                s=run(c,tr.tg_model(*a,thresholds=th))
                if s is None: fails+=1
                else: w=max(w,abs(s.PR-r.PR),abs(s.nbar-r.nbar)/b['N'])
    res[c]['families vs bbsolver (+thr)']=(w,fails)
for c,d in res.items():
    print(c); [print(f"   {k:30s} max {v[0]:.1e}  refused {v[1]}") for k,v in d.items()]
