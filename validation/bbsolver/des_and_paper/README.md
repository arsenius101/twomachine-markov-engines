# bbsolver against a discrete-event simulation and against the TG paper

bbsolver (Tan & Gershwin, ORC-381-07, published as IJPE 120 (2009) 327–339) is compared with:

- a discrete-event simulation (DES) of the same continuous-flow two-machine system, on 14 blocks: the TG
  example of Sec. 5–6 (N = 17, μu = 0.9 / 1.0 / 1.2), three corners of TG Fig. 12, three random multistate
  blocks with Z states and partial rates, and the blocks of `tests/test_bbsolver.py`;
- the figures of the TG paper (72 blocks: Figs. 6, 12, 13, 15, 16). The paper has no tables; paper values are
  read from contour labels, axes and text.

The DES is pyDEScont, kept in
[decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines) (`des/`); it is not part of this
repository. Protocol: 5 runs × 10⁶ time units, warm-up 10⁵, seed 1010,
95 % Student-t half-widths. Its estimates are stored in `results/des_*.json`.

Reproduce the bbsolver side (seconds):

```
python validation/bbsolver/des_and_paper/run_bbsolver_vs_des.py
```

Repeat the simulation itself (about 4 minutes on 2 cores; on commit `9278517` of the simulator repository all 14
cases come out with zero difference, `results/des_rerun.csv`):

```
python validation/bbsolver/des_and_paper/rerun_des.py --des PATH_TO_decomposition-flowlines
```

How small an error this comparison can detect: `../des_power`.

Block definitions: `../cases.py`. Results: `results/*.csv` (one row per block; `P_in_CI`, `E_X_in_CI` say
whether the bbsolver value lies inside the DES confidence interval).

## Results

| block | P bbsolver | P DES ± CI | E[X] bbsolver | E[X] DES ± CI |
|---|---|---|---|---|
| TG example mu_u = 0.9 | 0.81075 | 0.81063 ± 0.00058 | 3.404 | 3.366 ± 0.066 |
| TG example mu_u = 1.0 (Z states) | 0.87790 | 0.87833 ± 0.00054 | 8.636 | 8.662 ± 0.235 |
| TG example mu_u = 1.2 | 0.90114 | 0.90067 ± 0.00166 | 14.936 | 14.918 ± 0.039 |
| Fig. 12 scv_u = 1, scv_d = 1 | 0.89837 | 0.89848 ± 0.00235 | 7.286 | 7.274 ± 0.067 |
| Fig. 12 scv_u = 0.2, scv_d = 1 | 0.90033 | 0.90037 ± 0.00198 | 7.014 | 7.045 ± 0.026 (outside) |
| Fig. 12 scv_u = 1, scv_d = 0.2 | 0.89961 | 0.89925 ± 0.00072 | 7.828 | 7.871 ± 0.071 |
| multistate 0 (5 x 4 states, N = 6) | 0.33562 | 0.33541 ± 0.00209 | 2.360 | 2.371 ± 0.025 |
| multistate 1 | 0.69967 | 0.69866 ± 0.00142 | 1.587 | 1.595 ± 0.030 |
| multistate 2 | 0.60269 | 0.60214 ± 0.00204 | 1.752 | 1.752 ± 0.024 |
| two-state, equal rates (Z) | 0.86189 | 0.86263 ± 0.00216 | 5.519 | 5.544 ± 0.042 |
| three-state, partial rates | 0.77386 | 0.77367 ± 0.00079 | 5.911 | 5.897 ± 0.045 |

The table lists the 11 distinct blocks. The three TG example blocks are run twice, which gives the 14 cases and
28 estimates counted below.

TG paper figures (no tables in ORC-381-07; values read from contour labels, axes and text):

| figure | bbsolver | paper |
|---|---|---|
| Fig. 12 (failure scv) | P 0.8984..0.9018, E[X] 7.01..7.83 | P contours 0.899..0.9015, E[X] 7.0..7.8 |
| Fig. 13 (repair scv) | P 0.8984..0.9023, E[X] 6.87..7.72 | P contours 0.899..0.9025, E[X] 6.9..7.7 |
| Fig. 15 (10 equal machines) | best k = 5, P 0.905..0.915, symmetric | best between machines 5 and 6, axis 0.90..0.92 |
| Fig. 16 (machines 9, 10 faster) | best k = 4, P 0.915..0.927 | text: between 5 and 6; axis 0.91..0.93 |
| Fig. 6 (Z states, N = 1..20) | P 0.841..0.881, E[X] 0.50..10.18 | axes P 0.84..0.90, E[X] 0..12 |

Notes:
- Fig. 12, trend of E[X]: bbsolver gives E[X] decreasing when scv_u decreases and increasing
  when scv_d decreases. The DES (three Fig. 12 corners) confirms both directions (7.274 -> 7.045 and
  7.274 -> 7.871). The paper's sentence, as read, says the opposite for the upstream machine.
  *Inference*: label or axis swap in the paper, or in my reading; not a solver error.
- Fig. 16, best position: bbsolver gives k = 4 (0.9265) vs k = 5 (0.9261). With k = 4 the
  failure rates of the two composite machines are balanced (0.040 vs 0.045; with k = 5:
  0.050 vs 0.035). *Inference*: the sentence of the paper is the one of Fig. 15.

**Conclusion.** bbsolver reproduces the DES on two-machine blocks, including the kinds of blocks a decomposition
produces (many states, partial rates, Z states): 27 of 28 estimates inside the 95 % interval, the remaining one at
0.3 % of N. The deterministic oracle (`../fd_oracle`) then measures the error far below the DES resolution.
