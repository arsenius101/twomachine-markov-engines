# How large an error can the comparison with the simulator detect?

`../des_and_paper` finds bbsolver inside the 95 % interval of a 5-run simulation. That says little unless one
knows how large an error such an interval would catch.

## Method

- Simulator: pyDEScont, in [decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines)
  (`des/`, driven by `des_adapter.py`; commit `9278517` for the results here).
- The 11 distinct blocks of `../des_and_paper`, 100 independent runs each (10⁶ time units, warm-up 10⁵).
- Smallest detectable error: the displacement that a 95 % Student-t interval flags with probability 80 %
  (noncentral t), with the run-to-run standard deviation estimated from the 100 runs.
- Checked without the normal assumption by resampling groups of 5 runs.

```
python validation/bbsolver/des_power/run_des_power.py --des PATH_TO_decomposition-flowlines   # about 1 h, 2 cores
python validation/bbsolver/des_power/summarize_des_power.py                                   # seconds
```

## Results

Smallest error detected with probability 80 % (one block, one quantity):

| quantity | 5 runs: median (range) | 100 runs: median (range) |
|---|---|---|
| P, % of P | 0.22 (0.18 – 1.00) | 0.037 (0.031 – 0.17) |
| n̄, % of N | 0.64 (0.38 – 1.19) | 0.11 (0.065 – 0.20) |

Comparison of bbsolver with the mean of the 100 runs (22 comparisons):

- largest difference: 0.042 % on P, 0.12 % of N on n̄;
- largest |t| = 1.88; the 5 % limit for 22 comparisons (Bonferroni) is 3.13: no difference is significant;
- 5-run intervals contain the bbsolver value in 95.7 % of the groups (expected 95 %);
- resampled groups flag a displacement equal to the 5-run detectable error in 82.5 % of the cases on average
  (expected 80 %).

The single estimate outside its interval in `../des_and_paper` (Fig. 12, scv_u = 0.2, n̄) is not confirmed with
100 runs (t = −1.65).

## Limits

- A systematic error below the values above would not be seen; the deterministic oracle (`../fd_oracle`) covers
  that range.
- n̄ is not normally distributed across runs in 3 of the 11 blocks (skewed, Shapiro-Wilk p < 0.01); the
  resampling check does not rely on normality.
- The numbers hold for these blocks and this run length. Longer failure and repair times need longer runs.
