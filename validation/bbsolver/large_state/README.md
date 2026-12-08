# Large state spaces: accuracy and run time

S = Iu · Id is the number of joint states of the two machines.

## Accuracy against an exact reference

A small block is "unlumped": every machine state is split into identical copies, in a way that leaves the
small block exactly recoverable (strong lumpability: Kemeny & Snell, *Finite Markov Chains*, classical
reference, not rechecked; the construction used here is inference, see the script). The large block must give
the same P, n̄ and aggregated state probabilities. For the identical-machine block n̄ = N/2 is used.

25 blocks, 5 base blocks, S from 80 to 1690. All with status `ok`.

| quantity | largest difference |
|---|---|
| P | 8·10⁻¹⁵ |
| n̄ / N | 2.4·10⁻¹² |
| state probabilities of each machine | 3·10⁻¹⁴ |

## Run time and self-consistency on random blocks

49 random blocks (families: rates over 2 decades with partial speeds; rates over 6 decades; Erlang), N = 100.
All with status `ok`; largest flow gap 9·10⁻¹³, mass error 3·10⁻¹³; swapping the two machines gives the same
P within 7·10⁻¹³ and n̄ → N − n̄ within 8·10⁻¹³ · N.

One solve, one BLAS thread, Intel Xeon 2.10 GHz, NumPy 2.5.3, SciPy 1.18.1:

| S | median | slowest |
|---|---|---|
| 16 | 3 ms | 4 ms |
| 36 | 8 ms | 11 ms |
| 100 | 0.05 s | 0.12 s |
| 196 | 0.26 s | 0.55 s |
| 400 | 1.5 s | 3.0 s |
| 784 | 9 s | 38 s |
| 1600 | 74 s | 222 s |

Above S ≈ 200 the median time grows as about S^2.5 to S^3, the exponent rising with S (dense linear algebra gives S^3). These random blocks
have different speeds in most joint states; see the next section.

## What drives the run time

Jumps (which state can follow which) and processing rates were changed one at a time, N = 100
(`run_structure.py`, `results/structure.csv`). "Moving states": joint states with different processing rates.
The others (set Z of Tan & Gershwin) are eliminated algebraically before the differential part.

| S | jumps | speeds | moving states | time |
|---|---|---|---|---|
| 400 | random | many | 287 | 0.98 s |
| 400 | random | one producing state | 39 | 0.04 s |
| 400 | failure modes | many | 287 | 0.76 s |
| 400 | failure modes | one producing state | 39 | 0.04 s |
| 1600 | random | many | 1262 | 69 s |
| 1600 | random | one producing state | 79 | 0.79 s |
| 1600 | failure modes | many | 1262 | 64 s |
| 1600 | failure modes | one producing state | 79 | 0.98 s |

The number of moving states sets the time; the sparsity of the jumps hardly matters.

## Against the simulator

`compare_des.py`, `results/compare_des.csv`. One core; simulator: 5 runs of 10⁶ time units; joint states
visited: one further run. "failure modes": one producing state, N = 20; "random": family `moderate`, N = 100.

| block | S | bbsolver | simulator | CI 95 % on P | joint states visited | rel. error of upstream state probabilities, median / worst |
|---|---|---|---|---|---|---|
| failure modes | 100 | 0.04 s | 15 s | ± 0.11 % | 70 | 1.4 % / 8 % |
| failure modes | 400 | 0.04 s | 15 s | ± 0.24 % | 241 | 2.6 % / 12 % |
| failure modes | 1600 | 0.86 s | 15 s | ± 0.30 % | 458 | 3.7 % / 31 % |
| random | 100 | 0.04 s | 125 s | ± 0.27 % | 100 | 0.3 % / 1.0 % |
| random | 400 | 0.97 s | 88 s | ± 0.82 % | 400 | 0.4 % / 1.4 % |
| random | 1600 | 74 s | 177 s | ± 0.38 % | 1600 | 0.8 % / 2.2 % |

One block per row: the figures show orders of magnitude, not a law.

```
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py lumped 1800   # about 4 min
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py random 1600   # about 50 min
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_structure.py                  # about 5 min
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/compare_des.py --des PATH_TO_decomposition-flowlines   # about 15 min
```

## Limits

- The unlumped blocks are large but their answer has the structure of a small block; they test the linear
  algebra at size, not every difficulty a large irregular block could have.
- Nothing above S = 1690. Memory use was not measured.
