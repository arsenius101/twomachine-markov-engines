# Large state spaces: accuracy and run time

S = Iu · Id is the number of joint states of the two machines.

## Accuracy against an exact reference

A small block is "unlumped": every machine state is split into identical copies, in a way that leaves the
small block exactly recoverable (strong lumpability: Kemeny & Snell, *Finite Markov Chains*, classical
reference, not rechecked; the construction used here is inference, see the script). The large block must give
the same P, n̄ and aggregated state probabilities. For the identical-machine block n̄ = N/2 is used.

25 blocks, 5 base blocks, S from 80 to 1 690. All with status `ok`.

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
| 1 600 | 74 s | 222 s |

Above S ≈ 200 the time grows roughly as S^2.8 to S^3, as expected from dense linear algebra.

```
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py lumped 1800   # about 4 min
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py random 1600   # about 50 min
```

## Limits

- The unlumped blocks are large but their answer has the structure of a small block; they test the linear
  algebra at size, not every difficulty a large irregular block could have.
- Nothing above S = 1 690. Memory use was not measured.
