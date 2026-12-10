# bbsolver: how it was tested, and what the results mean

A manual for readers who are not specialists in numerical analysis. Status: 8 December 2026.

**Where the evidence lives.** Each study has its scripts, stored results and technical README under
[`validation/bbsolver`](../validation/bbsolver/README.md); the automated tests are in `tests/`. The simulator used in
Section 4.4 is pyDEScont, kept in [decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines);
its estimates are also stored here with the results.

---

## 0. The answer in one page

bbsolver is a calculator for the smallest piece of a production line: **machine, buffer, machine**. It predicts how
much the pair produces and how full the buffer is, without simulating.

| Question a user may ask | Short answer | Section |
|---|---|---|
| Does it solve the equations correctly? | Yes, to about 10⁻¹⁰ on the production rate for the blocks checked against an independent exact-type reference | 4.5 |
| Do the equations describe the machine–buffer–machine system? | It agrees with simulation within statistical noise | 4.4 |
| Does it survive extreme inputs? | 12 326 stress blocks solved, none refused; where it could be checked, the error on P never exceeded 5·10⁻⁸ | 4.7 |
| Is the extra numerical machinery needed? | Yes: remove any main ingredient and some blocks fail, sometimes without any alarm | 4.6, 4.9 |
| Does it work with very large machines? | Yes. "Large" means many conditions per machine: tested up to 1690 joint states (conditions of the first machine × conditions of the second, e.g. 40 × 40 = 1600). One solve at that size takes from about 1 s to a few minutes, depending on the block | 4.11 |

---

## 1. What bbsolver computes

Material flows like a liquid. The first machine pours into a tank (the buffer, of size N); the second drains it.
Each machine switches at random between conditions (working, slowed, broken, under repair), each with its own speed.

- The tank cannot overflow: when it is full the first machine is **blocked**.
- The tank cannot go negative: when it is empty the second machine is **starved**.

| Symbol | Name | Plain meaning |
|---|---|---|
| P | production rate | average amount produced per unit of time |
| n̄ | mean buffer level | how full the tank is on average |
| p₀, p_N | empty / full probability | fraction of time the tank is empty / full |
| N | buffer size | capacity of the tank |
| ΔP | error on P | difference from a reference value |

The model is that of Tan and Gershwin [1], called **TG** below.

---

## 2. Why so much testing

### 2.1 Two different questions

The literature on computer models separates two questions [2, 3]:

- **Verification:** did we solve the equations correctly? This is a question about mathematics and code.
- **Validation:** are those equations a good enough picture of the system, for the use we have in mind?

A solver can pass one and fail the other. The tests below are labelled accordingly.

### 2.2 The problem of knowing the right answer

To test a program one needs something that says what the right output is: a *test oracle*. For most inputs of
bbsolver nobody knows the answer in advance. This is the classical **oracle problem** of software testing [4]. The
usual ways around it are all used here:

| Way around it | Idea | Used in |
|---|---|---|
| special cases solvable by hand | compare with pencil and paper | 4.1 |
| relations that must always hold | no need to know the answer, only how answers relate [5] | 4.2 |
| published examples | compare with other authors | 4.3 |
| an independent program | two routes should reach the same number | 4.4, 4.5 |

### 2.3 Why the mathematics is delicate

The textbook solution contains a matrix exponential, e^{ΛN}. Computing matrix exponentials reliably is a well-known
difficulty [6]. Here exponentials can reach astronomically large values and, with identical machines, two ingredients
of the solution become indistinguishable. The companion note
[`dichotomic-form-lecture.md`](dichotomic-form-lecture.md) shows both problems with small examples. This is why
agreement on a few comfortable cases would say little.

### 2.4 What the literature does and does not justify

The references explain **which kinds of test** are meaningful. They do **not** prescribe our list of cases, the number
of blocks, the ranges of rates or the tolerances. Those are choices of this project, made to hit the known weak points.

---

## 3. The ladder of evidence

Each step answers a question that the previous one leaves open.

| Step | Question | Kind |
|---|---|---|
| 4.1 Hand-solvable case | Is it right where anyone can check? | verification |
| 4.2 Identities | Does it respect laws that must hold? | verification |
| 4.3 Published examples | Does it match the source paper? | verification / model |
| 4.4 Simulation | Does it match a simulated system? | validation of the model equations |
| 4.5 Deterministic reference | How many digits are right? | verification |
| 4.6 Textbook formulas as written | Was a new numerical method needed? | motivation |
| 4.7 Random stress | Does it hold on cases nobody hand-picked? | robustness |
| 4.8 Two tuning choices | Do arbitrary-looking settings matter? | sensitivity |
| 4.9 Removing ingredients | Is each part necessary? | design justification |
| 4.10 Theory and failure policy | Why does it work, and what if it does not? | explanation / safety |
| 4.11 Size and speed | What happens with large machines? | robustness / cost |

---

## 4. The tests

### 4.1 A case you can solve by hand

The second machine always works at speed 1. The first alternates between speed 2 and 0 (failure rate α, repair rate
β, failures independent of the buffer). Pencil and paper give:

| Case | By hand | bbsolver |
|---|---|---|
| α = 1, β = 3, N = 100 | p_N = 0.5, n̄ = 99.75 | 0.500000000000, 99.750000000000 |
| α = β = 1, N = 10 | p₀ = p_N = 1/22, n̄ = 5 | 0.04545454545…, 5.000000000000 |

```python
from tm_markov_engines import solve_block
s = solve_block([2, 0], [[0, 1], [3, 0]], [1], [[0]], 100, operation_dependent=False)
print(s.nbar, s.p_full)
```

*Meaning.* The first case is a tank that is nearly always full; the second is perfectly balanced, the situation where
the textbook formula breaks down. Run on 8 December 2026; this check is not part of the automated tests.

### 4.2 Laws that must hold

*Rationale.* One need not know P to know that some relations must be true [5].

| Law | In words | How it was tested | Result |
|---|---|---|---|
| conservation of flow | what goes in comes out | 5 reference blocks | difference < 10⁻¹² |
| probabilities | add up to 1, none negative | 5 reference blocks | within 10⁻¹² |
| physics of the boundaries | the tank cannot be empty while it is filling | 5 reference blocks | exact |
| reversal | swap the machines and read the tank upside down: same P | 40 random blocks | within 10⁻⁹ |
| independent failures | if failures ignore the buffer, each machine behaves as if alone | 20 random blocks | within 10⁻¹² |
| huge buffer | P tends to the capacity of the slower machine | N = 500 and 2000 | within 10⁻¹⁰ |
| bigger buffer | never hurts production | N = 1 to 50 | strictly increasing |
| crossing the balance point | no jump when the two speeds become equal | 18 speeds around balance | smooth |

Reversal is a classical property of production lines, proved by Muth [7] for lines of discrete parts. For the present
model we did not take it from a proof: we use it as an expected symmetry and check it numerically.

*Meaning.* A solver with a sign error or a swapped index would almost surely break one of these.
*Limit.* A program can respect all the laws and still give wrong numbers.

### 4.3 The examples of the source paper

*Rationale.* TG is the model being implemented, so its own examples are the natural first target.

- **TG example (Sec. 5), N = 17, upstream speed 0.9 / 1.0 / 1.2.** The three values cover the three regimes: first
  machine slower, balanced, faster. The balanced one creates states in which the level does not move.
  P = 0.8107, 0.8779, 0.9011. These values are frozen in the tests so that later changes cannot alter them unnoticed.
- **TG figures 6, 12, 13, 15, 16.** The paper gives plots, not tables, so values were read from labels and axes. The
  ranges are consistent.

Two sentences of the paper, as we read them, do not match:

- Fig. 12: the direction of the trend of the mean level for the upstream machine. Simulation agrees with bbsolver.
- Fig. 16: the best buffer position (4 for bbsolver, 5 in the text), with P = 0.9265 against 0.9261.

Our explanations (a swapped label, a sentence carried over from Fig. 15) are **inference**.

*Limit.* Reading values from plots gives two or three digits at most.

### 4.4 Comparison with simulation

*Rationale.* A simulator follows the system event by event and uses none of the solver's equations. It is the usual
way to check an analytical model [3]. Its answers are statistical, so each comes with a **confidence interval** (CI):
a band that reflects the noise of a finite run.

**Protocol.** The project simulator pyDEScont
([decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines), folder `des/`), 5 independent
runs of 10⁶ time units, warm-up 10⁵, 95 % CI. Rerunning the 14 stored cases with that public code gives the same
numbers, with zero difference.

**Cases, and why.**

| Blocks | Why |
|---|---|
| TG example at three speeds | the three regimes, including the balanced one |
| TG Fig. 12 corners | repair and failure times that are not "memoryless" (Erlang phases) |
| three random blocks with 5 × 4 states | reduced speeds and many states, as appear when blocks are chained into long lines |
| two-state equal speeds; three-state partial speeds | the smallest cases of the two features above |

**Result.** 11 different blocks, 22 comparisons (P and n̄): **21 inside the CI**. (The study README counts 14 blocks and
27 of 28, because the three TG blocks appear twice.) Example: TG example at speed 1.2,
bbsolver P = 0.90114, simulation 0.90067 ± 0.00166.

*Meaning.* With 95 % intervals, about one miss in twenty is expected by chance, so this is what a correct model looks
like.

**How large an error would this have caught?** "Inside the interval" means little if the interval is wide. So each
of the 11 blocks was simulated 100 times, which shows how much one run differs from another. From that one can
compute the smallest error that the test would flag 8 times out of 10 (its **detectable error**).

| Quantity | 5 runs (the protocol) | 100 runs |
|---|---|---|
| P, % of its value (median, worst block) | 0.22 %, 1.0 % | 0.04 %, 0.17 % |
| n̄, % of the buffer size (median, worst block) | 0.64 %, 1.2 % | 0.11 %, 0.20 % |

With 100 runs the largest gap between bbsolver and the simulation is 0.04 % on P and 0.12 % of N on n̄, and none of
the 22 comparisons is statistically significant. Details: [`des_power`](../validation/bbsolver/des_power/README.md).

*Meaning.* The 5-run test would catch errors of a few tenths of a percent on P, not smaller ones.

*Limit.* Below those values simulation is blind. Hence the next step.

A second, smaller event-by-event simulator written for the tests (`tests/oracle.py`) is also run automatically.

### 4.5 A deterministic reference: counting the correct digits

*Rationale.* Cut the tank into many thin slices. The system then becomes an ordinary finite Markov chain, which can be
solved without random noise. Thinner slices give a better answer, and the way the answer improves is predictable, so
one can extrapolate to infinitely thin slices (Richardson extrapolation [8]). Checking that the error shrinks at the
predicted speed is the standard way to verify scientific code [2].

The reference program imports nothing from bbsolver.

**Result on 12 blocks.**

| Quantity | Largest difference |
|---|---|
| P | 3.5·10⁻¹¹ |
| n̄ / N | 9·10⁻¹⁰ |
| probability of each machine condition | 2·10⁻⁷, within the reference's own error |

*Meaning.* On P the two independent routes agree to about ten digits. The simulation could only confirm three.

*Limit.* Both programs start from the same description of the model. If that description were wrong, both would be
wrong together; this is what 4.4 covers. The convergence of the sliced model was measured, not proved.

### 4.6 Why not just program the textbook formulas?

*Rationale.* If the formulas of the paper, typed as they are, worked well enough, the extra machinery would be
pointless. So we did type them, in two variants, and compared on 160 blocks: buffer sizes 1 to 10 000, up to 400
states, speeds from 10 % apart to 10⁻¹² apart.

| Method | Correct (error ≤ 10⁻⁶) |
|---|---|
| bbsolver | **160 of 160** |
| formulas as written, variant A (eigenvectors) | 94 of 160 |
| formulas as written, variant B (matrix exponential) | 95 of 160 |

Both variants agree with bbsolver on comfortable cases, so the failures belong to the formulas, not to a typing
mistake. They fail when the exponentials become too large, which happened with buffers as small as 10. In one case
(identical machines) variant A gave a **wrong answer with all internal checks clean**.

*Meaning.* The naive route fails on realistic inputs, and not always visibly. The remedy used by bbsolver is known
for fluid queues [9, 10]; it is not our invention.

### 4.7 Random stress test

*Rationale.* Hand-picked cases carry the author's blind spots. Random cases, drawn to target weak points, do not.

| Family | Blocks | Weak point targeted |
|---|---|---|
| dense | 4 000 | rates spread over a factor of a million, buffers 0.1 to 10 000 |
| balance | 2 000 | speeds almost, but not exactly, equal |
| zheavy | 1500 | many states in which the level does not move |
| erlang | 1500 | many nearly identical internal values |
| identical | 1000 | two equal machines |
| from line decomposition | 2 326 | the blocks that the line-level method really asks for |

**Result.**

- 12 326 blocks: **none refused**.
- 11 826 pass the strict benchmark checks. Most of the other 500 carry a tiny leftover imaginary part, a rounding
  trace.
- All 2 326 blocks coming from line decomposition pass.
- 800 blocks were also sent to the deterministic reference, which could judge 720. Typical (median) error on P between
  10⁻¹⁴ and 10⁻¹¹ depending on the family, largest 4.7·10⁻⁸.

*Meaning.* On the inputs that matter in practice there were no alarms. On artificially harsh inputs some digits are
lost. Some of these blocks are flagged, but not all: the least accurate block that could be checked passes every
check.

*Limit.* For the blocks the reference could not resolve, only the solver's own checks are available.

### 4.8 Two choices that look arbitrary

**When are two speeds "equal"?** If speeds differ by less than 10⁻⁸ (relative), bbsolver treats them as equal.
Too large a threshold changes the model; too small a threshold amplifies rounding. The value was chosen by measuring
both effects on four blocks.

- Worst error with 10⁻⁸: 4·10⁻⁹ on P, 4·10⁻⁸ on n̄/N.
- With no threshold at all: errors up to 0.19 on P (a quantity that is below 1 in these cases).
- On 113 fresh blocks, with the evaluation rules written down before running: worst error 8·10⁻¹⁰.

**Where is the cut τ?** (see the lecture note). On 110 blocks every sensible choice gave the same results to
better than 10⁻¹². A deliberately bad choice failed on 29.

*Meaning.* Both settings are heuristics. Their effect is measured, and small inside the sensible range.

### 4.9 Removing one ingredient at a time

*Rationale.* An ingredient is justified if taking it away does harm. Each version below differs from bbsolver in one
switch; 4 606 blocks.

| Removed ingredient | In words | Example of the damage |
|---|---|---|
| two-sided form | measure each exponential from the convenient end | 388 of 400 "dense" blocks fail |
| Schur basis | a robust set of building directions instead of eigenvectors | 117 of 400 Erlang blocks fail |
| Van Loan integrals [11] | averages computed without dividing by zero | undefined on all 400 identical-machine blocks |
| equal-speed threshold | see 4.8 | 78 of 400 balance blocks fail, 38 without any alarm |

The full solver fails on none of these sets (error above 10⁻⁶).

**A defect found this way.** The first run showed that, for identical machines, bbsolver itself had an error on the
mean level of up to 5·10⁻⁴ of the buffer size. By symmetry the answer must be exactly half full, so the error was
unmistakable. The cause was that a quantity which is exactly zero in theory (it expresses conservation of flow) was
computed only approximately. It is now imposed exactly, and the error is below 4·10⁻⁹.

*Meaning.* This is the best argument for the whole exercise: earlier tests had passed with the defect in place.

### 4.10 Theory, and what happens when something goes wrong

**Theory checks.** Four mathematical statements behind the method (conservation, balance of the free machines, the
balanced case, one redundant boundary equation) are checked numerically in `tests/test_theory.py`; proofs and open
points are in [`bbsolver-theory.md`](bbsolver-theory.md).

**Failure policy.** bbsolver never silently "fixes" a result.

| Outcome | Meaning for the user |
|---|---|
| error with a message | the input has no solution as posed, or a system is singular |
| result with status `warning` | solved, but a check is out of tolerance: look at `diag["issues"]` |
| result with status `ok` | all checks passed |

`ok` is not a certificate. An error that is small enough can pass every check.

### 4.11 Large machines: accuracy and run time

*Rationale.* A machine with many conditions makes the equations large: the size is S, the number of conditions of
the first machine times that of the second. The studies above stop around S = 400.

**An exact reference at any size.** Take a small block and split each condition into several identical copies, with
random jumps among the copies. The block looks much larger but must produce exactly what the small one produces.

| 25 blocks, S from 80 to 1690 | Largest difference |
|---|---|
| P | 8·10⁻¹⁵ |
| n̄ / N | 2.4·10⁻¹² |

**Run time on random blocks** (one processor thread; 49 blocks, all with status `ok`; in most of their joint states
the buffer level moves, the expensive kind, see below):

| S | 100 | 400 | 784 | 1600 |
|---|---|---|---|---|
| typical time for one block | 0.05 s | 1.5 s | 9 s | 74 s |
| slowest | 0.12 s | 3 s | 38 s | 222 s |

**"Dense" and "non-dense" blocks.** The size S alone does not tell how long a solve takes. Two blocks of the same
size can differ in two ways:

- **Jumps:** which condition can follow which. *Dense*: from each condition the machine can jump to many others.
  *Sparse*: for example one working condition and many failure modes, where the only jumps are working → mode → working.
- **Speeds:** in how many joint states the two machines have *different* speeds, so that the buffer level moves. With
  39 failure modes per machine there are 1600 joint states, but in 1521 of them both machines are broken: both
  speeds are zero and the level stands still. It moves in only 79.

To see which of the two matters, they were changed one at a time (one solve each):

| S = 1600 | many different speeds: level moves in 1262 states | one producing condition: level moves in 79 states |
|---|---|---|
| dense jumps | 69 s | 0.8 s |
| sparse jumps (failure modes) | 64 s | 1.0 s |

**The speeds decide, not the jumps.** States in which the level stands still obey ordinary linear equations: they are
removed first, with one cheap solve. Only the moving states enter the differential part of the calculation, which is
the expensive one. So in this manual "non-dense" in the sense that matters for time means *few moving states*.

**Compared with simulation** (one processor core; simulation = the protocol of 4.4, 5 runs of 10⁶ time units):

| Block | S | moving states | bbsolver | simulation | CI of the simulation on P |
|---|---|---|---|---|---|
| failure modes (few moving) | 100 | 19 | 0.04 s | 15 s | ± 0.11 % |
| | 400 | 39 | 0.04 s | 15 s | ± 0.24 % |
| | 1600 | 79 | 0.9 s | 15 s | ± 0.30 % |
| random (many moving) | 100 | 80 | 0.04 s | 125 s | ± 0.27 % |
| | 400 | 287 | 1.0 s | 88 s | ± 0.82 % |
| | 1600 | 1262 | 74 s | 177 s | ± 0.38 % |

bbsolver gives an exact value of the model; the simulation gives an estimate. Bringing the CI at S = 1600 down to
± 0.1 % would take about 2 minutes of simulation for the first kind and about 40 for the second (extrapolated from
5 runs: order of magnitude only).

**Does the simulation see all the states?** Not necessarily. In one run, the failure-mode block with S = 1600 visits
458 joint states; the random block visits all 1600. P and n̄ do not need every state: the gaps from bbsolver are
within the CI or close to it. Probabilities of single states are another matter: in the failure-mode block the
relative error on the state probabilities of the first machine is 3.7 % (median) and 31 % (worst state).

*Meaning.* Accuracy holds. Cost is the practical limit when many states move the level: there, above S = 400, doubling
S multiplies the time by about 6 to 8, and a line method solves many blocks many times.

*Limit.* The split blocks are large but behave like small ones. Nothing above S = 1690; memory use not measured.
Details: [`large_state`](../validation/bbsolver/large_state/README.md).

---

## 5. Automated tests

`python -m pytest`, run on 8 December 2026 on commit `1255943`: **154 passed**, with warnings treated as errors.

| Tests | Number |
|---|---|
| directly about bbsolver (8 files) | 127 |
| threshold solver (`tests/test_tr.py`) | 26 |
| agreement of the two solvers (`tests/test_baseline.py`) | 1 |

---

## 6. What is not established

- **No proof for all inputs.** All of the above is evidence on finite sets.
- **Long lines** are outside this manual, which is about the two-machine block only. For the accuracy of the method
  that chains blocks into lines, see
  [decomposition-flowlines](https://github.com/arsenius101/decomposition-flowlines).

---

## 7. Reproducing the results

From the root of this repository:

```bash
python -m pytest                                                   # automated tests
python validation/bbsolver/des_and_paper/run_bbsolver_vs_des.py    # against stored simulation results (4.3, 4.4)
python validation/bbsolver/fd_oracle/run_fd_oracle.py 200          # deterministic reference (4.5)
python validation/bbsolver/naive_tg/run_naive.py                   # textbook formulas (4.6)
python validation/bbsolver/stress/run_stress.py A B                # stress test (4.7)
python validation/bbsolver/drift_tau/run_drift_tau.py              # two settings (4.8)
python validation/bbsolver/ablation/run_ablation.py                # removing ingredients (4.9)
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py lumped 1800   # size, accuracy (4.11)
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_large_state.py random 1600   # size, run time (4.11)
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/run_structure.py                  # what drives the time (4.11)
```

The simulation itself needs a clone of the simulator repository:

```bash
git clone https://github.com/arsenius101/decomposition-flowlines ../decomposition-flowlines
python validation/bbsolver/des_and_paper/rerun_des.py --des ../decomposition-flowlines       # same numbers (4.4)
python validation/bbsolver/des_power/run_des_power.py --des ../decomposition-flowlines       # 100 runs per block (4.4)
python validation/bbsolver/des_power/summarize_des_power.py
OMP_NUM_THREADS=1 python validation/bbsolver/large_state/compare_des.py --des ../decomposition-flowlines   # (4.11)
```

Run times go from seconds to about an hour; each folder's `README.md` gives them.

---

## 8. References

"Record checked" means that we verified that the work exists and what it covers from its record, abstract or front
matter, without reading it in full.

1. B. Tan, S. B. Gershwin. Modeling and analysis of Markovian continuous flow production systems with a finite buffer.
   MIT ORC working paper ORC-381-07 (2007). Published version: *Int. J. Prod. Econ.* (2009),
   doi 10.1016/j.ijpe.2008.05.022.
2. W. L. Oberkampf, C. J. Roy. *Verification and Validation in Scientific Computing.* Cambridge University Press,
   2010. Record checked.
3. R. G. Sargent. Verification and validation of simulation models. *J. of Simulation* 7 (2013) 12–24,
   doi 10.1057/jos.2012.20. Record checked.
4. E. T. Barr, M. Harman, P. McMinn, M. Shahbaz, S. Yoo. The oracle problem in software testing: a survey.
   *IEEE Trans. Software Eng.* 41 (2015) 507–525, doi 10.1109/TSE.2014.2372785. Record checked.
5. S. Segura, G. Fraser, A. B. Sánchez, A. Ruiz-Cortés. A survey on metamorphic testing. *IEEE Trans. Software Eng.*
   42 (2016) 805–824, doi 10.1109/TSE.2016.2532875. Record checked.
6. C. Moler, C. Van Loan. Nineteen dubious ways to compute the exponential of a matrix, twenty-five years later.
   *SIAM Review* 45 (2003) 3–49. Record checked.
7. E. J. Muth. The reversibility property of production lines. *Management Science* 25 (1979) 152–158,
   doi 10.1287/mnsc.25.2.152. Record checked.
8. L. F. Richardson. The approximate arithmetical solution by finite differences of physical problems.
   *Phil. Trans. R. Soc. A* 210 (1911). Classical reference, not rechecked.
9. N. Akar, K. Sohraby. Infinite- and finite-buffer Markov fluid queues: a unified analysis. *J. Appl. Prob.* 41
   (2004) 557–569, doi 10.1239/jap/1082999086.
10. H. E. Kankaya, N. Akar. Solving multi-regime feedback fluid queues. *Stochastic Models* 24 (2008) 425–450,
    doi 10.1080/15326340802232285.
11. C. F. Van Loan. Computing integrals involving the matrix exponential. *IEEE Trans. Automatic Control* 23 (1978)
    395–404, doi 10.1109/TAC.1978.1101743. As cited in the project documents.
