# The dichotomic form: a worked introduction

## 1. The simplest model

The downstream machine always works at speed 1. The upstream machine alternates between two states:

| State | Upstream speed | Buffer drift | Leaves the state at rate |
|---|---|---|---|
| 1 (up) | 2 | +1 | α (failure) |
| 2 (down) | 0 | −1 | β (repair) |

Let f₁(x), f₂(x) be the probability densities of buffer level x in state 1 or 2. The flow balance gives:

```
f'(x) = Λ f(x),      Λ = | −α   β |
                         | −α   β |
```

The eigenvalues are **0** and **λ = β − α**. The textbook solution is:

```
f(x) = c₁ (β, α) + c₂ (1, 1) e^{λx}
```

The boundaries carry probability masses: p₀ (empty, state 2) and p_N (full, state 1), where N is the buffer size. The boundary conditions are f₁(0) = f₂(0) = β·p₀ and f₁(N) = f₂(N) = α·p_N. For simplicity, failures also occur at a full buffer with the same rate α.

## 2. First problem: huge exponentials

Take α = 1, β = 3, N = 100, so λ = 2.

At x = N we meet e^{200} ≈ 7·10⁸⁶, and the constant c₂ must be about 10⁻⁸⁷ to compensate. With N = 400 we get e^{800}, which is `inf` in double precision.

**Remedy:** measure the exponential from the boundary where it is large.

```
f(x) = c₂' (1, 1) e^{2(x − N)}
```

The exponential now lies between 0 and 1. The boundary conditions give c₁ = 0, and normalisation gives c₂' = 0.5. Hence p_N = 0.5, p₀ ≈ 0 and the mean level is **n̄ = 99.75**: the buffer is almost always full, as expected.

The rule is: **decaying modes are anchored at 0, growing modes at N.**

## 3. Second problem: coalescing eigenvectors

Now take α = 1 and β = 1 + ε. The two eigenvectors are (1+ε, 1) and (1, 1), almost parallel. The condition number of the basis is about 4/ε: with ε = 10⁻⁸ about 8 digits are lost.

For ε = 0 only **one** eigenvector is left, and the formula of Section 1 is no longer the general solution.

**Remedy:** use the Schur basis, which is always orthonormal. For α = β = 1:

```
q₁ = (1, 1)/√2,   q₂ = (1, −1)/√2

T = | 0  −2 |        e^{Tx} = | 1  −2x |
    | 0   0 |                 | 0    1 |
```

The term linear in x, which the eigenvectors could not produce, appears automatically.

## 4. Combining the two remedies

The Schur form is triangular, so the two modes are still coupled. To anchor them at different boundaries they must be separated. With α = 1, β = 3:

```
T = | 0  −4 |
    | 0   2 |
```

The Sylvester equation T11·X − X·T22 = −T12 is scalar here: 0·X − 2X = 4, so X = −2. The second direction is W2 = q₁X + q₂, proportional to (1, 1): we have recovered the eigenvector of λ = 2.

In general, for this example:

```
X = −(α + β) / (β − α)
```

If β − α = 10⁻⁶, then X ≈ −2·10⁶. **Separating two nearly equal eigenvalues is expensive**, and in that case they should stay in the same block.

## 5. Where to cut: the threshold τ

Modes with Re λ ≤ τ are anchored at 0, the others at N. Two conditions are needed:

1. **τ of order 1/N**, so that the largest exponential is e^{τN} ≤ e² ≈ 7.4.
2. **τ away from the eigenvalues**, so that two close values are not separated.

The solver picks the point of [0.25/N, 2/N] that is farthest from the real parts of the eigenvalues.

**Example:** N = 10, eigenvalues {−1, 0, 0.03, 0.8}. The interval is [0.025, 0.2], and the farthest point is τ = 0.2:

| Block | Eigenvalues | Anchored at | Largest exponential |
|---|---|---|---|
| 1 | −1, 0, 0.03 | x = 0 | e^{0.3} ≈ 1.35 |
| 2 | 0.8 | x = N | 1 |

The value 0.03 is positive but stays in block 1: it is harmless, and separating it from 0 would have given an ill-conditioned Sylvester equation.

**Status of the interval.** The limits 0.25/N and 2/N are a heuristic of this implementation, not taken from the literature. The two conditions above are what matters; the two numbers are not. Splitting the spectrum with an ordered Schur form and a Sylvester equation is known for Markov fluid queues (Akar & Sohraby, 2004, *J. Appl. Prob.* 41:557–569, who use a matrix-sign method; Kankaya & Akar, 2008, *Stochastic Models* 24:425–450, who use the ordered Schur form). Both split by the sign of the real part.
