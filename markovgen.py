"""markovgen.py - generators of continuous-time Markov chains (shared by the engines).

generator_from_rates: generator of a continuous-time Markov chain from its off-diagonal rates.
"""
import numpy as np


def generator_from_rates(rates: np.ndarray) -> np.ndarray:
    """Build the generator from a matrix of off-diagonal transition rates.

    The input diagonal is ignored and recomputed as
    lam[i, i] = -sum_{i' != i} lam[i, i'] (Tan & Gershwin, eqs. 49-50).
    Negative off-diagonal rates are an error and are never corrected.
    """
    R = np.array(rates, dtype=float, copy=True)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"rate matrix is not square: shape {R.shape}")
    off = ~np.eye(R.shape[0], dtype=bool)
    if not np.all(np.isfinite(R[off])):
        raise ValueError("non-finite off-diagonal transition rates")
    if np.any(R[off] < 0):
        i, j = np.argwhere((R < 0) & off)[0]
        raise ValueError(f"negative off-diagonal rate: lam[{i},{j}] = {R[i, j]}")
    np.fill_diagonal(R, 0.0)
    np.fill_diagonal(R, -R.sum(axis=1))
    return R
