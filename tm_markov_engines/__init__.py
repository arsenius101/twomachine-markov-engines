"""tm_markov_engines - two-machine, one-buffer continuous-flow Markov models.

Engines:
- ``tm_markov_engines.bbsolver``: general Markovian machines, Tan & Gershwin (2009).
- ``tm_markov_engines.trsolver``: generalised buffer thresholds, Tolio & Ratti (2018).
- ``tm_markov_engines.numerics``: numerics shared by the two engines.
- ``tm_markov_engines.markovgen``: generators of continuous-time Markov chains.

The most used names are re-exported here.
"""

__version__ = "2.0.0"

from .bbsolver import BBsolverError, BlockSolution, NumericalWarning, solve_block
from .markovgen import generator_from_rates, stationary_distribution
from .trsolver import TRModel, TRSolution, TRSolverError, solve_tr

__all__ = [
    "__version__",
    "BBsolverError",
    "BlockSolution",
    "NumericalWarning",
    "solve_block",
    "generator_from_rates",
    "stationary_distribution",
    "TRModel",
    "TRSolution",
    "TRSolverError",
    "solve_tr",
]
