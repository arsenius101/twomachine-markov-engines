"""Two-machine blocks produced by a CG decomposition (results/decomp_blocks.npz).

The 2 326 distinct blocks that a Colledani-Gershwin decomposition solved on serial and
split/merge validation lines, saved with their explicit boundary rates (psi_u, psi_d).
They are stored here so that the benchmark and the ablation run without the decomposition
code; the decomposition itself is not part of this repository.

Each block is a dict: source, mu_u, lam_u, mu_d, lam_d, N, psi_u, psi_d,
operation_dependent, drift_tol.
"""
import os

import numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "decomp_blocks.npz")
_SCALARS = {"source": str, "N": float, "operation_dependent": bool, "drift_tol": float}


def load_decomp_blocks(path=PATH):
    """List of block dicts, in the stored order (the block id is the list index)."""
    with np.load(path, allow_pickle=False) as z:
        blocks = {}
        for key in z.files:
            i, name = key.split("/", 1)
            v = z[key]
            blocks.setdefault(int(i), {})[name] = _SCALARS[name](v) if name in _SCALARS else v
    return [blocks[i] for i in range(len(blocks))]
