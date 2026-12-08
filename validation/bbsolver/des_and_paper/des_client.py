"""Run the public simulator (pyDEScont) on a two-machine block of ../cases.py.

The simulator is not part of this repository. It lives in
https://github.com/arsenius101/decomposition-flowlines (folder des/, driven by des_adapter.py).
Clone it and pass its path with --des or the environment variable DES_REPO.
"""
import os
import sys


def add_des_to_path(path=None):
    path = path or os.environ.get("DES_REPO")
    if not path or not os.path.isfile(os.path.join(path, "des_adapter.py")):
        raise SystemExit("simulator not found: pass --des PATH or set DES_REPO to a clone of "
                         "https://github.com/arsenius101/decomposition-flowlines")
    path = os.path.abspath(path)
    # appended, not prepended: nothing in that clone may shadow the modules of this repository
    if path not in sys.path:
        sys.path.append(path)
    os.environ["DES_REPO"] = path  # inherited by the spawned workers


def simulate_block(block, n_runs=5, seed=1010, n_jobs=None, record_joint=False):
    """Protocol of the stored estimates: runs of 1e6 time units, warm-up 1e5."""
    add_des_to_path()
    from des_adapter import simulate
    from spec import BufferSpec, LineSpec, MachineSpec, SimSettings

    mu_u, lam_u, mu_d, lam_d, N = block
    line = LineSpec(machines=(MachineSpec("M1", mu_u, lam_u), MachineSpec("M2", mu_d, lam_d)),
                    buffers=(BufferSpec("B1", N, 0, 1),))
    return simulate(line, SimSettings(n_runs=n_runs), seed=seed, n_jobs=n_jobs, record_joint=record_joint)
