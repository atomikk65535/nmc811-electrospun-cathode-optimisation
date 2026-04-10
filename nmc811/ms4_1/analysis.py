"""
MS4.1 result extraction from pybamm.Solution objects.

Public API
----------
extract_cycle_capacity(solution) -> np.ndarray
get_final(solution, var_name, default=0.0) -> float

Pure data extraction — no side effects, no plots, no ms4_1 imports.
Imports: numpy, pybamm (type hint only).
"""
import numpy as np
import pybamm


def extract_cycle_capacity(solution: pybamm.Solution) -> np.ndarray:
    """Return the discharge capacity (A.h) at the end of each cycle.

    For each cycle in *solution.cycles*, reads step 0 (the discharge step)
    and takes the final entry of "Discharge capacity [A.h]".

    If any cycle fails to extract (missing variable, empty array, etc.),
    that cycle's value is set to np.nan instead of raising.

    Parameters
    ----------
    solution : pybamm.Solution
        A multi-cycle solution returned by pybamm.Simulation.solve().

    Returns
    -------
    np.ndarray, shape (n_cycles,)
        Absolute discharge capacity per cycle in A.h.
    """
    # Limit to completed cycles only.  PyBaMM stores the partial last cycle
    # (where the solver crashed) in solution.cycles; its step 0 has accumulated
    # thousands of tiny timesteps that make idaklu.observe hang indefinitely.
    n_use = len(solution.cycles)
    try:
        n_use = min(n_use, int(solution.ms4_completed_cycles))
    except AttributeError:
        pass

    capacities = []
    for cycle in solution.cycles[:n_use]:
        try:
            step0 = cycle.steps[0]
            entries = step0["Discharge capacity [A.h]"].entries
            capacities.append(float(entries[-1]))
        except Exception:
            capacities.append(np.nan)
    return np.array(capacities)


def get_completed_cycles(solution: pybamm.Solution, n_cycles: int) -> int:
    """Return the number of cycles that completed successfully.

    Returns ``solution.ms4_completed_cycles`` when the attribute exists
    (set by ``ms4_1.runner.run_case``), otherwise falls back to
    ``min(len(solution.cycles), n_cycles)``.  Never raises.

    Parameters
    ----------
    solution : pybamm.Solution
    n_cycles : int
        The requested number of cycles (used as an upper bound for the
        fallback calculation).

    Returns
    -------
    int
    """
    try:
        return int(solution.ms4_completed_cycles)
    except AttributeError:
        return min(len(solution.cycles), n_cycles)


def get_final(
    solution: pybamm.Solution,
    var_name: str,
    default: float = 0.0,
) -> float:
    """Return the last entry of *var_name* from *solution* as a Python float.

    Returns *default* silently on any exception (KeyError, IndexError, etc.).
    Never raises.

    Parameters
    ----------
    solution : pybamm.Solution
    var_name : str
        PyBaMM variable name, e.g. "Total capacity lost to side reactions [A.h]".
    default : float
        Value to return when the variable cannot be extracted (default 0.0).

    Returns
    -------
    float
    """
    try:
        return float(solution[var_name].entries[-1])
    except Exception:
        return default
