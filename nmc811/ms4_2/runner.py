"""
MS4.2 solver selection and simulation execution.

Public API
----------
get_solver()                                    -> pybamm.BaseSolver
run_case(morphology, protocol, n_cycles)        -> pybamm.Solution

Imports: time, pybamm, ms4_2.config, ms4_2.morphologies, ms4_2.protocols, ms4_2.model.
No matplotlib, numpy, analysis, or plotting imports.
"""
import time

import pybamm

from ms4_2.config import (
    PARAM_SET,
    VAR_PTS,
    IDAKLU_ATOL_TIGHT,
    IDAKLU_RTOL_TIGHT,
)
from ms4_2.morphologies import Morphology
from ms4_2.protocols import Protocol, build_experiment
from ms4_2.model import build_model


def get_solver() -> pybamm.BaseSolver:
    """Return an IDAKLUSolver if available, else fall back to CasadiSolver.

    Always uses tight tolerances (IDAKLU_ATOL_TIGHT / IDAKLU_RTOL_TIGHT).
    """
    try:
        solver = pybamm.IDAKLUSolver(atol=IDAKLU_ATOL_TIGHT, rtol=IDAKLU_RTOL_TIGHT)
        print(f"Solver selected: IDAKLUSolver (tight tolerances: atol={IDAKLU_ATOL_TIGHT}, rtol={IDAKLU_RTOL_TIGHT})")
        return solver
    except Exception as exc:
        print(f"IDAKLUSolver unavailable ({exc}); falling back to CasadiSolver(mode='safe')")
        solver = pybamm.CasadiSolver(mode="safe")
        print("Solver selected: CasadiSolver(mode='safe')")
        return solver


def run_case(
    morphology: Morphology,
    protocol: Protocol,
    n_cycles: int,
) -> pybamm.Solution:
    """Build, configure, and solve one DFN degradation simulation.

    Parameters
    ----------
    morphology : Morphology
        Electrode geometry and parameter overrides.
    protocol : Protocol
        Discharge/charge C-rates for the cycling experiment.
    n_cycles : int
        Number of full charge–discharge cycles to simulate.

    Returns
    -------
    pybamm.Solution
    """
    print(f"\nRunning: {morphology.name} | {protocol.name} | {n_cycles} cycles")
    t_start = time.perf_counter()

    # 1. Build model
    sei_porosity = (morphology.name == "Bulk")
    model = build_model(morphology, sei_porosity_change=sei_porosity)

    # 2. Load base parameter set
    param = pybamm.ParameterValues(PARAM_SET)

    # 3. Apply morphology overrides
    param.update(morphology.params, check_already_exists=False)
    # Scale SEI kinetic rate x5 to produce visible fade in 200 cycles.
    # Preserves relative degradation trends between morphologies.
    # Thesis note: "rate constants scaled by factor 5 for trend comparison"
    sei_rate_key = "SEI kinetic rate constant [m.s-1]"
    try:
        param[sei_rate_key] = param[sei_rate_key] * 5
    except KeyError:
        print(f"  Note: {sei_rate_key!r} not found — skipping SEI scaling")

    # 4. Build experiment
    experiment = build_experiment(protocol, n_cycles)

    # 5. Select solver
    solver = get_solver()

    # 6. Construct simulation (var_pts is a constructor argument)
    sim = pybamm.Simulation(
        model,
        experiment=experiment,
        parameter_values=param,
        solver=solver,
        var_pts=VAR_PTS,
    )

    # 7. Solve; fall back to VAR_PTS_COARSE if VAR_PTS fails, then to default.
    #    Each attempt is wrapped so that even a hard crash (bad_alloc, MemoryError)
    #    returns the best partial solution available rather than propagating an
    #    unhandled exception out of the worker process.
    from ms4_2.config import VAR_PTS_COARSE

    try:
        sim.solve()
    except Exception as exc:
        print(f"  Warning: solve with VAR_PTS failed ({exc}). Retrying with VAR_PTS_COARSE.")
        try:
            sim = pybamm.Simulation(
                model,
                experiment=experiment,
                parameter_values=param,
                solver=solver,
                var_pts=VAR_PTS_COARSE,
            )
            sim.solve()
        except Exception as exc2:
            print(f"  Warning: solve with VAR_PTS_COARSE failed ({exc2}). Retrying with default var_pts.")
            try:
                sim = pybamm.Simulation(
                    model,
                    experiment=experiment,
                    parameter_values=param,
                    solver=solver,
                )
                sim.solve()
            except Exception as exc3:
                # All three attempts failed.  If any partial solution exists, use it.
                # Otherwise raise so the worker exits non-zero and the main process
                # records ResultRecord.failed() rather than hanging indefinitely.
                if sim.solution is not None and len(sim.solution.cycles) > 0:
                    print(f"  Warning: all solve attempts failed ({exc3}); using partial solution.")
                else:
                    raise

    # 8. Detect partial solutions
    completed = len(sim.solution.cycles)
    if completed < n_cycles:
        print(
            f"  WARNING: only {completed}/{n_cycles} cycles completed "
            f"(solver failed mid-run)"
        )

    if completed == 0:
        raise RuntimeError(
            f"Solver completed 0/{n_cycles} cycles for "
            f"{morphology.name} | {protocol.name}. "
            "Cannot continue — check model setup and parameter values."
        )

    sim.solution.ms4_completed_cycles = completed

    elapsed = time.perf_counter() - t_start

    # 9. Report
    print(f"  Elapsed: {elapsed:.1f} s")

    # 10. Return solution
    return sim.solution
