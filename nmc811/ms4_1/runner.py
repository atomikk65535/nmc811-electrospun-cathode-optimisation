"""
MS4.1 solver selection and simulation execution.

Public API
----------
get_solver()                                    -> pybamm.BaseSolver
run_case(morphology, protocol, n_cycles)        -> pybamm.Solution

Imports: time, pybamm, ms4_1.config, ms4_1.morphologies, ms4_1.protocols, ms4_1.model.
No matplotlib, numpy, analysis, or plotting imports.
"""
import time

import pybamm

from ms4_1.config import (
    PARAM_SET,
    VAR_PTS,
    VAR_PTS_COARSE,
    IDAKLU_ATOL_TIGHT,
    IDAKLU_RTOL_TIGHT,
    IDAKLU_ATOL_LOOSE,
    IDAKLU_RTOL_LOOSE,
)
from ms4_1.morphologies import Morphology
from ms4_1.protocols import Protocol, build_experiment
from ms4_1.model import build_model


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

    # 7. Solve; fall back to default var_pts if construction/solve fails
    try:
        sim.solve()
    except Exception as exc:
        print(f"  Warning: solve with VAR_PTS failed ({exc}). Retrying with default var_pts.")
        sim = pybamm.Simulation(
            model,
            experiment=experiment,
            parameter_values=param,
            solver=solver,
        )
        sim.solve()

    # 8. Detect partial solutions
    completed = len(sim.solution.cycles)
    if completed < n_cycles:
        print(
            f"  WARNING: only {completed}/{n_cycles} cycles completed "
            f"(solver failed mid-run)"
        )
        if isinstance(solver, pybamm.IDAKLUSolver):
            retry_solver = pybamm.CasadiSolver(mode="safe")
            print("  Retrying with CasadiSolver(mode='safe') ...")
            sim2 = pybamm.Simulation(
                model,
                experiment=experiment,
                parameter_values=param,
                solver=retry_solver,
                var_pts=VAR_PTS,
            )
            try:
                sim2.solve()
                completed2 = len(sim2.solution.cycles)
                if completed2 > completed:
                    print(f"  CasadiSolver retry completed {completed2}/{n_cycles} cycles.")
                    sim = sim2
                    completed = completed2
                else:
                    print("  Retry did not improve cycle count; keeping partial result.")
            except Exception as exc2:
                print(f"  CasadiSolver retry also failed ({exc2}); keeping partial result.")

    # Third retry: if cracking is still enabled and both previous attempts
    # failed to reach n_cycles, fall back to swelling-only mechanics.
    # The cracking Heaviside discontinuity (∂Ξ/∂σ) can cause IDA_ERR_FAIL at
    # high C-rates (e.g. Bulk | 3C/1C) regardless of tolerance or mesh size.
    # Swelling-only removes the discontinuity; SEI + LAM degradation remain.
    if completed < n_cycles and not morphology.uniform_pos:
        print(
            f"  Retrying with cracking disabled (swelling only) — "
            f"Heaviside discontinuity suspected ..."
        )
        nocrack_model = build_model(morphology, force_no_cracking=True,
                                    sei_porosity_change=sei_porosity)
        relaxed_solver3 = pybamm.IDAKLUSolver(
            atol=IDAKLU_ATOL_LOOSE, rtol=IDAKLU_RTOL_LOOSE
        )
        sim3 = pybamm.Simulation(
            nocrack_model,
            experiment=experiment,
            parameter_values=param,
            solver=relaxed_solver3,
            var_pts=VAR_PTS,
        )
        try:
            sim3.solve()
            completed3 = len(sim3.solution.cycles)
            if completed3 > completed:
                print(
                    f"  No-cracking retry completed {completed3}/{n_cycles} cycles "
                    f"(cracking mechanics disabled)."
                )
                sim = sim3
                completed = completed3
            else:
                print("  No-cracking retry did not improve cycle count; keeping best result.")
        except Exception as exc3:
            print(f"  No-cracking retry also failed ({exc3}); keeping best result.")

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
