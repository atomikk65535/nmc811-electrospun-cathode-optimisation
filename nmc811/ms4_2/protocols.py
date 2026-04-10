"""
MS4.2 cycling protocol definitions and experiment builder.

Imports: dataclasses, pybamm, ms4_2.config.
"""
from dataclasses import dataclass

import pybamm

from ms4_2.config import V_MIN, V_MAX


@dataclass
class Protocol:
    name: str
    discharge_C: float  # discharge rate in C
    charge_C: float     # charge rate in C


PROTOCOLS = [
    Protocol(name="1C/1C", discharge_C=1.0, charge_C=1.0),
    Protocol(name="2C/1C", discharge_C=2.0, charge_C=1.0),
    Protocol(name="3C/1C", discharge_C=3.0, charge_C=1.0),
]


def build_experiment(protocol: Protocol, n_cycles: int) -> pybamm.Experiment:
    """Return a pybamm.Experiment for *protocol* repeated *n_cycles* times.

    Each cycle consists of three steps:
      1. Discharge at <discharge_C>C until V_MIN
      2. Charge at <charge_C>C until V_MAX
      3. Rest for 5 minutes
    """
    # Each cycle must be a tuple so PyBaMM groups the three steps into one
    # cycle entry.  A flat list would make every step its own cycle.
    cycle = (
        f"Discharge at {protocol.discharge_C}C until {V_MIN} V",
        f"Charge at {protocol.charge_C}C until {V_MAX} V",
        "Rest for 5 minutes",
    )
    return pybamm.Experiment([cycle] * n_cycles)
