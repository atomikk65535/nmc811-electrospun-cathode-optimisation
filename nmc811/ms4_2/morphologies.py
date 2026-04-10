"""
MS4.2 morphology definitions.

Each Morphology holds PyBaMM parameter overrides for the positive electrode
and metadata used by the runner and plotting modules.

No PyBaMM imports — dataclasses and typing only.
"""
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class Morphology:
    name: str
    params: Dict[str, Any]
    uniform_pos: bool   # True for sub-200 nm particles (avoids stiff Fickian PDE)
    color: str          # matplotlib colour
    marker: str         # matplotlib marker
    linestyle: str = "-"  # matplotlib linestyle


# ---------------------------------------------------------------------------
# Nanofibre Bruggeman note
# Target electrolyte tortuosity: tau = 2.5 at eps = 0.65
# Using tau = eps^(1 - beta):  2.5 = 0.65^(1 - beta)  =>  beta ≈ 3.125
# This keeps tortuosity corrections inside the params dict and avoids the
# global "transport efficiency": "tortuosity factor" option, which would
# require supplying tortuosity keys for every region of the cell.
# ---------------------------------------------------------------------------

MORPHOLOGIES = [
    Morphology(
        name="Bulk",
        params={
            "Positive particle radius [m]"                          : 5.22e-6,
            "Positive electrode porosity"                           : 0.335,
            "Positive electrode active material volume fraction"    : 0.665,
            "Positive electrode thickness [m]"                      : 7.56e-5,
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,
        },
        uniform_pos=False,
        color="royalblue",
        marker="o",
        linestyle="-",
    ),
    Morphology(
        name="Nanofibre",
        params={
            "Positive particle radius [m]"                          : 1.5e-7,
            "Positive electrode porosity"                           : 0.65,
            "Positive electrode active material volume fraction"    : 0.35,
            "Positive electrode thickness [m]"                      : 5.0e-5,
            "Positive electrode Bruggeman coefficient (electrolyte)": 3.125,
        },
        uniform_pos=True,
        color="forestgreen",
        marker="^",
        linestyle="--",
    ),
]

# Convenience lookup by name
MORPHOLOGY_BY_NAME: Dict[str, Morphology] = {m.name: m for m in MORPHOLOGIES}
