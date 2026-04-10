"""
MS4.2 serialisable result container.

Holds all scalar data extracted from a pybamm.Solution that the plotting
functions need.  Contains only plain Python / NumPy types so it can be
safely pickled across subprocess boundaries.

No PyBaMM imports.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ResultRecord:
    morph_name: str
    proto_name: str
    completed_cycles: int
    capacity: np.ndarray        # discharge capacity per cycle [A.h], shape (completed_cycles,)
    sei_loss: float             # Total capacity lost to side reactions [A.h]
    lam_pos: float              # Loss of active material in positive electrode [%]
    lam_neg: float              # Loss of active material in negative electrode [%]

    @classmethod
    def failed(cls, morph_name: str, proto_name: str) -> "ResultRecord":
        """Return a zero-data record for a case where the simulation could not run."""
        return cls(
            morph_name=morph_name,
            proto_name=proto_name,
            completed_cycles=0,
            capacity=np.array([]),
            sei_loss=0.0,
            lam_pos=0.0,
            lam_neg=0.0,
        )
