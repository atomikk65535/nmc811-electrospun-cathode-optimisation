"""
MS4.1 configuration constants.

All values are module-level constants; no PyBaMM imports here.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Cycling
# ---------------------------------------------------------------------------
# OKane2022 shows <0.2% fade at 200 cycles/1C — use >= 500 for visible fade.
# Set N_CYCLES_FAST = 50 for quick test runs.
N_CYCLES = 500
N_CYCLES_FAST = 50      # quick test runs — enough to check solver health

# ---------------------------------------------------------------------------
# Solver tolerances
# ---------------------------------------------------------------------------
IDAKLU_ATOL_TIGHT = 1e-6
IDAKLU_RTOL_TIGHT = 1e-6
IDAKLU_ATOL_LOOSE = 1e-4
IDAKLU_RTOL_LOOSE = 1e-4

# Voltage window (V)
V_MIN = 2.5             # discharge cut-off voltage (V)
V_MAX = 4.2             # charge cut-off voltage (V)

# ---------------------------------------------------------------------------
# Spatial discretisation
# r_n >= 20 required for numerical stability of the particle-cracking submodel
# ---------------------------------------------------------------------------
VAR_PTS = {
    "x_n": 5,
    "x_s": 5,
    "x_p": 5,
    "r_n": 20,
    "r_p": 30,
}

# Coarser mesh used in the relaxed-tolerance retry when the standard mesh
# produces IDA_LSETUP_FAIL (ill-conditioned Jacobian at high C-rates).
# Fewer spatial points reduce the Jacobian size and improve conditioning.
VAR_PTS_COARSE = {
    "x_n": 3,
    "x_s": 3,
    "x_p": 3,
    "r_n": 15,
    "r_p": 20,
}

# ---------------------------------------------------------------------------
# Output directory  (nmc811/outputs/)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # nmc811/ms4_1/
OUTPUT_DIR = str(_HERE.parent / "outputs")       # nmc811/outputs/
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Parameter set
# ---------------------------------------------------------------------------
PARAM_SET = "OKane2022"
