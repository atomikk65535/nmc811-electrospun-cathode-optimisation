"""
Mini-study 4.2: Cycling stability and degradation sensitivity
=============================================================
NMC811 cathode morphologies  |  OKane2022 parameter set  |  DFN + degradation

Runs a 3 x 3 factorial:
  - 3 morphologies : Bulk, Nanoparticle, Nanofibre
  - 3 protocols    : 1C/1C, 2C/1C, 3C/1C
  - N_CYCLES cycles each

Outputs (saved to nmc811/outputs/)
-----------------------------------
ms4_2_fig1_capacity_change.png    — capacity change from cycle 5 [mAh] (ref skips formation transient)
ms4_2_fig2_retention.png          — capacity retention (%)
ms4_2_fig3_sei_loss.png           — SEI capacity loss rate (per cycle, grouped bar)
ms4_2_fig4_lam.png                — loss of active material rate per electrode (2-row)
ms4_2_fig5_summary.png            — final capacity retention vs C-rate
"""

import io
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from ms4_2.config import N_CYCLES, OUTPUT_DIR, PARAM_SET
from ms4_2.morphologies import MORPHOLOGIES
from ms4_2.protocols import PROTOCOLS
from ms4_2.result_record import ResultRecord
from ms4_2.plotting import (
    plot_capacity_change,
    plot_retention,
    plot_sei_loss,
    plot_lam,
    plot_summary,
)

_WORKER = Path(__file__).resolve().parent / "ms4_2" / "worker.py"
_NMC811_DIR = Path(__file__).resolve().parent


def run_case_subprocess(morph_name: str, proto_name: str, n_cycles: int) -> ResultRecord:
    """Spawn a fresh Python process to run one simulation case.

    Each subprocess starts with a clean memory state, preventing accumulated
    C++/CasADi allocations from prior runs from causing bad_alloc at set_up().
    """
    safe_proto = proto_name.replace("/", "-")
    fd, pickle_path = tempfile.mkstemp(suffix=".pkl", prefix=f"ms4_2_{morph_name}_{safe_proto}_")
    os.close(fd)
    try:
        result = subprocess.run(
            [sys.executable, str(_WORKER), morph_name, proto_name, str(n_cycles), pickle_path],
            cwd=str(_NMC811_DIR),
        )
        if result.returncode != 0:
            print(f"  WARNING: worker exited with code {result.returncode} — using failed record.")
            return ResultRecord.failed(morph_name, proto_name)
        with open(pickle_path, "rb") as fh:
            return pickle.load(fh)
    finally:
        try:
            os.unlink(pickle_path)
        except OSError:
            pass

# ─────────────────────────────────────────────────────────────────────────────
# Startup banner
# ─────────────────────────────────────────────────────────────────────────────
SEP = "\u2550" * 62

morph_names = " | ".join(m.name for m in MORPHOLOGIES)
proto_names = " | ".join(p.name for p in PROTOCOLS)

print(SEP)
print("MS4.2: Cycling stability and degradation sensitivity")
print(f"Parameter set : {PARAM_SET}")
print(f"Cycles        : {N_CYCLES}")
print(f"Morphologies  : {morph_names}")
print(f"Protocols     : {proto_names}")
print(f"SEI scaling   : x5 (rate constants scaled for visible fade in 200 cycles)")
print(SEP)

t_start = time.perf_counter()

# ─────────────────────────────────────────────────────────────────────────────
# 2 x 3 factorial simulation loop (each case in an isolated subprocess)
# ─────────────────────────────────────────────────────────────────────────────
results = {}

for morph in MORPHOLOGIES:
    for proto in PROTOCOLS:
        record = run_case_subprocess(morph.name, proto.name, n_cycles=N_CYCLES)
        results[(morph.name, proto.name)] = record

# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────
print("\nAll simulations complete. Generating figures ...")

FIGURE_FUNCS = [
    (plot_capacity_change,    "ms4_2_fig1_capacity_change.png"),
    (plot_retention,          "ms4_2_fig2_retention.png"),
    (plot_sei_loss,           "ms4_2_fig3_sei_loss.png"),
    (plot_lam,                "ms4_2_fig4_lam.png"),
    (plot_summary,            "ms4_2_fig5_summary.png"),
]

for func, fname in FIGURE_FUNCS:
    func(results, MORPHOLOGIES, PROTOCOLS, N_CYCLES, OUTPUT_DIR)
    full_path = os.path.join(OUTPUT_DIR, fname)
    print(f"  Saved: {full_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Completion banner
# ─────────────────────────────────────────────────────────────────────────────
total_time = time.perf_counter() - t_start

print()
print(SEP)
print(f"MS4.2 complete. {total_time:.1f} s total.")
print(f"Figures saved to: {OUTPUT_DIR}")
print(SEP)
print(
    "Note: SEI kinetic rate constants scaled x5 for visible fade in 200 cycles.\n"
    "      Thesis note: 'rate constants scaled by factor 5 for trend comparison'."
)
