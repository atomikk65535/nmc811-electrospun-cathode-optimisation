"""
Mini-study 4.1: Cycling stability and degradation sensitivity
=============================================================
NMC811 cathode morphologies  |  OKane2022 parameter set  |  DFN + degradation

Runs a 2 x 3 factorial:
  - 3 morphologies : Bulk, Nanoparticle, Nanofibre
  - 2 protocols    : 1C/1C, 3C/1C
  - N_CYCLES cycles each

Outputs (saved to nmc811/outputs/)
-----------------------------------
ms4_1_fig1_capacity_fade.png   — discharge capacity vs. cycle number
ms4_1_fig2_retention.png       — capacity retention (%)
ms4_1_fig3_sei_loss.png        — total SEI capacity loss (grouped bar)
ms4_1_fig4_lam.png             — loss of active material per electrode
"""

import io
import sys
import time

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from ms4_1.config import N_CYCLES, OUTPUT_DIR, PARAM_SET
from ms4_1.morphologies import MORPHOLOGIES
from ms4_1.protocols import PROTOCOLS
from ms4_1.runner import run_case
from ms4_1.plotting import (
    plot_capacity_fade,
    plot_retention,
    plot_sei_loss,
    plot_lam,
)

import os

# ─────────────────────────────────────────────────────────────────────────────
# Startup banner
# ─────────────────────────────────────────────────────────────────────────────
SEP = "\u2550" * 62

morph_names = " | ".join(m.name for m in MORPHOLOGIES)
proto_names = " | ".join(p.name for p in PROTOCOLS)

print(SEP)
print("MS4.1: Cycling stability and degradation sensitivity")
print(f"Parameter set : {PARAM_SET}")
print(f"Cycles        : {N_CYCLES}")
print(f"Morphologies  : Bulk | Nanofibre")
print(f"Protocols     : 1C/1C")
print(f"SEI scaling   : x5 (rate constants scaled for visible fade in 200 cycles)")
print(SEP)

t_start = time.perf_counter()

# ─────────────────────────────────────────────────────────────────────────────
# 2 x 3 factorial simulation loop
# ─────────────────────────────────────────────────────────────────────────────
results = {}

for morph in MORPHOLOGIES:
    for proto in PROTOCOLS:
        sol = run_case(morph, proto, n_cycles=N_CYCLES)
        results[(morph.name, proto.name)] = sol

# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────
print("\nAll simulations complete. Generating figures ...")

FIGURE_FUNCS = [
    (plot_capacity_fade, "ms4_1_fig1_capacity_fade.png"),
    (plot_retention,     "ms4_1_fig2_retention.png"),
    (plot_sei_loss,      "ms4_1_fig3_sei_loss.png"),
    (plot_lam,           "ms4_1_fig4_lam.png"),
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
print(f"MS4.1 complete. {total_time:.1f} s total.")
print(f"Figures saved to: {OUTPUT_DIR}")
print(SEP)
print(
    "Note: SEI kinetic rate constants scaled x5 for visible fade in 200 cycles.\n"
    "      Thesis note: 'rate constants scaled by factor 5 for trend comparison'."
)
