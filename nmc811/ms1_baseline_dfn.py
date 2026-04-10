"""
Mini-study 1: Baseline DFN model validation against published NMC811 data
==========================================================================
LG M50 cell  |  Chen2020 parameter set  |  PyBaMM DFN model

Reference
---------
Chen, Brosa Planella, O'Regan et al.
"Development of Experimental Techniques for Parameterization of Multi-scale
Lithium-ion Battery Models."
J. Electrochem. Soc. 167, 080534 (2020).

Outputs (saved to nmc811/outputs/)
-----------------------------------
ms1_fig1_discharge_curves.png     — terminal voltage vs. capacity (1C and C/20)
ms1_fig2_electrolyte_conc.png     — electrolyte concentration profile at ~50 % SOC
ms1_fig3_cathode_potential.png    — positive electrode solid-phase potential at ~50 % SOC
ms1_fig4_voltage_components.png   — voltage-loss breakdown for 1C discharge
"""

import io
import os
import sys

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # non-interactive backend: saves to file without needing a display
import matplotlib.pyplot as plt
import numpy as np

import pybamm

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Model and parameters ────────────────────────────────────────────────────
model = pybamm.lithium_ion.DFN()
param = pybamm.ParameterValues("Chen2020")

C_nom = param["Nominal cell capacity [A.h]"]  # 5 Ah for LG M50

# Print the key cathode parameters from Chen2020 for reference
print("=" * 60)
print("Chen2020 cathode parameters (NMC811 positive electrode)")
print("=" * 60)
print(f"  Positive particle radius        : {param['Positive particle radius [m]'] * 1e6:.2f} um")
print(f"  Positive electrode porosity     : {param['Positive electrode porosity']}")
print(f"  Active-material volume fraction : {param['Positive electrode active material volume fraction']}")
print(f"  Positive particle diffusivity   : {param['Positive particle diffusivity [m2.s-1]']:.2e} m2 s-1")
print(f"  Bruggeman exponent (electrolyte): {param['Positive electrode Bruggeman coefficient (electrolyte)']}")
print(f"  Positive electrode thickness    : {param['Positive electrode thickness [m]'] * 1e6:.1f} um")
print(f"  Nominal cell capacity           : {C_nom} A h")
print()

# Electrode thicknesses (needed for dimensional x-axis in profile plots)
L_n = param["Negative electrode thickness [m]"]
L_s = param["Separator thickness [m]"]
L_p = param["Positive electrode thickness [m]"]
L_total = L_n + L_s + L_p

# ── 2. Run simulations ─────────────────────────────────────────────────────────
simulations = {}

for label, c_rate_str in [("1C", "1C"), ("C/20", "0.05C")]:
    print(f"Running {label} discharge ... ", end="", flush=True)
    exp = pybamm.Experiment([f"Discharge at {c_rate_str} until 2.5 V"])
    sim = pybamm.Simulation(model, experiment=exp, parameter_values=param)
    sim.solve()
    sol = sim.solution
    Q_total = sol["Discharge capacity [A.h]"].entries[-1]
    V_final = sol["Terminal voltage [V]"].entries[-1]
    print(f"done.  Q = {Q_total:.3f} A h ({Q_total / C_nom * 100:.1f} %),  V_final = {V_final:.3f} V")
    simulations[label] = {"sim": sim, "sol": sol}

# ── 3. Figure 1: Terminal voltage vs. discharge capacity ──────────────────────
fig1, ax1 = plt.subplots(figsize=(7, 4.5))
colours = {"1C": "tab:blue", "C/20": "tab:orange"}

for label, d in simulations.items():
    sol = d["sol"]
    V = sol["Terminal voltage [V]"].entries
    Q = sol["Discharge capacity [A.h]"].entries
    ax1.plot(Q, V, label=label, color=colours[label], lw=2)

ax1.set_xlabel("Discharge capacity (A h)")
ax1.set_ylabel("Terminal voltage (V)")
ax1.set_title("DFN Validation — LG M50", fontsize=9)
ax1.legend(title="C-rate")
ax1.set_xlim(left=0)
ax1.set_ylim([2.45, 4.25])
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
out1 = os.path.join(OUTPUT_DIR, "ms1_fig1_discharge_curves.png")
fig1.savefig(out1, dpi=150)
plt.close(fig1)
print(f"\nSaved {out1}")

# ── 4. Find ~50 % SOC time index in the 1C solution ──────────────────────────
sol_1C = simulations["1C"]["sol"]
Q_arr = sol_1C["Discharge capacity [A.h]"].entries
Q_half = Q_arr[-1] / 2.0
t_idx_50 = int(np.argmin(np.abs(Q_arr - Q_half)))
t_50 = sol_1C.t[t_idx_50]
print(f"\n50 % SOC at index {t_idx_50}:  t = {t_50:.1f} s,  Q = {Q_arr[t_idx_50]:.3f} A h")

# ── 5. Figure 2: Electrolyte concentration profile at ~50 % SOC ───────────────
c_e_proc = sol_1C["Electrolyte concentration [mol.m-3]"]
# .entries has shape (n_x, n_t); columns correspond to sol_1C.t
c_e_profile = c_e_proc.entries[:, t_idx_50]
n_x = len(c_e_profile)
x_um = np.linspace(0, L_total * 1e6, n_x)  # dimensional µm, linearly spaced nodes

fig2, ax2 = plt.subplots(figsize=(7, 4.5))
ax2.plot(x_um, c_e_profile, color="tab:blue", lw=2, label=f"t = {t_50:.0f} s (~50 % SOC)")
ax2.axhline(1000, color="gray", ls="--", lw=1.8, label="Initial (1000 mol m⁻³)")

# Mark region boundaries
for x_boundary in [L_n * 1e6, (L_n + L_s) * 1e6]:
    ax2.axvline(x_boundary, color="k", ls=":", lw=1.5, alpha=0.5)

# Region labels (unused variable removed; labels positioned relative to data max)
ax2.text(L_n * 1e6 / 2,                max(c_e_profile) * 1.005, "Neg.", ha="center", fontsize=8, color="0.4")
ax2.text((L_n + L_s / 2) * 1e6,        max(c_e_profile) * 1.005, "Sep.", ha="center", fontsize=8, color="0.4")
ax2.text((L_n + L_s + L_p / 2) * 1e6, max(c_e_profile) * 1.005, "Pos.", ha="center", fontsize=8, color="0.4")

ax2.set_xlabel("Cell thickness (µm)")
ax2.set_ylabel("Electrolyte concentration (mol m⁻³)")
ax2.set_title("Electrolyte Concentration at ~50 % SOC", fontsize=9)
ax2.legend()
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "ms1_fig2_electrolyte_conc.png")
fig2.savefig(out2, dpi=150)
plt.close(fig2)
print(f"Saved {out2}")

# ── 6. Figure 3: Positive electrode solid-phase potential at ~50 % SOC ────────
phi_p_proc = sol_1C["Positive electrode potential [V]"]
phi_p_profile = phi_p_proc.entries[:, t_idx_50]
n_xp = len(phi_p_profile)
# Positive electrode spans from (L_n + L_s) to L_total
x_p_um = np.linspace(0, L_p * 1e6, n_xp)  # 0 = separator | L_p = current collector

fig3, ax3 = plt.subplots(figsize=(6, 4.5))
ax3.plot(x_p_um, phi_p_profile, color="tab:red", lw=2)
ax3.set_xlabel("Position in positive electrode (µm)")
ax3.set_ylabel("Solid-phase potential φ_s (V)")
ax3.set_title("Positive Electrode Potential at ~50 % SOC", fontsize=9)
ax3.grid(True, alpha=0.3)
# Annotate the potential drop across the electrode
delta_phi = phi_p_profile[-1] - phi_p_profile[0]
ax3.annotate(
    f"Δφ = {delta_phi * 1e3:.2f} mV",
    xy=(x_p_um[-1], phi_p_profile[-1]),
    xytext=(x_p_um[int(n_xp * 0.5)], phi_p_profile[0] + delta_phi * 0.5),
    arrowprops=dict(arrowstyle="->", color="gray"),
    fontsize=9,
    color="gray",
)
fig3.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "ms1_fig3_cathode_potential.png")
fig3.savefig(out3, dpi=150)
plt.close(fig3)
print(f"Saved {out3}")

# ── 7. Figure 4: Voltage-loss breakdown (1C discharge) ────────────────────────
fig4, ax4 = plt.subplots(figsize=(9, 4.5))
simulations["1C"]["sim"].plot_voltage_components(ax=ax4, show_plot=False)
ax4.set_title("Voltage-loss Breakdown", fontsize=9)
fig4.tight_layout()
out4 = os.path.join(OUTPUT_DIR, "ms1_fig4_voltage_components.png")
fig4.savefig(out4, dpi=150)
plt.close(fig4)
print(f"Saved {out4}")

# ── 8. Final summary ──────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Mini-study 1 complete — key results")
print("=" * 60)
for label, d in simulations.items():
    sol = d["sol"]
    Q_total = sol["Discharge capacity [A.h]"].entries[-1]
    print(f"  {label:>5s}  capacity = {Q_total:.3f} A h  ({Q_total / C_nom * 100:.1f} % of nominal {C_nom} A h)")

print(f"\n  1C electrolyte concentration at 50 % SOC:")
print(f"    min = {c_e_profile.min():.1f}  mol m-3  (depletion side)")
print(f"    max = {c_e_profile.max():.1f}  mol m-3  (accumulation side)")
print(f"    gradient = {(c_e_profile.max() - c_e_profile.min()):.1f}  mol m-3  across cell")
print(f"\n  1C solid-phase potential drop across cathode at 50 % SOC:")
print(f"    dphi_s = {(phi_p_profile[-1] - phi_p_profile[0]) * 1e3:.2f} mV")
print(f"\n  Plots saved to: {OUTPUT_DIR}")
print()
print("  Validation target: reproduce Chen2020 Fig. 5 discharge curves.")
print("  Pitfall note: Chen2020 is a full cell. For cathode-only studies")
print("  (Mini-studies 2–4), switch to half-cell mode with:")
print('    options={"working electrode": "positive"}')
