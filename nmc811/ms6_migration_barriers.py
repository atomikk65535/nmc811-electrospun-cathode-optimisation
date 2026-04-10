"""
Mini-study 6 (Tier 1): Li+ Migration Barriers and DFT-Derived Diffusivity
==========================================================================
Literature-parameterised analysis of Li+ hopping in NMC811.
No PyBaMM required — pure numpy/matplotlib.  Runtime: <5 seconds.

Deliverables
------------
ms6_fig1_barrier_landscape.png
    Bar chart of TSH and ODH activation energies for each local TM
    environment (Kang et al. 2015), with DMC benchmark (Luo et al. 2020).

ms6_fig2_arrhenius.png
    Arrhenius D(T) curves for each TSH barrier (250-350 K), overlaid with
    muon spectroscopy benchmarks (McClelland 2023, Sheridan 2021) and the
    Chen2020 constant diffusivity.

ms6_fig3_dsoc.png
    D vs delithiation fraction x at 298 K.  Shows the TSH/ODH crossover
    model (three correlation factors) and the TSH-only approximation used
    in PyBaMM simulations.  Annotates the Chen2020 valid SOC window.

References
----------
Kang et al., JACS 137, 8364 (2015)
Luo et al., J. Phys. Chem. C (2020)
McClelland et al., Chem. Mater. 35, 4149 (2023)
Sheridan et al., J. Mater. Chem. A (2021)
Chen et al., J. Electrochem. Soc. 167, 080534 (2020)
"""

import io
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure ms6 package is importable when running from nmc811/ or elsewhere
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms6.diffusivity import (
    kB, D_HOP, NU_STAR,
    BARRIERS_TSH, BARRIERS_ODH,
    EA_DMC, EA_DMC_ERR,
    EA_TSH_NMC811, EA_ODH_NMC811,
    D_EXP_MCCLELLAND, D_EXP_SHERIDAN, T_EXP,
    D_CHEN2020,
    D_arrhenius, make_D_s_nmc811,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
print("=" * 70)
print("Mini-study 6: Li+ Migration Barriers — Literature-Parameterised")
print("=" * 70)
print()
print("Barrier data:  Kang et al. JACS 2015")
print("DMC benchmark: Luo et al. J. Phys. Chem. C 2020")
print("Exp. D_Li:     McClelland et al. Chem. Mater. 2023")
print()
print(f"  EA_TSH_NMC811 (80% Ni2+, 10% Co3+, 10% Mn4+) = {EA_TSH_NMC811:.4f} eV")
print(f"  EA_ODH_NMC811                                  = {EA_ODH_NMC811:.4f} eV")
print(f"  DMC benchmark (LiNiO2 TSH)                    = {EA_DMC:.2f} +/- {EA_DMC_ERR:.2f} eV")
print()

T_298 = 298.0
D_bare_TSH_298 = D_arrhenius(EA_TSH_NMC811, T_298)
print("Bare Arrhenius D at 298 K (TSH-only, no correlation factor):")
print(f"  D_bare = {D_bare_TSH_298:.3e} m2/s")
print()
print("With correlation factor (cf):")
for cf in [0.1, 0.01, 0.001]:
    D_cf = D_bare_TSH_298 * cf
    print(f"  cf = {cf:.3f}  ->  D = {D_cf:.2e} m2/s"
          f"   ({D_cf/D_CHEN2020:.2f}x Chen2020)")
print()
print(f"Experimental muon benchmark (McClelland 2023): {D_EXP_MCCLELLAND:.2e} m2/s")
print(f"Chen2020 constant:                             {D_CHEN2020:.2e} m2/s")
print()

# ---------------------------------------------------------------------------
# Shared style helpers
# ---------------------------------------------------------------------------
ENV_LABELS = list(BARRIERS_TSH.keys())
COLORS_TSH = ["steelblue", "cornflowerblue", "deepskyblue", "lightsteelblue"]
COLORS_ODH = ["coral",     "tomato",         "orangered",   "lightsalmon"]

CF_STYLES = {
    0.1:   ("tab:blue",   "-",  "cf = 0.1  (D ~ {:.1e} m2/s at 298 K)"),
    0.01:  ("tab:green",  "--", "cf = 0.01 (D ~ {:.1e} m2/s at 298 K)"),
    0.001: ("tab:red",    ":",  "cf = 0.001(D ~ {:.1e} m2/s at 298 K)"),
}


def save_fig(fig, fname):
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ===========================================================================
# Figure 1: Barrier landscape
# ===========================================================================
print("Plotting Figure 1: barrier landscape ...")

fig1, ax1 = plt.subplots(figsize=(8, 5))

x_pos = np.arange(len(ENV_LABELS))
bar_w = 0.35

tsh_vals = [BARRIERS_TSH[e] for e in ENV_LABELS]
odh_vals = [BARRIERS_ODH[e] for e in ENV_LABELS]

bars_tsh = ax1.bar(x_pos - bar_w / 2, tsh_vals, bar_w,
                   label="TSH (divacancy, x > 0.33)",
                   color=COLORS_TSH, edgecolor="k", linewidth=0.6)
bars_odh = ax1.bar(x_pos + bar_w / 2, odh_vals, bar_w,
                   label="ODH (single vacancy, x < 0.33)",
                   color=COLORS_ODH, edgecolor="k", linewidth=0.6)

# DMC benchmark band
ax1.axhline(EA_DMC, color="darkgreen", ls="--", lw=1.8,
            label=f"DMC benchmark LiNiO2 TSH ({EA_DMC} eV, Luo 2020)")
ax1.fill_between([-0.5, len(ENV_LABELS) - 0.5],
                 EA_DMC - EA_DMC_ERR, EA_DMC + EA_DMC_ERR,
                 color="darkgreen", alpha=0.12)

# Value labels on bars
for bar, val in zip(bars_tsh, tsh_vals):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.018,
             f"{val:.3f}", ha="center", va="bottom", fontsize=8)
for bar, val in zip(bars_odh, odh_vals):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.018,
             f"{val:.2f}", ha="center", va="bottom", fontsize=8)

ax1.set_xticks(x_pos)
ax1.set_xticklabels(ENV_LABELS, fontsize=10)
ax1.set_ylabel("Activation energy [eV]", fontsize=11)
ax1.set_title("Li+ Migration Barriers", fontsize=9)
ax1.legend(fontsize=9)
ax1.set_ylim(0, 1.15)
ax1.grid(axis="y", ls=":", alpha=0.5)

save_fig(fig1, "ms6_fig1_barrier_landscape.png")

# ===========================================================================
# Figure 2: Arrhenius D(T)
# ===========================================================================
print("Plotting Figure 2: Arrhenius D(T) ...")

T_range  = np.linspace(250, 370, 300)   # K
inv_T    = 1000.0 / T_range             # 1000/T  [K-1]
inv_T298 = 1000.0 / T_EXP              # ~3.356

fig2, ax2 = plt.subplots(figsize=(8, 5))

# TSH Arrhenius lines for each TM environment (bare, cf=1)
tsh_line_colors = ["steelblue", "royalblue", "navy", "cornflowerblue"]
for (env, Ea), col in zip(BARRIERS_TSH.items(), tsh_line_colors):
    D_vals = D_arrhenius(Ea, T_range)
    ax2.semilogy(inv_T, D_vals, color=col, lw=1.8,
                 label=f"TSH {env}  (Ea = {Ea:.3f} eV)")

# Chen2020 constant
ax2.axhline(D_CHEN2020, color="gray", ls=":", lw=2,
            label=f"Chen2020 constant ({D_CHEN2020:.0e} m2/s)")

# Experimental benchmarks at 298 K
ax2.scatter([inv_T298], [D_EXP_MCCLELLAND], marker="*", s=220,
            color="red", zorder=6,
            label=f"McClelland 2023 muon ({D_EXP_MCCLELLAND:.1e} m2/s)")
ax2.scatter([inv_T298], [D_EXP_SHERIDAN], marker="^", s=100,
            color="darkred", zorder=6,
            label=f"Sheridan 2021 muon   ({D_EXP_SHERIDAN:.1e} m2/s)")

# Annotation: gap between bare TSH and experiment
ax2.annotate("Bare Arrhenius overestimates D\n"
             "by ~3 orders vs muon experiment\n"
             "=> correlation factor needed",
             xy=(inv_T298, D_EXP_MCCLELLAND),
             xytext=(2.7, 1e-13),
             fontsize=8, color="darkred",
             arrowprops=dict(arrowstyle="->", color="darkred", lw=1.5))

ax2.set_xlabel("1000 / T  [K$^{-1}$]", fontsize=11)
ax2.set_ylabel("D  [m$^2$ s$^{-1}$]", fontsize=11)
ax2.set_title("Arrhenius D(T)", fontsize=9)

# Secondary x-axis: temperature in K
ax2_top = ax2.twiny()
T_ticks  = [250, 270, 298, 320, 350, 370]
ax2_top.set_xlim(ax2.get_xlim())
ax2_top.set_xticks([1000 / T for T in T_ticks])
ax2_top.set_xticklabels([f"{T} K" for T in T_ticks], fontsize=8)

ax2.legend(fontsize=8, loc="upper right")
ax2.set_xlim(2.5, 4.1)
ax2.grid(ls=":", alpha=0.4)

save_fig(fig2, "ms6_fig2_arrhenius.png")

# ===========================================================================
# Figure 3: D vs delithiation fraction x at 298 K
# ===========================================================================
print("Plotting Figure 3: D(SOC) at 298 K ...")

x_vals = np.linspace(0.0, 1.0, 500)   # delithiation fraction x = 1 - sto

fig3, ax3 = plt.subplots(figsize=(9, 5))

# Crossover model — three correlation factors
for cf, (col, ls, label_tmpl) in CF_STYLES.items():
    D_fn  = make_D_s_nmc811(correlation_factor=cf, use_crossover=True)
    D_arr = np.array([float(D_fn(1.0 - x, T_298)) for x in x_vals])
    label = label_tmpl.format(D_bare_TSH_298 * cf)
    ax3.semilogy(x_vals, D_arr, color=col, ls=ls, lw=2,
                 label=f"Crossover model, {label}")

# TSH-only reference line (cf=0.01, flat in x)
D_tsh_only = D_arrhenius(EA_TSH_NMC811, T_298) * 0.01
ax3.axhline(D_tsh_only, color="tab:green", ls="-.", lw=1.5, alpha=0.7,
            label=f"TSH-only (cf=0.01, used in PyBaMM): {D_tsh_only:.1e} m2/s")

# Chen2020 constant
ax3.axhline(D_CHEN2020, color="gray", ls=":", lw=2,
            label=f"Chen2020 constant: {D_CHEN2020:.0e} m2/s")

# Experimental benchmark (muon at x~1, sto~0)
ax3.scatter([0.04], [D_EXP_MCCLELLAND], marker="*", s=250,
            color="red", zorder=7,
            label=f"McClelland 2023 muon ({D_EXP_MCCLELLAND:.1e} m2/s, x~0)")

# TSH/ODH crossover marker
ax3.axvline(0.33, color="purple", ls="--", lw=1.4, alpha=0.7,
            label="TSH/ODH crossover (x = 0.33)")

# Chen2020 valid SOC window (sto 0.26 to 0.96 => x 0.04 to 0.74)
ax3.axvspan(0.04, 0.74, alpha=0.08, color="gold",
            label="Chen2020 SOC window (x = 0.04-0.74)")

ax3.set_xlabel("Delithiation fraction  x = 1 - sto", fontsize=11)
ax3.set_ylabel("D  [m$^2$ s$^{-1}$]  at 298 K", fontsize=11)
ax3.set_title("D(SOC) at 298 K", fontsize=9)

# Secondary x-axis: sto
ax3_top = ax3.twiny()
ax3_top.set_xlim(ax3.get_xlim())
sto_ticks = [0.0, 0.26, 0.5, 0.67, 0.74, 0.96, 1.0]
ax3_top.set_xticks([1.0 - s for s in sto_ticks])
ax3_top.set_xticklabels([f"{s:.2f}" for s in sto_ticks], fontsize=8)
ax3_top.set_xlabel("Stoichiometry  sto", fontsize=9)

ax3.set_ylim(1e-25, 1e-11)
ax3.legend(fontsize=8, loc="lower left")
ax3.grid(ls=":", alpha=0.4)

save_fig(fig3, "ms6_fig3_dsoc.png")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("Summary: D values at 298 K vs Chen2020")
print("=" * 70)
print(f"  {'Model':<40}  {'D [m2/s]':>12}  {'ratio to Chen2020':>18}")
print(f"  {'-'*40}  {'-'*12}  {'-'*18}")
cases = [
    ("Chen2020 constant",          D_CHEN2020),
    ("McClelland 2023 (muon exp)", D_EXP_MCCLELLAND),
    ("Bare TSH NMC811 (cf=1)",     D_bare_TSH_298),
    ("Literature TSH  cf=0.1",     D_bare_TSH_298 * 0.1),
    ("Literature TSH  cf=0.01",    D_bare_TSH_298 * 0.01),
    ("Literature TSH  cf=0.001",   D_bare_TSH_298 * 0.001),
]
for label, D_val in cases:
    print(f"  {label:<40}  {D_val:>12.3e}  {D_val/D_CHEN2020:>18.2f}")
print()
print("All figures saved to:", OUTPUT_DIR)
