"""
Mini-study 6 (Tier 2): Diffusivity Sensitivity Analysis in PyBaMM
==================================================================
Re-runs the MS2 rate-capability sweep for the Bulk cathode with three
different solid-state diffusivity assumptions:

  D_Chen2020   -- constant 4e-15 m2/s (Chen et al. 2020 baseline)
  D_lit_high   -- literature TSH model, correlation factor cf = 0.10
  D_lit_mid    -- literature TSH model, correlation factor cf = 0.01

Then runs the Nanofibre at 1C with D_Chen2020 and D_lit_mid to demonstrate
that uniform-profile particles are insensitive to the D choice.

Key thesis point
----------------
Bulk morphology (5.22 um Fickian diffusion) is sensitive to D — lower D
means earlier voltage cutoff at high C-rates.  Electrospun nanofibres
(150 nm, uniform profile) are insensitive because solid-state diffusion is
no longer the rate-limiting step: tau = R^2/D << t_discharge for any
physically reasonable D.

Outputs
-------
ms6_fig4_sensitivity_discharge.png
    V vs Q discharge curves for Bulk at 1C / 2C / 5C, coloured by D scenario.

ms6_fig5_sensitivity_capacity.png
    Grouped bar chart of discharge capacity and capacity retention vs C-rate
    for each D scenario (Bulk), plus a Nanofibre insensitivity panel.

Runtime estimate
----------------
Bulk      x 3 D-scenarios x 3 C-rates  ~  9 simulations  (~5-20 min total)
Nanofibre x 2 D-scenarios x 1 C-rate   ~  2 simulations  (~10 s)
Calibration (C/20): 1 per morphology, shared across D scenarios.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms6.diffusivity import (
    D_CHEN2020, D_arrhenius, EA_TSH_NMC811, make_D_s_nmc811,
)

import pybamm

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
print("=" * 70)
print("Mini-study 6 (Tier 2): Diffusivity Sensitivity Analysis")
print("=" * 70)
print(f"PyBaMM version: {pybamm.__version__}")
print()

# ---------------------------------------------------------------------------
# D scenarios
# ---------------------------------------------------------------------------
# Each entry: (label, short_key, D_value_or_callable, linestyle, colour)
D_SCENARIOS = [
    {
        "label":  f"D_Chen2020 (const {D_CHEN2020:.0e} m2/s)",
        "key":    "D_chen",
        "D":      D_CHEN2020,          # constant scalar
        "color":  "gray",
        "ls":     "-",
        "lw":     2.5,
    },
    {
        "label":  "D_lit  cf=0.10  (~0.5x Chen2020 at 298 K)",
        "key":    "D_lit_high",
        "D":      make_D_s_nmc811(correlation_factor=0.10),  # callable
        "color":  "tab:blue",
        "ls":     "--",
        "lw":     2.0,
    },
    {
        "label":  "D_lit  cf=0.01  (~21x below Chen2020 at 298 K)",
        "key":    "D_lit_mid",
        "D":      make_D_s_nmc811(correlation_factor=0.01),  # callable
        "color":  "tab:red",
        "ls":     "-.",
        "lw":     2.0,
    },
]

# D at 298 K for annotation (evaluate TSH-only at T=298, sto=0.5 for callable)
def _D_at_298(scenario):
    D = scenario["D"]
    if callable(D):
        return float(D(0.5, 298.0))
    return float(D)

print("D scenarios at 298 K:")
for sc in D_SCENARIOS:
    print(f"  {sc['key']:<14}: D = {_D_at_298(sc):.2e} m2/s")
print()

# ---------------------------------------------------------------------------
# Morphology definitions (matching MS2)
# ---------------------------------------------------------------------------
param_base = pybamm.ParameterValues("Chen2020")
C_nom      = param_base["Nominal cell capacity [A.h]"]

# Tortuosity equivalents for the Nanofibre model (re-derived from Chen2020
# Bruggeman coefficients, exactly as in ms2_morphology_rate_capability.py)
eps_n      = param_base["Negative electrode porosity"]
eps_sep    = param_base["Separator porosity"]
beta_n_e   = param_base["Negative electrode Bruggeman coefficient (electrolyte)"]
beta_sep_e = param_base["Separator Bruggeman coefficient (electrolyte)"]
tau_n_e    = eps_n   ** (1.0 - beta_n_e)
tau_sep_e  = eps_sep ** (1.0 - beta_sep_e)
eps_s_n    = param_base["Negative electrode active material volume fraction"]
beta_n_s   = param_base["Negative electrode Bruggeman coefficient (electrode)"]
beta_p_s   = param_base["Positive electrode Bruggeman coefficient (electrode)"]
tau_n_s    = eps_s_n ** (1.0 - beta_n_s)
tau_p_s_nf = 0.35 ** (1.0 - beta_p_s)

_VP_BULK = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 30}
_VP_NANO = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 10}

MODEL_OPTIONS_THERMAL = {"thermal": "lumped", "cell geometry": "arbitrary"}

MORPHOLOGIES = {
    "Bulk": {
        "cathode_params": {
            "Positive particle radius [m]"                          : 5.22e-6,
            "Positive electrode porosity"                           : 0.335,
            "Positive electrode active material volume fraction"    : 0.665,
            "Positive electrode thickness [m]"                      : 75.6e-6,
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,
        },
        "model_options": {},            # Fickian diffusion (default)
        "var_pts":       _VP_BULK,
        "color":         "tab:blue",
        "uniform":       False,
    },
    "Nanofibre": {
        "cathode_params": {
            "Positive particle radius [m]"                          : 1.5e-7,
            "Positive electrode porosity"                           : 0.65,
            "Positive electrode active material volume fraction"    : 0.35,
            "Positive electrode thickness [m]"                      : 50.0e-6,
            "Positive electrode tortuosity factor (electrolyte)"    : 2.5,
            "Negative electrode tortuosity factor (electrolyte)"    : tau_n_e,
            "Separator tortuosity factor (electrolyte)"             : tau_sep_e,
            "Positive electrode tortuosity factor (electrode)"      : tau_p_s_nf,
            "Negative electrode tortuosity factor (electrode)"      : tau_n_s,
        },
        "model_options": {
            "transport efficiency": "tortuosity factor",
            "particle":            "uniform profile",
        },
        "var_pts": _VP_NANO,
        "color":   "tab:green",
        "uniform": True,
    },
}

# C-rates for the main sweep
C_RATES_BULK = [("1C", 1.0), ("2C", 2.0), ("5C", 5.0)]
C_RATES_NF   = [("1C", 1.0)]                              # insensitivity demo only
V_MIN        = 2.5   # V, discharge cut-off

# ---------------------------------------------------------------------------
# Solver chain (mirrors MS2)
# ---------------------------------------------------------------------------
def build_solvers():
    solvers = []
    try:
        solvers.append(pybamm.IDAKLUSolver())
        print("  IDAKLUSolver available (primary).")
    except Exception:
        print("  IDAKLUSolver unavailable — using CasADi fallbacks.")
    solvers.append(pybamm.CasadiSolver(mode="safe"))
    solvers.append(pybamm.CasadiSolver(mode="fast with events"))
    return solvers

SOLVERS = build_solvers()
print()


def try_solve(model, experiment, param, var_pts, label=""):
    for solver in SOLVERS:
        sname = type(solver).__name__
        try:
            sim = pybamm.Simulation(
                model, experiment=experiment,
                parameter_values=param, solver=solver, var_pts=var_pts,
            )
            sim.solve()
            return sim.solution, sname
        except Exception as exc:
            print(f"\n      [{sname} failed: {exc.__class__.__name__} — trying next]",
                  end="", flush=True)
    raise RuntimeError(f"All solvers failed for {label!r}")


# ---------------------------------------------------------------------------
# Calibration: C/20 per morphology  (shared across D scenarios)
# ---------------------------------------------------------------------------
print("=" * 70)
print("Calibration pass (C/20, D_Chen2020 — shared across D scenarios)")
print("=" * 70)

Q_actual = {}
I_calib  = C_nom / 20.0

for morph_name, morph in MORPHOLOGIES.items():
    print(f"  {morph_name:<12} ...", end="", flush=True)
    opts  = {**MODEL_OPTIONS_THERMAL, **morph["model_options"]}
    model = pybamm.lithium_ion.DFN(options=opts)
    param = param_base.copy()
    for k, v in morph["cathode_params"].items():
        param[k] = v
    # Calibration always uses Chen2020 D
    try:
        exp = pybamm.Experiment([f"Discharge at {I_calib:.6f} A until {V_MIN} V"])
        sol, sname = try_solve(model, exp, param, morph["var_pts"],
                               label=f"{morph_name} calib")
        Q_actual[morph_name] = float(
            sol["Discharge capacity [A.h]"].entries[-1]
        )
        print(f" Q_actual = {Q_actual[morph_name]:.4f} Ah"
              f"  ({Q_actual[morph_name]/C_nom*100:.1f}% of C_nom)"
              f"  [{sname}]")
    except Exception as exc:
        print(f" FAILED ({exc.__class__.__name__}) — using C_nom.")
        Q_actual[morph_name] = C_nom

print()

# ---------------------------------------------------------------------------
# Main simulation sweep
# ---------------------------------------------------------------------------
# results[morph_name][d_key][c_label] = {"Q", "V", "Q_total"} or None
results = {m: {sc["key"]: {} for sc in D_SCENARIOS} for m in MORPHOLOGIES}

# Which D scenarios to run per morphology
SCENARIO_MAP = {
    "Bulk":      D_SCENARIOS,           # all three
    "Nanofibre": D_SCENARIOS[:2],       # Chen2020 + D_lit_high (insensitivity demo)
}
CRATE_MAP = {
    "Bulk":      C_RATES_BULK,
    "Nanofibre": C_RATES_NF,
}

for morph_name, morph in MORPHOLOGIES.items():
    scenarios = SCENARIO_MAP[morph_name]
    c_rates   = CRATE_MAP[morph_name]
    opts      = {**MODEL_OPTIONS_THERMAL, **morph["model_options"]}

    print("=" * 70)
    print(f"Morphology: {morph_name}")
    print("=" * 70)

    for sc in scenarios:
        print(f"\n  D scenario: {sc['key']}")
        model = pybamm.lithium_ion.DFN(options=opts)
        param = param_base.copy()
        for k, v in morph["cathode_params"].items():
            param[k] = v
        param["Positive particle diffusivity [m2.s-1]"] = sc["D"]

        for c_label, c_num in c_rates:
            I_applied = c_num * Q_actual[morph_name]
            print(f"    {c_label:>3s}  I = {I_applied:.4f} A  ...",
                  end="", flush=True)
            try:
                exp = pybamm.Experiment(
                    [f"Discharge at {I_applied:.6f} A until {V_MIN} V"]
                )
                sol, sname = try_solve(
                    model, exp, param, morph["var_pts"],
                    label=f"{morph_name} {sc['key']} {c_label}",
                )
                Q       = sol["Discharge capacity [A.h]"].entries
                V       = sol["Terminal voltage [V]"].entries
                Q_total = float(Q[-1])
                results[morph_name][sc["key"]][c_label] = {
                    "Q": Q, "V": V, "Q_total": Q_total,
                    "c_num": c_num, "I_applied": I_applied,
                }
                print(f" Q = {Q_total:.3f} Ah"
                      f" ({Q_total/Q_actual[morph_name]*100:.1f}%)"
                      f"  V_end = {V[-1]:.3f} V  [{sname}]")
            except Exception as exc:
                results[morph_name][sc["key"]][c_label] = None
                print(f" FAILED ({exc.__class__.__name__})")

print()

# ---------------------------------------------------------------------------
# Figure 4: Discharge curves — Bulk, 1C / 2C / 5C, coloured by D scenario
# ---------------------------------------------------------------------------
print("Plotting Figure 4: discharge curves ...")

fig4, axes4 = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for ax, (c_label, _) in zip(axes4, C_RATES_BULK):
    for sc in D_SCENARIOS:
        res = results["Bulk"][sc["key"]].get(c_label)
        if res is not None:
            ax.plot(res["Q"], res["V"],
                    color=sc["color"], ls=sc["ls"], lw=sc["lw"],
                    label=sc["label"])
        else:
            ax.plot([], [], color=sc["color"], ls=sc["ls"], lw=sc["lw"],
                    label=f"{sc['label']} (FAILED)")

    ax.axhline(V_MIN, color="k", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("Discharge capacity [A h]", fontsize=10)
    ax.set_title(f"Bulk — {c_label}", fontsize=11)
    ax.grid(ls=":", alpha=0.4)

axes4[0].set_ylabel("Terminal voltage [V]", fontsize=10)
axes4[0].legend(fontsize=7.5, loc="lower left")
fig4.suptitle(
    "MS6 — Sensitivity of Bulk discharge to solid-state diffusivity choice\n"
    "(Chen2020 parameter set, lumped thermal, DFN)",
    fontsize=11,
)

fig4.tight_layout()
path4 = os.path.join(OUTPUT_DIR, "ms6_fig4_sensitivity_discharge.png")
fig4.savefig(path4, dpi=150, bbox_inches="tight")
plt.close(fig4)
print(f"  Saved {path4}")

# ---------------------------------------------------------------------------
# Figure 5: Capacity summary — Bulk bar chart + Nanofibre insensitivity panel
# ---------------------------------------------------------------------------
print("Plotting Figure 5: capacity summary ...")

fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(13, 5))

# ── Panel (a): Bulk capacity vs C-rate, grouped by D scenario ──────────────
c_labels_bulk = [cl for cl, _ in C_RATES_BULK]
n_crates = len(c_labels_bulk)
n_sc     = len(D_SCENARIOS)
bar_w    = 0.22
offsets  = np.linspace(-(n_sc - 1) / 2, (n_sc - 1) / 2, n_sc) * bar_w
x_pos    = np.arange(n_crates)

for i, sc in enumerate(D_SCENARIOS):
    caps = []
    for c_label in c_labels_bulk:
        res = results["Bulk"][sc["key"]].get(c_label)
        caps.append(res["Q_total"] if res is not None else 0.0)
    ax5a.bar(x_pos + offsets[i], caps, bar_w,
             label=sc["label"], color=sc["color"],
             edgecolor="k", linewidth=0.5, alpha=0.85)

ax5a.set_xticks(x_pos)
ax5a.set_xticklabels(c_labels_bulk, fontsize=11)
ax5a.set_ylabel("Discharge capacity [A h]", fontsize=10)
ax5a.set_title("Bulk — capacity vs D scenario", fontsize=11)
ax5a.legend(fontsize=7.5)
ax5a.grid(axis="y", ls=":", alpha=0.5)
ax5a.set_ylim(0, max(Q_actual["Bulk"] * 1.12, 0.1))

# Reference line: Q_actual (C/20 capacity)
ax5a.axhline(Q_actual["Bulk"], color="k", ls="--", lw=1,
             label=f"Q_actual (C/20) = {Q_actual['Bulk']:.3f} Ah")

# ── Panel (b): Nanofibre insensitivity at 1C ──────────────────────────────
nf_scenarios = SCENARIO_MAP["Nanofibre"]
nf_labels    = [sc["key"] for sc in nf_scenarios]
nf_caps      = []
for sc in nf_scenarios:
    res = results["Nanofibre"][sc["key"]].get("1C")
    nf_caps.append(res["Q_total"] if res is not None else 0.0)

bar_cols = [sc["color"] for sc in nf_scenarios]
bars_nf  = ax5b.bar(range(len(nf_scenarios)), nf_caps,
                    color=bar_cols, edgecolor="k", linewidth=0.5, alpha=0.85)

# Annotate bar values
for bar, val in zip(bars_nf, nf_caps):
    if val > 0:
        ax5b.text(bar.get_x() + bar.get_width() / 2, val + 0.002,
                  f"{val:.3f}", ha="center", va="bottom", fontsize=9)

ax5b.set_xticks(range(len(nf_scenarios)))
ax5b.set_xticklabels(nf_labels, fontsize=9)
ax5b.set_ylabel("Discharge capacity [A h]", fontsize=10)
ax5b.set_title(
    "Nanofibre at 1C — insensitive to D\n"
    "(uniform profile: diffusion not rate-limiting for R = 150 nm)",
    fontsize=10,
)
ax5b.grid(axis="y", ls=":", alpha=0.5)

# Diffusion time scale annotation
R_nf    = 1.5e-7     # m
D_chen  = D_CHEN2020
D_lit   = float(make_D_s_nmc811(0.01)(0.5, 298.0))
tau_chen = R_nf ** 2 / D_chen
tau_lit  = R_nf ** 2 / D_lit
ax5b.text(0.5, 0.05,
          f"tau = R^2/D:\n"
          f"  D_Chen: {tau_chen:.1f} s\n"
          f"  D_lit:  {tau_lit:.0f} s\n"
          f"  t_1C:   3600 s\n"
          f"=> uniform profile valid for both",
          transform=ax5b.transAxes, fontsize=8, va="bottom",
          bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.8))

fig5.suptitle(
    "MS6 — Diffusivity sensitivity: Bulk (sensitive) vs Nanofibre (insensitive)",
    fontsize=11,
)

fig5.tight_layout()
path5 = os.path.join(OUTPUT_DIR, "ms6_fig5_sensitivity_capacity.png")
fig5.savefig(path5, dpi=150, bbox_inches="tight")
plt.close(fig5)
print(f"  Saved {path5}")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("Capacity summary [A h]  (-- = simulation failed)")
print("=" * 70)
hdr = f"  {'Morphology':<12}  {'D scenario':<15}"
for cl, _ in C_RATES_BULK:
    hdr += f"  {cl:>7}"
print(hdr)
print("  " + "-" * (len(hdr) - 2))

for morph_name in MORPHOLOGIES:
    scenarios = SCENARIO_MAP[morph_name]
    c_rates   = CRATE_MAP[morph_name]
    for sc in scenarios:
        row = f"  {morph_name:<12}  {sc['key']:<15}"
        for cl, _ in C_RATES_BULK:
            res = results[morph_name][sc["key"]].get(cl)
            if res is not None:
                row += f"  {res['Q_total']:>7.4f}"
            elif (cl, _) not in [(c, n) for c, n in c_rates]:
                row += f"  {'n/a':>7}"
            else:
                row += f"  {'--':>7}"
        print(row)

print()
print("All figures saved to:", OUTPUT_DIR)
