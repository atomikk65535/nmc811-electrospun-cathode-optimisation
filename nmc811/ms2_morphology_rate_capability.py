"""
Mini-study 2: Morphology-dependent parameter mapping for three cathode architectures
=====================================================================================
LG M50 cell  |  Chen2020 base parameter set  |  PyBaMM DFN model

Three NMC811 cathode morphologies are compared:
  - Bulk         : slurry-cast, micron-scale particles, Bruggeman transport (exp 1.5)
  - Nanoparticle : ~100 nm particles, intermediate porosity,  Bruggeman (exp 1.8)
  - Nanofibre    : electrospun, high porosity, explicit tortuosity-factor transport

Morphology parameter table:
  +-------------------------------------------+-----------+--------------+-----------+
  | Parameter                                 | Bulk      | Nanoparticle | Nanofibre |
  +-------------------------------------------+-----------+--------------+-----------+
  | Positive particle radius                  | 5.22 um   | 100 nm       | 150 nm*   |
  | Positive electrode porosity               | 0.335     | 0.45         | 0.65      |
  | Active material volume fraction           | 0.665     | 0.55         | 0.35      |
  | Positive electrode thickness              | 75.6 um   | 50 um        | 50 um     |
  | Transport efficiency model                | Bruggeman | Bruggeman    | tau factor|
  | Bruggeman exponent (electrolyte)          | 1.5       | 1.8          | -         |
  | Tortuosity factor                         | -         | -            | 2.5       |
  | Particle diffusion model                  | Fickian   | uniform      | uniform   |
  | Mesh r_p points                           | 30        | 10           | 10        |
  +-------------------------------------------+-----------+--------------+-----------+
  * R_eff = 1.5 * R_fibre(100 nm) — corrects spherical surface area to cylindrical

Thermal model: lumped (single ODE for cell temperature).
  Chen2020 thermal parameters: Cp, k_eff, h, A_cool.
  Self-heating is significant at >=2C; isothermal assumption materially
  understates high-rate capacity, especially for Bulk (large-particle diffusion
  is strongly temperature-dependent).

C-rate calibration:
  C/20 (I = C_nom/20 A) run first per morphology to find Q_actual.
  Main sweep uses I = c_num * Q_actual so C-rates are morphology-referenced.

Outputs (saved to nmc811/outputs/)
-----------------------------------
ms2_fig1_discharge_curves.png       -- V vs Q for each morphology at all C-rates
ms2_fig2_rate_capability.png        -- absolute capacity vs C-rate (+ ORegan2022)
ms2_fig3_capacity_retention.png     -- normalised retention (+ ORegan2022)
ms2_fig4_param_summary.png          -- bar charts of key cathode parameters
ms2_fig5_electrolyte_profiles.png   -- c_e(x) at 2C and 5C (~50% SOC or cutoff)
ms2_fig6_tortuosity_sensitivity.png -- nanofibre tau sweep at 5C and 10C
ms2_fig7_bruggeman_sensitivity.png  -- nanoparticle beta sweep at 5C
"""

import io
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pybamm

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Thermal model: applied to ALL DFN instantiations ──────────────────────────
# Lumped thermal adds one ODE for cell temperature.  Chen2020 already carries
# the required parameters (Cp, heat transfer coefficient, cooling area, etc.).
MODEL_OPTIONS_THERMAL = {"thermal": "lumped", "cell geometry": "arbitrary"}


# ── Solver and solution utilities ──────────────────────────────────────────────

def build_solvers():
    """IDAKLUSolver preferred; CasadiSolver safe/fast-with-events as fallbacks."""
    solvers = []
    try:
        solvers.append(pybamm.IDAKLUSolver())
        print("  IDAKLUSolver available — primary solver.")
    except Exception:
        print("  IDAKLUSolver not available — using CasadiSolver only.")
    solvers.append(pybamm.CasadiSolver(mode="safe"))
    solvers.append(pybamm.CasadiSolver(mode="fast with events"))
    return solvers


def try_solve(model, experiment, param, var_pts, label=""):
    """Try solvers in order. Returns (solution, solver_name). Raises on exhaustion."""
    for solver in SOLVERS:
        sname = type(solver).__name__
        try:
            sim = pybamm.Simulation(
                model, experiment=experiment, parameter_values=param,
                solver=solver, var_pts=var_pts,
            )
            sim.solve()
            return sim.solution, sname
        except Exception as exc:
            print(f"\n      [{sname} failed: {exc.__class__.__name__} — trying next]",
                  end="", flush=True)
    raise RuntimeError(f"All {len(SOLVERS)} solvers failed for {label!r}")


def get_sol_info(sol):
    """Extract (T_final_celsius, termination_string) from a solution."""
    T_final = None
    for _tvar in ("X-averaged cell temperature [K]",
                  "Volume-averaged cell temperature [K]",
                  "Cell temperature [K]"):
        try:
            T_final = float(sol[_tvar].entries[-1]) - 273.15
            break
        except Exception:
            pass
    try:
        termination = sol.termination if sol.termination else None
    except AttributeError:
        termination = None
    return T_final, termination


def annotate_bars(ax, bars, values, fmt, log_scale=False):
    for bar, val in zip(bars, values):
        y = val * 1.6 if log_scale else val + 0.015
        ax.text(bar.get_x() + bar.get_width() / 2, y, fmt.format(val),
                ha="center", va="bottom", fontsize=9)


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ── 1. Base parameters ─────────────────────────────────────────────────────────
param_base = pybamm.ParameterValues("Chen2020")
C_nom = param_base["Nominal cell capacity [A.h]"]

print("=" * 70)
print("Mini-study 2: Morphology-dependent rate capability")
print("=" * 70)
print(f"PyBaMM version:  {pybamm.__version__}")
print(f"Base parameters: Chen2020  |  C_nom = {C_nom} A h")
print(f"Thermal model:   lumped (single-temperature ODE, T0 = 25 °C)")
print(f"Voltage cutoff:  2.5 V")
print(f"Particle model:  Fickian (Bulk) | Uniform profile (Nanoparticle, Nanofibre)")
print(f"Temperature:     initial 25 °C, evolves self-consistently with heat generation")
print()

SOLVERS = build_solvers()
print(f"Primary solver:  {type(SOLVERS[0]).__name__}")
print()

# ── Tortuosity equivalents for nanofibre model ────────────────────────────────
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
tau_p_s_nf = 0.35    ** (1.0 - beta_p_s)

print("Tortuosity equivalents for nanofibre model:")
print(f"  Liquid: neg. eps={eps_n:.3f} beta={beta_n_e:.1f}=>tau={tau_n_e:.3f}"
      f"  |  sep. eps={eps_sep:.3f} beta={beta_sep_e:.1f}=>tau={tau_sep_e:.3f}")
print(f"  Solid:  neg. eps_s={eps_s_n:.3f} beta={beta_n_s:.1f}=>tau={tau_n_s:.3f}"
      f"  |  pos. eps_s=0.350 beta={beta_p_s:.1f}=>tau={tau_p_s_nf:.3f}")
print()

# ── 2. Morphology specifications ───────────────────────────────────────────────
_VP_NANO = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 10}
_VP_BULK = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 30}

MORPHOLOGIES = {
    "Bulk": {
        "color": "tab:blue", "linestyle": "-", "marker": "o",
        "cathode_params": {
            "Positive particle radius [m]":                           5.22e-6,
            "Positive electrode porosity":                            0.335,
            "Positive electrode active material volume fraction":     0.665,
            "Positive electrode thickness [m]":                       75.6e-6,
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,
        },
        "model_options": {},
        "var_pts": _VP_BULK,
    },
    "Nanoparticle": {
        "color": "tab:orange", "linestyle": "--", "marker": "s",
        "cathode_params": {
            "Positive particle radius [m]":                           1.0e-7,
            "Positive electrode porosity":                            0.45,
            "Positive electrode active material volume fraction":     0.55,
            "Positive electrode thickness [m]":                       50.0e-6,
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.8,
        },
        "model_options": {"particle": "uniform profile"},
        "var_pts": _VP_NANO,
    },
    "Nanofibre": {
        "color": "tab:green", "linestyle": "-.", "marker": "^",
        "cathode_params": {
            "Positive particle radius [m]":                                 1.5e-7,
            "Positive electrode porosity":                                  0.65,
            "Positive electrode active material volume fraction":           0.35,
            "Positive electrode thickness [m]":                             50.0e-6,
            "Positive electrode tortuosity factor (electrolyte)":           2.5,
            "Negative electrode tortuosity factor (electrolyte)":           tau_n_e,
            "Separator tortuosity factor (electrolyte)":                    tau_sep_e,
            "Positive electrode tortuosity factor (electrode)":             tau_p_s_nf,
            "Negative electrode tortuosity factor (electrode)":             tau_n_s,
        },
        "model_options": {
            "transport efficiency": "tortuosity factor",
            "particle": "uniform profile",
        },
        "var_pts": _VP_NANO,
    },
}

print("Mesh resolution per morphology:")
for morph_name, morph_cfg in MORPHOLOGIES.items():
    print(f"  {morph_name}: {morph_cfg['var_pts']}")
print()

C_RATES = [("C/5", 0.2), ("C/2", 0.5), ("1C", 1.0), ("2C", 2.0), ("5C", 5.0)]

# ── 3. Calibration pass ────────────────────────────────────────────────────────
I_calib = C_nom / 20.0
print("── Calibration pass (C/20 relative to C_nom) " + "─" * 26)
print(f"   I_calib = {I_calib:.4f} A")
print()

Q_actual = {}

for morph_name, morph_cfg in MORPHOLOGIES.items():
    print(f"  {morph_name:<15} ...", end="", flush=True)
    opts  = {**MODEL_OPTIONS_THERMAL, **morph_cfg["model_options"]}
    model = pybamm.lithium_ion.DFN(options=opts)
    param = param_base.copy()
    for key, val in morph_cfg["cathode_params"].items():
        param[key] = val
    try:
        exp = pybamm.Experiment([f"Discharge at {I_calib:.6f} A until 2.5 V"])
        sol, sname = try_solve(model, exp, param, morph_cfg["var_pts"],
                               label=f"{morph_name} calib")
        Q_actual[morph_name] = float(sol["Discharge capacity [A.h]"].entries[-1])
        T_final, termination = get_sol_info(sol)
        T_str = f"  T_final={T_final:.1f}°C" if T_final is not None else ""
        term_str = f"  [{termination}]" if termination else ""
        print(f" Q_actual={Q_actual[morph_name]:.4f} Ah"
              f" ({Q_actual[morph_name]/C_nom*100:.1f}% of C_nom)"
              f"  [{sname}]{T_str}{term_str}")
    except Exception as exc:
        print(f" FAILED ({exc.__class__.__name__}). Falling back to C_nom.")
        Q_actual[morph_name] = C_nom

print()

# ── 4. Main simulation sweep ───────────────────────────────────────────────────
results = {}

for morph_name, morph_cfg in MORPHOLOGIES.items():
    print(f"── {morph_name} {'─'*(55-len(morph_name))}")
    opts  = {**MODEL_OPTIONS_THERMAL, **morph_cfg["model_options"]}
    model = pybamm.lithium_ion.DFN(options=opts)
    param = param_base.copy()
    for key, val in morph_cfg["cathode_params"].items():
        param[key] = val
    results[morph_name] = {}

    for c_label, c_num in C_RATES:
        I_applied = c_num * Q_actual[morph_name]
        I_nominal  = c_num * C_nom
        print(f"  {c_label:>4s}  I={I_applied:.4f} A (vs {I_nominal:.4f} A nom)  ...",
              end="", flush=True)
        try:
            exp = pybamm.Experiment([f"Discharge at {I_applied:.6f} A until 2.5 V"])
            sol, sname = try_solve(model, exp, param, morph_cfg["var_pts"],
                                   label=f"{morph_name} {c_label}")
            Q   = sol["Discharge capacity [A.h]"].entries
            V   = sol["Terminal voltage [V]"].entries
            Q_total = float(Q[-1])
            T_final, termination = get_sol_info(sol)
            results[morph_name][c_label] = {
                "Q": Q, "V": V, "Q_total": Q_total,
                "I_applied": I_applied, "c_num": c_num,
                "sol": sol, "T_final": T_final,
            }
            T_str    = f"  T={T_final:.1f}°C" if T_final is not None else ""
            term_str = f"  [{termination}]"    if termination           else ""
            print(f" done [{sname}].  Q={Q_total:.3f} Ah"
                  f" ({Q_total/Q_actual[morph_name]*100:.1f}%)"
                  f"  V_end={V[-1]:.3f} V{T_str}{term_str}")
        except Exception as exc:
            print(f" ALL SOLVERS FAILED ({exc.__class__.__name__})")
            results[morph_name][c_label] = None

    print()

# ── 5. ORegan2022 comparison (Bulk only) ───────────────────────────────────────
# ORegan2022 describes the same LG M50 cell with SOC/temperature-dependent
# transport. No cathode_params overrides needed.  Currents are from the
# Chen2020 calibration (Q_actual["Bulk"]) to keep the comparison fair.
print("── ORegan2022 comparison (Bulk only) " + "─" * 34)
_VP_OREGAN = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 40}
results_oregan = {}
param_oregan   = None

try:
    param_oregan = pybamm.ParameterValues("ORegan2022")
    print(f"  ORegan2022 loaded.  Mesh: {_VP_OREGAN}")
    opts_oregan  = {**MODEL_OPTIONS_THERMAL}
    model_oregan = pybamm.lithium_ion.DFN(options=opts_oregan)

    for c_label, c_num in C_RATES:
        I_applied = c_num * Q_actual["Bulk"]   # same absolute current as Chen2020 Bulk
        I_nominal  = c_num * C_nom
        print(f"  {c_label:>4s}  I={I_applied:.4f} A  ...", end="", flush=True)
        try:
            exp = pybamm.Experiment([f"Discharge at {I_applied:.6f} A until 2.5 V"])
            sol, sname = try_solve(model_oregan, exp, param_oregan, _VP_OREGAN,
                                   label=f"ORegan2022 {c_label}")
            Q   = sol["Discharge capacity [A.h]"].entries
            V   = sol["Terminal voltage [V]"].entries
            Q_total = float(Q[-1])
            T_final, termination = get_sol_info(sol)
            results_oregan[c_label] = {
                "Q": Q, "V": V, "Q_total": Q_total,
                "I_applied": I_applied, "sol": sol, "T_final": T_final,
            }
            T_str    = f"  T={T_final:.1f}°C" if T_final is not None else ""
            term_str = f"  [{termination}]"    if termination           else ""
            print(f" done [{sname}].  Q={Q_total:.3f} Ah"
                  f" ({Q_total/Q_actual['Bulk']*100:.1f}%)"
                  f"  V_end={V[-1]:.3f} V{T_str}{term_str}")
        except Exception as exc:
            print(f" FAILED ({exc.__class__.__name__})")
            results_oregan[c_label] = None

except Exception as exc:
    print(f"  ORegan2022 not available or failed to load: {exc.__class__.__name__}: {exc}")
    print("  Skipping ORegan2022 comparison.")

print()

# ── 6. Figure 1: Discharge curves ─────────────────────────────────────────────
c_rate_colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(C_RATES)))
fig1, axes1   = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for ax, (morph_name, morph_cfg) in zip(axes1, MORPHOLOGIES.items()):
    for i, (c_label, _) in enumerate(C_RATES):
        res = results[morph_name].get(c_label)
        if res is not None:
            ax.plot(res["Q"], res["V"], color=c_rate_colors[i], lw=2, label=c_label)
    ax.set_title(morph_name, fontsize=9, fontweight="bold", color=morph_cfg["color"])
    ax.set_xlabel("Discharge capacity (A h)")
    ax.set_xlim(left=0)
    ax.set_ylim([2.45, 4.35])
    ax.grid(True, alpha=0.3)
    ax.legend(title="C-rate", fontsize=9, loc="lower left")

axes1[0].set_ylabel("Terminal voltage (V)")
fig1.suptitle(
    "Discharge Curves: Bulk, Nanoparticle, and Nanofibre NMC811",
    fontsize=9, fontweight="bold",
)
out1 = os.path.join(OUTPUT_DIR, "ms2_fig1_discharge_curves.png")
save_fig(fig1, out1)

# ── 7. Figure 2: Rate capability — absolute capacity (+ ORegan2022) ───────────
fig2, ax2 = plt.subplots(figsize=(8, 5))

for morph_name, morph_cfg in MORPHOLOGIES.items():
    rates, caps = [], []
    for c_label, c_num in C_RATES:
        res = results[morph_name].get(c_label)
        if res is not None:
            rates.append(c_num)
            caps.append(res["Q_total"])
    if rates:
        ax2.plot(rates, caps, color=morph_cfg["color"], marker=morph_cfg["marker"],
                 linestyle=morph_cfg["linestyle"], lw=2, ms=8, label=morph_name)

if results_oregan:
    rates_or, caps_or = [], []
    for c_label, c_num in C_RATES:
        res = results_oregan.get(c_label)
        if res is not None:
            rates_or.append(c_num)
            caps_or.append(res["Q_total"])
    if rates_or:
        ax2.plot(rates_or, caps_or, color="tab:red", marker="d", linestyle=":",
                 lw=2, ms=8, label="Bulk (ORegan2022)")

ax2.set_xscale("log")
ax2.set_xlabel("C-rate")
ax2.set_ylabel("Delivered capacity (A h)")
ax2.set_title("Rate Capability: Delivered Capacity", fontsize=9)
ax2.set_xticks([c[1] for c in C_RATES])
ax2.set_xticklabels([c[0] for c in C_RATES])
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3, which="both")
out2 = os.path.join(OUTPUT_DIR, "ms2_fig2_rate_capability.png")
save_fig(fig2, out2)

# ── 8. Figure 3: Capacity retention (+ ORegan2022) ────────────────────────────
fig3, ax3 = plt.subplots(figsize=(8, 5))

for morph_name, morph_cfg in MORPHOLOGIES.items():
    ref = results[morph_name].get("C/5")
    if ref is None:
        continue
    Q_ref = ref["Q_total"]
    rates, retention = [], []
    for c_label, c_num in C_RATES:
        res = results[morph_name].get(c_label)
        if res is not None:
            rates.append(c_num)
            retention.append(res["Q_total"] / Q_ref * 100.0)
    if rates:
        ax3.plot(rates, retention, color=morph_cfg["color"], marker=morph_cfg["marker"],
                 linestyle=morph_cfg["linestyle"], lw=2, ms=8, label=morph_name)

if results_oregan:
    ref_or = results_oregan.get("C/5")
    if ref_or is not None:
        Q_ref_or = ref_or["Q_total"]
        rates_or, ret_or = [], []
        for c_label, c_num in C_RATES:
            res = results_oregan.get(c_label)
            if res is not None:
                rates_or.append(c_num)
                ret_or.append(res["Q_total"] / Q_ref_or * 100.0)
        if rates_or:
            ax3.plot(rates_or, ret_or, color="tab:red", marker="d", linestyle=":",
                     lw=2, ms=8, label="Bulk (ORegan2022)")

ax3.axhline(80, color="gray", ls="--", lw=1.8, alpha=0.8, label="80 % threshold")
ax3.set_xscale("log")
ax3.set_xlabel("C-rate")
ax3.set_ylabel("Capacity retention (% of C/5)")
ax3.set_title("Rate Capability: Capacity Retention", fontsize=9)
ax3.set_xticks([c[1] for c in C_RATES])
ax3.set_xticklabels([c[0] for c in C_RATES])
ax3.set_ylim([0, 108])
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3, which="both")
out3 = os.path.join(OUTPUT_DIR, "ms2_fig3_capacity_retention.png")
save_fig(fig3, out3)

# ── 9. Figure 4: Cathode parameter bars ───────────────────────────────────────
fig4, axes4 = plt.subplots(1, 3, figsize=(13, 4.5))
morph_names = list(MORPHOLOGIES.keys())
bar_colors  = [MORPHOLOGIES[m]["color"] for m in morph_names]

radii_nm = [MORPHOLOGIES[m]["cathode_params"]["Positive particle radius [m]"] * 1e9
            for m in morph_names]
bars_A = axes4[0].bar(morph_names, radii_nm, color=bar_colors, edgecolor="k", lw=0.8)
axes4[0].set_yscale("log")
axes4[0].set_ylabel("Radius (nm)")
axes4[0].set_title("Effective particle radius\n(log scale)", fontsize=9)
annotate_bars(axes4[0], bars_A, radii_nm, "{:.0f} nm", log_scale=True)

porosities = [MORPHOLOGIES[m]["cathode_params"]["Positive electrode porosity"]
              for m in morph_names]
bars_B = axes4[1].bar(morph_names, porosities, color=bar_colors, edgecolor="k", lw=0.8)
axes4[1].set_ylim([0, 0.85])
axes4[1].set_ylabel("Porosity (-)")
axes4[1].set_title("Positive electrode porosity", fontsize=9)
annotate_bars(axes4[1], bars_B, porosities, "{:.3f}")

amvf = [MORPHOLOGIES[m]["cathode_params"]["Positive electrode active material volume fraction"]
        for m in morph_names]
bars_C = axes4[2].bar(morph_names, amvf, color=bar_colors, edgecolor="k", lw=0.8)
axes4[2].set_ylim([0, 0.85])
axes4[2].set_ylabel("Volume fraction (-)")
axes4[2].set_title("Active material volume fraction", fontsize=9)
annotate_bars(axes4[2], bars_C, amvf, "{:.3f}")

fig4.suptitle("Cathode Morphology Parameter Comparison",
              fontsize=9, fontweight="bold")
out4 = os.path.join(OUTPUT_DIR, "ms2_fig4_param_summary.png")
save_fig(fig4, out4)

# ── 10. Figure 5: Electrolyte profiles at 2C and 5C ───────────────────────────
def extract_ce_profile(res, Q_ref_half, morph_name, c_rate_label):
    """Return (x_um, c_e, label_suffix) at ~50% SOC or last timestep before cutoff."""
    if res is None:
        return None, None, None
    sol, Q, Q_total = res["sol"], res["Q"], res["Q_total"]
    if Q_total < Q_ref_half:
        idx          = -2
        pct_soc      = Q_total / (Q_ref_half * 2) * 100
        label_suffix = f"(at cutoff, {pct_soc:.0f}% SOC)"
    else:
        idx          = int(np.argmin(np.abs(Q - Q_ref_half)))
        label_suffix = "(~50% SOC)"
    try:
        x_raw   = sol["x [m]"].entries
        c_e_raw = sol["Electrolyte concentration [mol.m-3]"].entries
        x_um    = (x_raw[:, idx] if x_raw.ndim == 2 else x_raw) * 1e6
        c_e     = c_e_raw[:, idx]
        return x_um, c_e, label_suffix
    except Exception as exc:
        print(f"  Fig5: extraction failed for {morph_name} {c_rate_label}: {exc}")
        return None, None, None


fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

for ax, c_rate_label in zip(axes5, ["2C", "5C"]):
    for morph_name, morph_cfg in MORPHOLOGIES.items():
        res     = results[morph_name].get(c_rate_label)
        x_um, c_e, suffix = extract_ce_profile(
            res, Q_actual[morph_name] / 2.0, morph_name, c_rate_label)
        if x_um is None:
            continue
        ax.plot(x_um, c_e, color=morph_cfg["color"], linestyle=morph_cfg["linestyle"],
                lw=2, label=f"{morph_name} {suffix}")

    ax.axhspan(0, 100, alpha=0.12, color="red", zorder=0,
               label="Transport collapse (c$_e$ < 100 mol m$^{-3}$)")
    ax.axhline(0,    color="black", ls=":",  lw=1.0, alpha=0.6)
    ax.axhline(1000, color="gray",  ls="--", lw=1.2, alpha=0.8,
               label="Initial c$_e$ = 1000 mol m$^{-3}$")
    ax.set_xlabel("Position x (µm)")
    ax.set_ylabel("Electrolyte concentration (mol m$^{-3}$)")
    ax.set_title(f"Electrolyte profiles at {c_rate_label}\n"
                 "C-rates referenced to each morphology's own capacity")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3)

fig5.suptitle("Electrolyte Concentration Profile: 2C vs 5C",
              fontsize=9, fontweight="bold")
out5 = os.path.join(OUTPUT_DIR, "ms2_fig5_electrolyte_profiles.png")
save_fig(fig5, out5)

# ── 11. Tortuosity sensitivity sweep (nanofibre, 5C and 10C) ──────────────────
TAU_SWEEP = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]

Q_ref_nf_entry = results["Nanofibre"].get("C/5")
Q_ref_nf       = Q_ref_nf_entry["Q_total"] if Q_ref_nf_entry is not None else None
nf_cfg         = MORPHOLOGIES["Nanofibre"]

# tau=2.5 is at index 2 in TAU_SWEEP; physically plausible range (tau<=3) is indices 0–3
_TAU_PLAUSIBLE_XMAX = 3   # index of tau=3.0
_TAU_BASELINE_IDX   = 2   # index of tau=2.5


def run_tau_point(tau_val, I_applied, c_rate_label):
    opts  = {**MODEL_OPTIONS_THERMAL, **nf_cfg["model_options"]}
    model = pybamm.lithium_ion.DFN(options=opts)
    param = param_base.copy()
    for key, val in nf_cfg["cathode_params"].items():
        param[key] = val
    param["Positive electrode tortuosity factor (electrolyte)"] = tau_val

    print(f"  tau={tau_val:<5}  I={I_applied:.4f} A  ...", end="", flush=True)
    try:
        exp = pybamm.Experiment([f"Discharge at {I_applied:.6f} A until 2.5 V"])
        sol, sname = try_solve(model, exp, param, nf_cfg["var_pts"],
                               label=f"NF tau={tau_val} {c_rate_label}")
        Q_total  = float(sol["Discharge capacity [A.h]"].entries[-1])
        T_final, termination = get_sol_info(sol)
        ret      = Q_total / Q_ref_nf * 100.0 if Q_ref_nf else float("nan")
        T_str    = f"  T={T_final:.1f}°C" if T_final is not None else ""
        term_str = f"  [{termination}]"    if termination           else ""
        print(f" done [{sname}].  Q={Q_total:.3f} Ah  ret={ret:.1f}%{T_str}{term_str}")
        return {"Q_total": Q_total, "retention": ret}
    except Exception as exc:
        print(f" ALL SOLVERS FAILED ({exc.__class__.__name__})")
        return None


print("── Tortuosity sensitivity sweep (Nanofibre) " + "─" * 27)
if Q_ref_nf:
    print(f"   C/5 reference = {Q_ref_nf:.4f} A h")

I_5C_nf  = 5.0  * Q_actual["Nanofibre"]
I_10C_nf = 10.0 * Q_actual["Nanofibre"]

print(f"\n  5C sweep  (I = {I_5C_nf:.4f} A)")
tau_results_5c  = [run_tau_point(t, I_5C_nf,  "5C")  for t in TAU_SWEEP]

print(f"\n  10C sweep (I = {I_10C_nf:.4f} A)")
tau_results_10c = [run_tau_point(t, I_10C_nf, "10C") for t in TAU_SWEEP]
print()

failed_5c  = [TAU_SWEEP[i] for i, r in enumerate(tau_results_5c)  if r is None]
failed_10c = [TAU_SWEEP[i] for i, r in enumerate(tau_results_10c) if r is None]
if failed_5c:
    print(f"  NOTE: 5C failed for tau = {failed_5c}")
if failed_10c:
    print(f"  NOTE: 10C failed for tau = {failed_10c}")
print()

# ── 12. Figure 6: Tortuosity sensitivity (1×2, with plausibility annotation) ──
def _caps(lst): return [r["Q_total"]   if r else float("nan") for r in lst]
def _rets(lst): return [r["retention"] if r else float("nan") for r in lst]

fig6, axes6 = plt.subplots(1, 2, figsize=(14, 5))
x_pos = np.arange(len(TAU_SWEEP))

for ax, tau_res_list, I_val, cr_label in [
    (axes6[0], tau_results_5c,  I_5C_nf,  "5C"),
    (axes6[1], tau_results_10c, I_10C_nf, "10C"),
]:
    ax_r = ax.twinx()

    ax_r.bar(x_pos, _caps(tau_res_list), width=0.5, color="tab:green", alpha=0.3,
             label="Capacity (A h)", zorder=1)
    ax.plot(x_pos, _rets(tau_res_list), "o-", color="tab:green", lw=2, ms=7,
            label="Retention (% of C/5)", zorder=2)
    ax.axhline(80, color="gray", ls="--", lw=1.0, alpha=0.7,
               label="80% threshold", zorder=2)

    # Physically plausible range (tau 1.5–3.0 = indices 0–3)
    ax.axvspan(-0.5, _TAU_PLAUSIBLE_XMAX + 0.5, alpha=0.10, color="blue", zorder=0,
               label="Physically plausible (ε=0.65)")
    ax.axvline(_TAU_BASELINE_IDX, color="blue", ls=":", lw=1.2, alpha=0.6,
               label="Baseline τ = 2.5", zorder=3)
    ax.text(_TAU_PLAUSIBLE_XMAX + 0.7, 5,
            "τ > 3: computational\nexploration only\n(not achievable at ε=0.65)",
            fontsize=8, color="gray", va="bottom")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"τ={t}" for t in TAU_SWEEP], rotation=45, ha="right")
    ax.set_xlabel("Positive electrode tortuosity factor τ")
    ax.set_ylabel("Capacity retention (% of C/5)", color="tab:green")
    ax_r.set_ylabel("Delivered capacity (A h)", color="tab:green")
    ax.tick_params(axis="y", labelcolor="tab:green")
    ax_r.tick_params(axis="y", labelcolor="tab:green")
    ax.set_ylim([0, 110])
    ax.set_title(f"{cr_label} sweep  (I = {I_val:.3f} A)")
    ax.grid(True, alpha=0.3)

    handles_l, labels_l = ax.get_legend_handles_labels()
    handles_r, labels_r = ax_r.get_legend_handles_labels()
    ax.legend(handles_l + handles_r, labels_l + labels_r, fontsize=8,
              loc="upper right")

fig6.suptitle("Nanofibre Tortuosity Sensitivity",
              fontsize=9, fontweight="bold")
out6 = os.path.join(OUTPUT_DIR, "ms2_fig6_tortuosity_sensitivity.png")
save_fig(fig6, out6)

# ── 13. Bruggeman exponent sensitivity sweep (nanoparticle, 5C) ───────────────
BETA_SWEEP = [1.5, 1.6, 1.7, 1.8, 1.9, 2.0]

Q_ref_np_entry = results["Nanoparticle"].get("C/5")
Q_ref_np       = Q_ref_np_entry["Q_total"] if Q_ref_np_entry is not None else None
np_cfg         = MORPHOLOGIES["Nanoparticle"]
I_5C_np        = 5.0 * Q_actual["Nanoparticle"]

# Indices for Figure 7 annotations
_BETA_SPHERE_IDX   = 0   # beta=1.5 (original Bruggeman for spheres)
_BETA_BASELINE_IDX = 3   # beta=1.8 (current default)

print("── Bruggeman sensitivity sweep (Nanoparticle, 5C) " + "─" * 21)
_q_ref_np_str = f"{Q_ref_np:.4f}" if Q_ref_np else "N/A"
print(f"   I_5C = {I_5C_np:.4f} A  |  C/5 reference = {_q_ref_np_str} A h")
print()

beta_results = []

for beta_val in BETA_SWEEP:
    opts  = {**MODEL_OPTIONS_THERMAL, **np_cfg["model_options"]}
    model = pybamm.lithium_ion.DFN(options=opts)
    param = param_base.copy()
    for key, val in np_cfg["cathode_params"].items():
        param[key] = val
    param["Positive electrode Bruggeman coefficient (electrolyte)"] = beta_val

    print(f"  beta={beta_val:.1f}  I={I_5C_np:.4f} A  ...", end="", flush=True)
    try:
        exp = pybamm.Experiment([f"Discharge at {I_5C_np:.6f} A until 2.5 V"])
        sol, sname = try_solve(model, exp, param, np_cfg["var_pts"],
                               label=f"NP beta={beta_val} 5C")
        Q_total  = float(sol["Discharge capacity [A.h]"].entries[-1])
        T_final, termination = get_sol_info(sol)
        ret      = Q_total / Q_ref_np * 100.0 if Q_ref_np else float("nan")
        T_str    = f"  T={T_final:.1f}°C" if T_final is not None else ""
        term_str = f"  [{termination}]"    if termination           else ""
        print(f" done [{sname}].  Q={Q_total:.3f} Ah  ret={ret:.1f}%{T_str}{term_str}")
        beta_results.append({"Q_total": Q_total, "retention": ret})
    except Exception as exc:
        print(f" ALL SOLVERS FAILED ({exc.__class__.__name__})")
        beta_results.append(None)

print()

# ── 14. Figure 7: Bruggeman sensitivity ───────────────────────────────────────
fig7, ax7a = plt.subplots(figsize=(8, 5))
ax7b = ax7a.twinx()

x_pos_b = np.arange(len(BETA_SWEEP))
caps_b   = [r["Q_total"]   if r else float("nan") for r in beta_results]
rets_b   = [r["retention"] if r else float("nan") for r in beta_results]

ax7b.bar(x_pos_b, caps_b, width=0.5, color="tab:orange", alpha=0.3,
         label="Capacity (A h)", zorder=1)
ax7a.plot(x_pos_b, rets_b, "o-", color="tab:orange", lw=2, ms=8,
          label="Retention (% of C/5)", zorder=2)
ax7a.axhline(80, color="gray", ls="--", lw=1.0, alpha=0.7,
             label="80% threshold", zorder=2)

# Physical annotations
ax7a.axvspan(-0.5, len(BETA_SWEEP) - 0.5, alpha=0.06, color="tab:orange", zorder=0,
             label="Literature range for NMC (1.5–2.0)")
ax7a.axvline(_BETA_SPHERE_IDX, color="gray", ls="--", lw=1.2, alpha=0.7,
             label="β = 1.5 (spherical packing, original Bruggeman)", zorder=3)
ax7a.axvline(_BETA_BASELINE_IDX, color="tab:orange", ls=":", lw=1.5, alpha=0.8,
             label="β = 1.8 (baseline)", zorder=3)

ax7a.set_xticks(x_pos_b)
ax7a.set_xticklabels([f"β={b}" for b in BETA_SWEEP])
ax7a.set_xlabel("Positive electrode Bruggeman exponent β")
ax7a.set_ylabel("Capacity retention (% of C/5)", color="tab:orange")
ax7b.set_ylabel("Delivered capacity (A h)", color="tab:orange")
ax7a.tick_params(axis="y", labelcolor="tab:orange")
ax7b.tick_params(axis="y", labelcolor="tab:orange")
ax7a.set_ylim([0, 110])
ax7a.set_title(f"Nanoparticle Bruggeman exponent sensitivity (5C discharge)\n"
               f"I = {I_5C_np:.3f} A (5 × Q_actual_nanoparticle)")
ax7a.grid(True, alpha=0.3)

handles_a, labels_a = ax7a.get_legend_handles_labels()
handles_b, labels_b = ax7b.get_legend_handles_labels()
ax7a.legend(handles_a + handles_b, labels_a + labels_b, fontsize=9, loc="lower left")

out7 = os.path.join(OUTPUT_DIR, "ms2_fig7_bruggeman_sensitivity.png")
save_fig(fig7, out7)

# ── 15. Summary tables ─────────────────────────────────────────────────────────
c_labels = [c[0] for c in C_RATES]
col_w = 9

print()
print("=" * 70)
print("Mini-study 2 complete — rate capability summary")
print("=" * 70)

# Table 1: Calibrated capacities
print(f"\nCalibrated capacities (C/20 discharge):")
print(f"  {'Morphology':<15}  {'Q_actual (A h)':>14}  {'C_nom (A h)':>11}  {'Ratio':>7}")
print("  " + "-" * 52)
for morph_name in MORPHOLOGIES:
    q = Q_actual[morph_name]
    print(f"  {morph_name:<15}  {q:>14.4f}  {C_nom:>11.1f}  {q/C_nom:>7.3f}")

# Table 2: Current comparison
print(f"\nApplied currents — corrected A / nominal A:")
print(f"  {'Morphology':<15}" + "".join(f"{c:>{col_w+2}}" for c in c_labels))
print("  " + "-" * (15 + (col_w + 2) * len(C_RATES)))
for morph_name in MORPHOLOGIES:
    row = f"  {morph_name:<15}"
    for c_label, c_num in C_RATES:
        cell = f"{c_num*Q_actual[morph_name]:.2f}/{c_num*C_nom:.1f}"
        row += f" {cell:>{col_w+1}}"
    print(row)

# Table 3: Absolute capacity
print(f"\n{'Morphology':<15}" + "".join(f"{c:>{col_w}}" for c in c_labels) + "  (A h)")
print("-" * (15 + col_w * len(C_RATES) + 6))
for morph_name in MORPHOLOGIES:
    row = f"{morph_name:<15}"
    for c_label, _ in C_RATES:
        res = results[morph_name].get(c_label)
        row += f" {res['Q_total']:>{col_w-1}.3f}" if res else f" {'N/A':>{col_w-1}}"
    print(row)

# Table 4: Retention
print(f"\n{'Morphology':<15}" + "".join(f"{c:>{col_w}}" for c in c_labels) + "  (% of C/5)")
print("-" * (15 + col_w * len(C_RATES) + 10))
for morph_name in MORPHOLOGIES:
    ref   = results[morph_name].get("C/5")
    Q_ref = ref["Q_total"] if ref else None
    row   = f"{morph_name:<15}"
    for c_label, _ in C_RATES:
        res = results[morph_name].get(c_label)
        if res and Q_ref:
            row += f" {res['Q_total']/Q_ref*100:>{col_w-1}.1f}"
        else:
            row += f" {'N/A':>{col_w-1}}"
    print(row)

# Table 5: ORegan2022 vs Chen2020 Bulk comparison
if results_oregan:
    print(f"\nORegan2022 vs Chen2020 Bulk comparison (same applied current):")
    print(f"  {'C-rate':<8}  {'Chen2020 (Ah)':>13}  {'ORegan2022 (Ah)':>15}  {'Diff %':>8}")
    print("  " + "-" * 50)
    for c_label, _ in C_RATES:
        r_c = results["Bulk"].get(c_label)
        r_o = results_oregan.get(c_label)
        q_c = r_c["Q_total"] if r_c else None
        q_o = r_o["Q_total"] if r_o else None
        if q_c and q_o:
            diff = (q_o - q_c) / q_c * 100
            print(f"  {c_label:<8}  {q_c:>13.3f}  {q_o:>15.3f}  {diff:>+8.1f}%")
        elif q_c:
            print(f"  {c_label:<8}  {q_c:>13.3f}  {'N/A':>15}  {'N/A':>8}")
        else:
            print(f"  {c_label:<8}  {'N/A':>13}  {'N/A':>15}  {'N/A':>8}")

# Table 6: Tortuosity sweep
print(f"\nTortuosity sweep (Nanofibre):")
print(f"  {'tau':<7}{'5C ret%':>10}{'5C Ah':>9}{'10C ret%':>10}{'10C Ah':>9}")
print("  " + "-" * 45)
for i, tau_val in enumerate(TAU_SWEEP):
    r5, r10 = tau_results_5c[i], tau_results_10c[i]
    s5  = f"  {r5['retention']:>7.1f}  {r5['Q_total']:>7.3f}"   if r5  else f"  {'FAIL':>7}  {'FAIL':>7}"
    s10 = f"  {r10['retention']:>7.1f}  {r10['Q_total']:>7.3f}" if r10 else f"  {'FAIL':>7}  {'FAIL':>7}"
    print(f"  {tau_val:<7}{s5}{s10}")

# Table 7: Bruggeman sweep
print(f"\nBruggeman sweep (Nanoparticle, 5C):")
print(f"  {'beta':<7}{'Retention%':>12}{'Capacity Ah':>13}")
print("  " + "-" * 32)
for i, beta_val in enumerate(BETA_SWEEP):
    r = beta_results[i]
    if r:
        print(f"  {beta_val:<7}  {r['retention']:>9.1f}  {r['Q_total']:>10.3f}")
    else:
        print(f"  {beta_val:<7}  {'FAIL':>9}  {'FAIL':>10}")

# Physics notes
D_s = 4e-15
print()
print("Key physics — solid-state diffusion timescales (t_diff = R² / D_s):")
print(f"  D_s = {D_s:.0e} m²/s  (Chen2020 reference)")
for morph_name, morph_cfg in MORPHOLOGIES.items():
    R = morph_cfg["cathode_params"]["Positive particle radius [m]"]
    print(f"  {morph_name:<15}  R={R*1e9:6.0f} nm  t_diff={R**2/D_s:.4f} s")

print()
print("Transport efficiency (electrolyte, positive electrode):")
for morph_name in ["Bulk", "Nanoparticle"]:
    eps  = MORPHOLOGIES[morph_name]["cathode_params"]["Positive electrode porosity"]
    beta = MORPHOLOGIES[morph_name]["cathode_params"]["Positive electrode Bruggeman coefficient (electrolyte)"]
    print(f"  {morph_name:<15}  eps={eps:.3f}  beta={beta}  eff={eps**beta:.3f}")
eps_nf  = MORPHOLOGIES["Nanofibre"]["cathode_params"]["Positive electrode porosity"]
tau_nf  = MORPHOLOGIES["Nanofibre"]["cathode_params"]["Positive electrode tortuosity factor (electrolyte)"]
print(f"  {'Nanofibre':<15}  eps={eps_nf:.3f}  tau={tau_nf}   eff={eps_nf/tau_nf:.3f}")

print()
print(f"  Plots saved to: {OUTPUT_DIR}")

# ── 16. Model assumptions and known limitations ────────────────────────────────
print()
print("[Model assumptions & known limitations]")
print("  - Lumped thermal model (single cell temperature; no spatial thermal gradients)")
print("  - Chen2020 validated to 1.5C only; results above this are extrapolation")
print("  - Spherical particle geometry (nanofibre is cylindrical in reality)")
print("  - Solid-state diffusion in nanofibre modelled via uniform profile (R²/Ds << 1)")
print("  - Constant transference number t+ = 0.2594")
print("  - Monodisperse particle sizes per morphology")
print("  - No contact resistance, SEI growth, or mechanical degradation")
print("  - Nanofibre surface area corrected via R_eff = 1.5 × R_fibre")
print("  - ORegan2022 comparison uses Chen2020-calibrated currents for fair comparison")
print("  - Tortuosity values τ > 3 included for computational exploration only")
print("    (not physically achievable at ε = 0.65 for any known electrode morphology)")
print()
