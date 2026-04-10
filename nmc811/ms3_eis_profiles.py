"""
Mini-study 3: EIS fingerprinting and concentration-profile analysis
====================================================================
NMC811 electrospun cathode project  |  Chen2020 base parameter set

Two objectives
--------------
1. EIS frequency sweep (1 mHz – 10 kHz) for Bulk / Nanoparticle / Nanofibre
   using SPMe with options={"surface form": "differential"} at 50 % SOC.
   Tries: (a) pybammeis package, (b) built-in pybamm.EISSimulation, (c) skip.
   Install hint if missing:  pip install pybammeis

2. Internal concentration and potential profiles at 1C / ~50 % SOC
   from a DFN time-domain discharge simulation.
   - Electrolyte concentration  c_e(x)  – full cell domain
   - Positive particle surface concentration  c_s,surf(x)  – positive electrode
   - Positive electrode potential  φ_s(x)  – positive electrode

Outputs  (saved to nmc811/outputs/)
------------------------------------
ms3_fig1_nyquist.png          — Nyquist plot (−Im Z vs Re Z) all morphologies
ms3_fig2_bode.png             — Bode plot (|Z| magnitude and phase)
ms3_fig3_electrolyte_conc.png — c_e(x) at 1C / 50 % SOC overlay
ms3_fig4_surface_conc.png     — c_s,surf(x) in positive electrode, 1C / 50 % SOC
ms3_fig5_solid_potential.png  — φ_s(x) in positive electrode, 1C / 50 % SOC

Morphology parameter table  (identical to MS2):
  +------------------------------------------+-----------+--------------+-----------+
  | Parameter                                | Bulk      | Nanoparticle | Nanofibre |
  +------------------------------------------+-----------+--------------+-----------+
  | Positive particle radius                 | 5.22 µm   | 100 nm       | 150 nm*   |
  | Positive electrode porosity              | 0.335     | 0.45         | 0.65      |
  | Active material volume fraction          | 0.665     | 0.55         | 0.35      |
  | Positive electrode thickness             | 75.6 µm   | 50 µm        | 50 µm     |
  | Transport efficiency model               | Bruggeman | Bruggeman    | tau factor|
  | Bruggeman exponent (electrolyte)         | 1.5       | 1.8          | —         |
  | Tortuosity factor (electrolyte)          | —         | —            | 2.5       |
  +------------------------------------------+-----------+--------------+-----------+
  * R_eff = 1.5 × R_fibre (100 nm) – corrects spherical to cylindrical surface area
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

EIS_FREQUENCIES = np.logspace(-3, 4, 50)   # Hz: 1 mHz → 10 kHz
EIS_SOC = 0.5

# ── Base parameters ───────────────────────────────────────────────────────────
print("=" * 70)
print("Mini-study 3: EIS fingerprinting and concentration-profile analysis")
print("=" * 70)
print(f"PyBaMM version: {pybamm.__version__}")

param_base = pybamm.ParameterValues("Chen2020")
C_nom = param_base["Nominal cell capacity [A.h]"]
print(f"Base param set: Chen2020  |  C_nom = {C_nom} A·h")
print()

# Precomputed fixed geometry and reference values (morphology-independent)
_L_N_UM   = float(param_base["Negative electrode thickness [m]"]) * 1e6   # µm
_L_S_UM   = float(param_base["Separator thickness [m]"])           * 1e6
_C_E0     = param_base["Initial concentration in electrolyte [mol.m-3]"]
_C_S_MAX  = float(param_base["Maximum concentration in positive electrode [mol.m-3]"])

# Tortuosity equivalents (Bruggeman → tau) for regions not overridden by nanofibre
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
tau_p_s_nf = 0.35    ** (1.0 - beta_p_s)   # nanofibre eps_s = 0.35

print("Tortuosity equivalents (Bruggeman → tau) for nanofibre model:")
print(f"  Liquid: neg eps={eps_n:.3f} β={beta_n_e:.1f} → τ={tau_n_e:.3f}")
print(f"          sep eps={eps_sep:.3f} β={beta_sep_e:.1f} → τ={tau_sep_e:.3f}")
print(f"  Solid:  neg eps_s={eps_s_n:.3f} β={beta_n_s:.1f} → τ={tau_n_s:.3f}")
print(f"          pos eps_s=0.350 β={beta_p_s:.1f} → τ={tau_p_s_nf:.3f}")
print()

# EIS base param: initial concentrations set to EIS_SOC once, reused for all morphologies
try:
    _param_eis_base = param_base.set_initial_state(EIS_SOC, inplace=False)
    _EIS_SOC_LABEL  = f"{EIS_SOC*100:.0f} % SOC"
    print(f"EIS operating point: {_EIS_SOC_LABEL} (via set_initial_state)")
except Exception as e:
    _param_eis_base = param_base
    _EIS_SOC_LABEL  = "initial conditions (~100 % SOC)"
    print(f"set_initial_state failed ({type(e).__name__}) — EIS will run at {_EIS_SOC_LABEL}")
print()

# ── Mesh resolutions ─────────────────────────────────────────────────────────
_VP_NANO = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 10}
_VP_BULK = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 30}

# ── Morphology specifications  (same structure as MS2) ───────────────────────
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
            "Positive particle radius [m]":                              1.5e-7,
            "Positive electrode porosity":                               0.65,
            "Positive electrode active material volume fraction":        0.35,
            "Positive electrode thickness [m]":                          50.0e-6,
            "Positive electrode tortuosity factor (electrolyte)":        2.5,
            "Negative electrode tortuosity factor (electrolyte)":        tau_n_e,
            "Separator tortuosity factor (electrolyte)":                 tau_sep_e,
            "Positive electrode tortuosity factor (electrode)":          tau_p_s_nf,
            "Negative electrode tortuosity factor (electrode)":          tau_n_s,
        },
        "model_options": {
            "transport efficiency": "tortuosity factor",
            "particle": "uniform profile",
        },
        "var_pts": _VP_NANO,
    },
}


# ── Parameter builder ─────────────────────────────────────────────────────────
def build_param(morph_name, base=None):
    """Copy base (default: param_base) and apply morphology cathode_params."""
    param = (base or param_base).copy()
    for key, val in MORPHOLOGIES[morph_name]["cathode_params"].items():
        param[key] = val
    return param


# ── Solver setup ──────────────────────────────────────────────────────────────
_solvers = []
try:
    _solvers.append(pybamm.IDAKLUSolver())
    print("  IDAKLUSolver available — primary solver.")
except Exception:
    print("  IDAKLUSolver not available.")
_solvers.append(pybamm.CasadiSolver(mode="safe"))
_solvers.append(pybamm.CasadiSolver(mode="fast with events"))
print()


def try_solve(model, experiment, param, var_pts, label=""):
    """Try each solver in priority order. Return (solution, solver_name)."""
    for solver in _solvers:
        sname = type(solver).__name__
        try:
            sim = pybamm.Simulation(
                model, experiment=experiment, parameter_values=param,
                solver=solver, var_pts=var_pts,
            )
            sim.solve()
            return sim.solution, sname
        except Exception:
            print(f"\n    [{sname} failed — trying next]", end="", flush=True)
    raise RuntimeError(f"All solvers failed for {label!r}")


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1  ·  EIS SIMULATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def try_eis_one_morphology(morph_name):
    """
    Attempt EIS for a morphology at _EIS_SOC_LABEL operating point.
    Priority: (1) pybammeis, (2) pybamm built-in EISSimulation.
    Returns (frequencies_Hz, Z_complex_ohm) or None.
    """
    # Start from the SOC-adjusted base so the Jacobian is linearised at EIS_SOC
    param = build_param(morph_name, base=_param_eis_base)
    opts  = {"thermal": "isothermal", "surface form": "differential",
             **MORPHOLOGIES[morph_name]["model_options"]}
    vpts  = MORPHOLOGIES[morph_name]["var_pts"]

    for ModelClass, mname in [(pybamm.lithium_ion.SPMe, "SPMe"),
                               (pybamm.lithium_ion.DFN,  "DFN")]:
        try:
            model = ModelClass(options=opts)
        except Exception as e:
            print(f"    [{mname} build failed: {e}]")
            continue

        # ── Attempt A: pybammeis ─────────────────────────────────────────────
        try:
            import pybammeis
            Z = pybammeis.EISSimulation(model, parameter_values=param,
                                        var_pts=vpts).solve(EIS_FREQUENCIES)
            print(f"    {morph_name} [{mname}, pybammeis] at {_EIS_SOC_LABEL}: OK")
            return EIS_FREQUENCIES, np.asarray(Z)
        except ImportError:
            print("    pybammeis not installed — trying pybamm built-in EIS")
        except Exception as e:
            print(f"    pybammeis failed [{mname}]: {type(e).__name__}: {e}")

        # ── Attempt B: pybamm built-in EISSimulation ─────────────────────────
        try:
            Z = pybamm.EISSimulation(model, parameter_values=param,
                                     var_pts=vpts).solve(EIS_FREQUENCIES)
            print(f"    {morph_name} [{mname}, pybamm built-in] at {_EIS_SOC_LABEL}: OK")
            return EIS_FREQUENCIES, np.asarray(Z)
        except AttributeError:
            print("    pybamm.EISSimulation not found in this version")
        except Exception as e:
            print(f"    pybamm EIS failed [{mname}]: {type(e).__name__}: {e}")

    print(f"    {morph_name} EIS: all methods exhausted — skipping")
    return None


def run_all_eis():
    print("── EIS Simulations " + "─" * 51)
    print(f"   Frequency range: {EIS_FREQUENCIES[0]:.0e} – {EIS_FREQUENCIES[-1]:.0e} Hz"
          f"  ({len(EIS_FREQUENCIES)} points)")
    print(f"   Model: SPMe (primary) | DFN (fallback)"
          f"  |  surface form: differential, thermal: isothermal")
    print(f"   Operating point: {_EIS_SOC_LABEL}")
    print()
    results = {}
    for name in MORPHOLOGIES:
        print(f"  {name}:")
        r = try_eis_one_morphology(name)
        if r is not None:
            results[name] = r
    print()
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2  ·  INTERNAL PROFILES  (DFN  1C  ~50 % SOC)
# ═══════════════════════════════════════════════════════════════════════════════

def run_profile_sim(morph_name):
    """
    Run DFN 1C isothermal discharge. Return (solution, idx_50pct).
    Isothermal isolates transport physics and avoids pybamm-25.x cell-geometry issues.
    """
    m     = MORPHOLOGIES[morph_name]
    model = pybamm.lithium_ion.DFN(
        options={"thermal": "isothermal", **m["model_options"]}
    )
    param = build_param(morph_name)
    sol, sname = try_solve(model, pybamm.Experiment(["Discharge at 1C until 2.5 V"]),
                           param, m["var_pts"], label=f"profile {morph_name} 1C")

    Q_entries = sol["Discharge capacity [A.h]"].entries
    idx_50    = int(np.argmin(np.abs(Q_entries - Q_entries[-1] / 2.0)))
    print(f"  {morph_name} [{sname}]:  Q_total={Q_entries[-1]:.3f} Ah"
          f"  |  50% SOC at t={sol.t[idx_50]:.1f} s  (idx={idx_50})")
    return sol, idx_50


def extract_profiles(sol, idx_50, L_p_um):
    """
    Extract spatial profiles at time index idx_50.
    L_p_um: positive electrode thickness in µm (morphology-specific).
    Returns dict of profile arrays keyed by variable name.
    """
    L_tot = _L_N_UM + _L_S_UM + L_p_um
    out   = {"L_n": _L_N_UM, "L_s": _L_S_UM, "L_p": L_p_um,
             "L_tot": L_tot, "t_eval": sol.t[idx_50]}

    try:
        data = sol["Electrolyte concentration [mol.m-3]"].entries
        out["c_e"]  = data[:, idx_50]
        out["x_ce"] = np.linspace(0.0, L_tot, data.shape[0])
    except Exception as e:
        print(f"    c_e extraction failed: {e}")

    for vname in ("Positive particle surface concentration [mol.m-3]",
                  "X-averaged positive particle surface concentration [mol.m-3]"):
        try:
            data = sol[vname].entries
            n_xp = data.shape[0]
            if n_xp == 1:
                out["c_s_surf"] = np.full(20, float(data[0, idx_50]))
                out["x_cs"]     = np.linspace(_L_N_UM + _L_S_UM, L_tot, 20)
                out["cs_xavg"]  = True
            else:
                out["c_s_surf"] = data[:, idx_50]
                out["x_cs"]     = np.linspace(_L_N_UM + _L_S_UM, L_tot, n_xp)
                out["cs_xavg"]  = False
            break
        except Exception:
            continue

    try:
        data = sol["Positive electrode potential [V]"].entries
        out["phi_s"] = data[:, idx_50]
        out["x_phi"] = np.linspace(_L_N_UM + _L_S_UM, L_tot, data.shape[0])
    except Exception as e:
        print(f"    phi_s extraction failed: {e}")

    return out


def run_all_profiles():
    print("── Internal profile simulations (DFN 1C discharge) " + "─" * 19)
    results = {}
    for name in MORPHOLOGIES:
        try:
            sol, idx_50 = run_profile_sim(name)
            L_p_um = MORPHOLOGIES[name]["cathode_params"][
                "Positive electrode thickness [m]"] * 1e6
            results[name] = extract_profiles(sol, idx_50, L_p_um)
        except Exception as e:
            print(f"  {name} FAILED: {type(e).__name__}: {e}")
    print()
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def _shade_regions(ax, L_n, L_s, L_tot, alpha=0.08):
    """Shade negative (grey), separator (gold), positive (steelblue) zones."""
    ax.axvspan(0,       L_n,       alpha=alpha, color="grey")
    ax.axvspan(L_n,     L_n + L_s, alpha=alpha, color="gold")
    ax.axvspan(L_n + L_s, L_tot,   alpha=alpha, color="steelblue")
    for x in (L_n, L_n + L_s):
        ax.axvline(x, color="k", linewidth=1.5, linestyle="--", alpha=0.5)


def _region_labels(ax, L_n, L_s, L_tot):
    """Add region text labels just inside the top of the axes."""
    ylim   = ax.get_ylim()
    y_text = ylim[0] + 0.97 * (ylim[1] - ylim[0])
    for x_c, text in [(L_n / 2,           "Neg."),
                      (L_n + L_s / 2,     "Sep."),
                      (L_n + L_s + (L_tot - L_n - L_s) / 2, "Pos.")]:
        ax.text(x_c, y_text, text, ha="center", va="top",
                fontsize=8, color="k", alpha=0.6)


# ── Figure 1: Nyquist ────────────────────────────────────────────────────────
def plot_nyquist(eis_results, path):
    if not eis_results:
        print("  [Nyquist] No EIS data — skipping fig1.")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (freq, Z) in eis_results.items():
        cfg = MORPHOLOGIES[name]
        re, nim = Z.real, -Z.imag
        ax.plot(re, nim, color=cfg["color"], linestyle=cfg["linestyle"],
                lw=1.8, label=name)
        for f_mark, lbl in [(1e-3, "1 mHz"), (1.0, "1 Hz"), (100.0, "100 Hz")]:
            i = int(np.argmin(np.abs(freq - f_mark)))
            ax.annotate(lbl, xy=(re[i], nim[i]), fontsize=8, color=cfg["color"],
                        xytext=(5, 5), textcoords="offset points")

    ax.axhline(0, color="k", linewidth=1.5, linestyle=":")
    ax.set_xlabel("Re(Z) / Ω", fontsize=12)
    ax.set_ylabel("−Im(Z) / Ω", fontsize=12)
    ax.set_title("Nyquist Plot", fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    save_fig(fig, path)


# ── Figure 2: Bode ───────────────────────────────────────────────────────────
def plot_bode(eis_results, path):
    if not eis_results:
        print("  [Bode] No EIS data — skipping fig2.")
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for name, (freq, Z) in eis_results.items():
        cfg = MORPHOLOGIES[name]
        ax1.loglog(freq, np.abs(Z),             color=cfg["color"],
                   linestyle=cfg["linestyle"], label=name)
        ax2.semilogx(freq, np.angle(Z, deg=True), color=cfg["color"],
                     linestyle=cfg["linestyle"], label=name)

    ax1.set_ylabel("|Z| / Ω", fontsize=11)
    ax1.set_title("Bode Plot", fontsize=9)
    ax1.legend(fontsize=10)
    ax1.grid(True, which="both", alpha=0.3)
    ax2.set_xlabel("Frequency / Hz", fontsize=11)
    ax2.set_ylabel("Phase angle / °", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, which="both", alpha=0.3)
    save_fig(fig, path)


# ── Figure 3: Electrolyte concentration profile ──────────────────────────────
def plot_electrolyte_conc(profile_results, path):
    if not profile_results:
        print("  [c_e profile] No data — skipping fig3.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ref = None
    for name, pr in profile_results.items():
        if "c_e" not in pr:
            continue
        cfg = MORPHOLOGIES[name]
        ax.plot(pr["x_ce"], pr["c_e"] / 1000.0,
                color=cfg["color"], linestyle=cfg["linestyle"],
                label=f"{name}  (t={pr['t_eval']:.1f} s)")
        if ref is None:
            ref = pr

    if ref is not None:
        _shade_regions(ax, ref["L_n"], ref["L_s"], ref["L_tot"])
        _region_labels(ax, ref["L_n"], ref["L_s"], ref["L_tot"])

    ax.axhline(_C_E0 / 1000.0, color="k", linewidth=1.8, linestyle=":",
               alpha=0.6, label="c₀ (1 M)")
    ax.set_xlabel("Position x / µm", fontsize=12)
    ax.set_ylabel("Electrolyte concentration / mol L⁻¹", fontsize=12)
    ax.set_title("Electrolyte Concentration Profile", fontsize=9)
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)
    save_fig(fig, path)


# ── Figure 4: Positive particle surface concentration ───────────────────────
def plot_surface_conc(profile_results, path):
    if not profile_results:
        print("  [c_s,surf profile] No data — skipping fig4.")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    any_data = False
    for name, pr in profile_results.items():
        if "c_s_surf" not in pr:
            continue
        cfg   = MORPHOLOGIES[name]
        theta = pr["c_s_surf"] / _C_S_MAX
        lbl   = name + (" (X-avg)" if pr.get("cs_xavg") else "")
        ax.plot(pr["x_cs"], theta, color=cfg["color"], linestyle=cfg["linestyle"],
                lw=1.8, label=lbl)
        any_data = True

    if not any_data:
        print("  [c_s,surf] No entries to plot — skipping.")
        plt.close(fig)
        return

    ax.set_xlabel("Position in positive electrode x / µm", fontsize=12)
    ax.set_ylabel("Stoichiometric fraction  θ = c_s / c_s,max", fontsize=12)
    ax.set_title("Particle Surface Stoichiometry", fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    save_fig(fig, path)


# ── Figure 5: Positive electrode potential ───────────────────────────────────
def plot_solid_potential(profile_results, path):
    if not profile_results:
        print("  [φ_s profile] No data — skipping fig5.")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    any_data = False
    for name, pr in profile_results.items():
        if "phi_s" not in pr:
            continue
        cfg = MORPHOLOGIES[name]
        ax.plot(pr["x_phi"], pr["phi_s"],
                color=cfg["color"], linestyle=cfg["linestyle"], label=name)
        any_data = True

    if not any_data:
        print("  [φ_s] No entries to plot — skipping.")
        plt.close(fig)
        return

    ax.set_xlabel("Position in positive electrode x / µm", fontsize=12)
    ax.set_ylabel("Positive electrode potential  φ_s / V", fontsize=12)
    ax.set_title("Solid-phase Potential", fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    save_fig(fig, path)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # ── PART 1: EIS ──────────────────────────────────────────────────────────
    eis_results = run_all_eis()
    if not eis_results:
        print("  NOTE: no EIS backend found.  Run:  pip install pybammeis\n")

    print("── Plotting EIS figures ─────────────────────────────────────────────")
    plot_nyquist(eis_results, os.path.join(OUTPUT_DIR, "ms3_fig1_nyquist.png"))
    plot_bode(eis_results,    os.path.join(OUTPUT_DIR, "ms3_fig2_bode.png"))
    print()

    # ── PART 2: Internal profiles ─────────────────────────────────────────────
    profile_results = run_all_profiles()

    print("── Plotting profile figures ─────────────────────────────────────────")
    plot_electrolyte_conc(profile_results, os.path.join(OUTPUT_DIR, "ms3_fig3_electrolyte_conc.png"))
    plot_surface_conc(profile_results,     os.path.join(OUTPUT_DIR, "ms3_fig4_surface_conc.png"))
    plot_solid_potential(profile_results,  os.path.join(OUTPUT_DIR, "ms3_fig5_solid_potential.png"))
    print()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 70)
    print("MS3 complete.")
    eis_morphs  = list(eis_results.keys())
    prof_morphs = list(profile_results.keys())
    print(f"  EIS figures:     {'generated for ' + ', '.join(eis_morphs) if eis_morphs else 'SKIPPED'}")
    print(f"  Profile figures: {'generated for ' + ', '.join(prof_morphs) if prof_morphs else 'FAILED'}")
    print(f"  Output dir:      {OUTPUT_DIR}")
    print("=" * 70)
