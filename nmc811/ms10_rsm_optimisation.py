"""
Mini-study 10: RSM Surrogate for Electrospinning Optimisation
=============================================================
Implements a Response Surface Methodology (Box-Behnken design) surrogate
for predicting electrospun NMC811 fibre diameter from three key process
parameters.  Synthetic "experiments" are generated from the calibrated
Thompson (Model B) semi-empirical model developed in Mini-study 8,
avoiding the need for manual literature data curation.

Approach
--------
1. Box-Behnken design  — 15-run, 3-factor, 3-level design (pyDOE2 or
   fallback built-in) covering:
     x1 : Voltage          10 – 30 kV
     x2 : Flow rate        0.1 – 2.0 mL h⁻¹
     x3 : Concentration    8 – 15 wt%  (affects viscosity via MS9 scaling)

2. Response generation  — evaluate the MS8 Thompson model at each design
   point to obtain fibre diameter [nm].  Concentration enters via the
   viscosity model:  eta = eta_0 * (1 + alpha * (c - c_ref))  where
   alpha = 0.12 per wt% (empirical linear fit for PVP/DMF 8–15 wt%).

3. Quadratic RSM fit  — ordinary least-squares fit of the full second-order
   polynomial in coded variables (15 coefficients, 15 observations → exact
   but interpretable fit; replicate centre points can be added for pure-error
   estimation).

4. Response surface  — 3 pairwise contour plots (one factor held at centre)
   showing the fitted diameter surface with the 200–400 nm target band.

5. Optimisation  — scipy.optimize.minimize (L-BFGS-B) on the fitted
   quadratic to find the combination of (voltage, flow rate, concentration)
   that centres the predicted diameter at 300 nm (mid-target).

6. ANOVA table  — coefficient significance table (t-statistic, p-value)
   acting as a data-driven importance ranking of process parameters.

Outputs (saved to nmc811/outputs/)
------------------------------------
ms10_fig1_rsm_contour_V_Q.png       -- Diameter vs. voltage & flow rate
ms10_fig2_rsm_contour_V_C.png       -- Diameter vs. voltage & concentration
ms10_fig3_rsm_contour_Q_C.png       -- Diameter vs. flow rate & concentration
ms10_fig4_anova_coefficients.png    -- Coefficient bar chart with significance

Runtime: < 2 seconds (pure NumPy / SciPy, no solver).

Dependencies: numpy, scipy, matplotlib
Optional:     pyDOE2  (pip install pyDOE2) — auto-detected; built-in
              fallback used if not installed.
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
from scipy.optimize import minimize
from scipy import stats
import statsmodels.api as sm

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("Mini-study 10: RSM Surrogate for Electrospinning Optimisation")
print("=" * 70)

# ---------------------------------------------------------------------------
# Factor bounds (natural units)
# ---------------------------------------------------------------------------
V_LO,  V_HI  = 10e3,  30e3          # V       voltage
Q_LO,  Q_HI  = 0.1,   3.5           # mL/h    flow rate
C_LO,  C_HI  = 5.0,   15.0          # wt%     polymer concentration

# ---------------------------------------------------------------------------
# Viscosity model:  eta(c) = eta_0 * (1 + alpha*(c - c_ref))
# Calibrated so that c = 12 wt% → eta = 2.0 Pa·s (MS8 baseline)
# ---------------------------------------------------------------------------
ETA_0   = 2.0           # Pa·s  at c_ref
C_REF   = 12.0          # wt%
ALPHA   = 0.12          # per wt%  (empirical linear slope for PVP/DMF 8-15 wt%)

def viscosity(c_wt):
    """Linear viscosity model from concentration [wt%] → [Pa·s]."""
    return ETA_0 * (1.0 + ALPHA * (c_wt - C_REF))

# ---------------------------------------------------------------------------
# Thompson (Model B) semi-empirical diameter function — imported from MS8
# constants.  Reproducing inline to keep MS10 self-contained.
# ---------------------------------------------------------------------------
EPS_0   = 8.854187817e-12   # F/m
L_BASE  = 0.12              # m   tip-to-collector (fixed at 12 cm)
K_BASE  = 3.5e-3            # S/m  fixed conductivity

# B_SCALE calibration: at baseline point (20 kV, 0.5 mL/h, 2 Pa·s, K=3.5e-3, L=12 cm)
# → d = 300 nm
_Q_ref_m3s = 0.5 / 3.6e9
_dV_ref    = 20e3
_d_ref     = 300e-9
_raw_B     = (_Q_ref_m3s**(1/3) * ETA_0**(1/3)
              / (K_BASE**(1/3) * L_BASE**(1/3) * _dV_ref**(1/3)))
B_SCALE    = _d_ref / _raw_B


def thompson_diameter(V_volt, Q_mLh, c_wt):
    """
    Thompson Model B: fibre diameter [m].

    Parameters
    ----------
    V_volt : voltage [V]
    Q_mLh  : flow rate [mL/h]
    c_wt   : polymer concentration [wt%]
    """
    Q_m3s = Q_mLh / 3.6e9
    eta   = viscosity(c_wt)
    d = B_SCALE * (eta**(1/3) * Q_m3s**(1/3)
                   / (K_BASE**(1/3) * L_BASE**(1/3) * V_volt**(1/3)))
    return d


# ===========================================================================
# Section 1 — Box-Behnken Design
# ===========================================================================
print("\n[1] Generating Box-Behnken design ...")

def _builtin_bbd_coded():
    """
    Hand-coded Box-Behnken design for k=3 factors in coded [-1, 0, +1] units.
    15 runs: 12 edge-midpoints + 3 centre-point replicates.
    Reference: Box & Behnken (1960), Technometrics 2, 455.
    """
    edge = np.array([
        [-1, -1,  0],
        [ 1, -1,  0],
        [-1,  1,  0],
        [ 1,  1,  0],
        [-1,  0, -1],
        [ 1,  0, -1],
        [-1,  0,  1],
        [ 1,  0,  1],
        [ 0, -1, -1],
        [ 0,  1, -1],
        [ 0, -1,  1],
        [ 0,  1,  1],
    ], dtype=float)
    centres = np.zeros((3, 3))
    return np.vstack([edge, centres])

try:
    import pyDOE2
    coded = pyDOE2.bbdesign(3, center=3)
    coded = np.array(coded, dtype=float)
    print("   Box-Behnken design from pyDOE2.")
except ImportError:
    coded = _builtin_bbd_coded()
    print("   pyDOE2 not found — using built-in Box-Behnken table.")

# Decode to natural units
def decode(coded_val, lo, hi):
    return lo + (coded_val + 1) / 2 * (hi - lo)

V_nat = decode(coded[:, 0], V_LO, V_HI)
Q_nat = decode(coded[:, 1], Q_LO, Q_HI)
C_nat = decode(coded[:, 2], C_LO, C_HI)

n_runs = len(coded)
print(f"   Design: {n_runs} runs")


# ===========================================================================
# Section 2 — Generate Responses from Thompson Model
# ===========================================================================
print("\n[2] Computing responses from Thompson (Model B) ...")

y_nm = np.array([
    thompson_diameter(V_nat[i], Q_nat[i], C_nat[i]) * 1e9
    for i in range(n_runs)
])

print(f"   Diameter range: {y_nm.min():.0f} – {y_nm.max():.0f} nm")
print(f"   Centre-point mean: "
      f"{y_nm[coded[:, 0] == 0][coded[coded[:, 0] == 0, 1] == 0].mean():.0f} nm"
      if np.any((coded[:, 0] == 0) & (coded[:, 1] == 0) & (coded[:, 2] == 0))
      else "   (centre points present in design)")


# ===========================================================================
# Section 3 — Quadratic RSM Fit
# ===========================================================================
print("\n[3] Fitting full quadratic RSM in coded variables ...")

x1 = coded[:, 0]   # voltage  (coded)
x2 = coded[:, 1]   # flow rate (coded)
x3 = coded[:, 2]   # concentration (coded)

# Build design matrix for full quadratic: intercept, x1, x2, x3,
# x1^2, x2^2, x3^2, x1*x2, x1*x3, x2*x3
X_rsm = np.column_stack([
    np.ones(n_runs),   # b0  intercept
    x1,                # b1  voltage
    x2,                # b2  flow rate
    x3,                # b3  concentration
    x1**2,             # b11 voltage^2
    x2**2,             # b22 flow rate^2
    x3**2,             # b33 concentration^2
    x1 * x2,           # b12
    x1 * x3,           # b13
    x2 * x3,           # b23
])

TERM_NAMES = [
    "Intercept", "Voltage", "Flow rate", "Concentration",
    "Voltage²", "Flow rate²", "Conc²",
    "V × Q", "V × C", "Q × C",
]

# OLS via statsmodels — uses QR decomposition for numerical stability and
# automatically computes SE, t-statistics, and p-values.
ols_fit = sm.OLS(y_nm, X_rsm).fit()
beta    = ols_fit.params
se      = ols_fit.bse
t_val   = ols_fit.tvalues
p_val   = ols_fit.pvalues
r2      = ols_fit.rsquared
df_res  = int(ols_fit.df_resid)

print(f"   R² = {r2:.4f}  (n={n_runs}, p={len(beta)}, df_resid={df_res})")
if df_res > 0:
    print(f"   Residual std = {ols_fit.mse_resid**0.5:.2f} nm")
else:
    print("   Exact fit (10 coefficients, 15 observations, df_resid=0): "
          "no pure-error — add centre-point replicates for pure-error df.")

print("\n   Coefficients:")
print(f"   {'Term':<18} {'Coef (nm)':>10}  {'SE':>8}  {'t':>7}  {'p':>7}")
print("   " + "-" * 55)
for name, b, s, t, p in zip(TERM_NAMES, beta, se, t_val, p_val):
    p_str = f"{p:.4f}" if not np.isnan(p) else "  n/a "
    s_str = f"{s:8.3f}" if not np.isnan(s) else "     n/a"
    t_str = f"{t:7.2f}" if not np.isnan(t) else "    n/a"
    print(f"   {name:<18} {b:10.3f}  {s_str}  {t_str}  {p_str}")


# Prediction helper: takes coded x1, x2, x3 (scalars or arrays, any shape)
def rsm_predict(x1_, x2_, x3_):
    shape = np.broadcast(x1_, x2_, x3_).shape
    a = np.broadcast_to(x1_, shape).ravel()
    b = np.broadcast_to(x2_, shape).ravel()
    c = np.broadcast_to(x3_, shape).ravel()
    Xp = np.column_stack([
        np.ones_like(a),
        a, b, c,
        a**2, b**2, c**2,
        a * b, a * c, b * c,
    ])
    return (Xp @ beta).reshape(shape)


# ===========================================================================
# Section 4 — Response Surface Plots
# ===========================================================================
print("\n[4] Plotting response surfaces ...")

TARGET_LO, TARGET_HI = 200, 400   # nm

GRID = 200
cvals = np.linspace(-1, 1, GRID)

fig_configs = [
    # (axis_a_idx, axis_b_idx, fixed_idx, fixed_label, fname)
    (0, 1, 2, "Conc = 11.5 wt% (centre)",
     "ms10_fig1_rsm_contour_V_Q.png",
     "Voltage (kV)", "Flow rate (mL/h)",
     V_LO * 1e-3, V_HI * 1e-3, Q_LO, Q_HI),
    (0, 2, 1, "Flow rate = 1.05 mL/h (centre)",
     "ms10_fig2_rsm_contour_V_C.png",
     "Voltage (kV)", "Concentration (wt%)",
     V_LO * 1e-3, V_HI * 1e-3, C_LO, C_HI),
    (1, 2, 0, "Voltage = 20 kV (centre)",
     "ms10_fig3_rsm_contour_Q_C.png",
     "Flow rate (mL/h)", "Concentration (wt%)",
     Q_LO, Q_HI, C_LO, C_HI),
]

a_nat = [V_nat, Q_nat, C_nat]
a_lo  = [V_LO * 1e-3, Q_LO, C_LO]
a_hi  = [V_HI * 1e-3, Q_HI, C_HI]

def to_natural_label(idx, coded_val):
    """Convert coded value back to natural units for display axis."""
    lo = [V_LO, Q_LO, C_LO][idx]
    hi = [V_HI, Q_HI, C_HI][idx]
    nat = lo + (coded_val + 1) / 2 * (hi - lo)
    scale = [1e-3, 1.0, 1.0][idx]
    return nat * scale

for (ai, bi, fi, fix_lbl, fname,
     xlabel, ylabel,
     x_plot_lo, x_plot_hi, y_plot_lo, y_plot_hi) in fig_configs:

    ga, gb = np.meshgrid(cvals, cvals)  # both in coded [-1,1]

    coded_triple = [None, None, None]
    coded_triple[fi] = np.zeros_like(ga)  # fixed factor at centre

    coded_triple[ai] = ga
    coded_triple[bi] = gb

    Z = rsm_predict(coded_triple[0], coded_triple[1], coded_triple[2])

    # Axis tick labels in natural units
    x_ticks_coded = np.linspace(-1, 1, 5)
    y_ticks_coded = np.linspace(-1, 1, 5)
    x_ticks_nat = [to_natural_label(ai, v) for v in x_ticks_coded]
    y_ticks_nat = [to_natural_label(bi, v) for v in y_ticks_coded]

    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    levels = np.arange(100, 701, 50)
    cf = ax.contourf(ga, gb, Z, levels=levels, cmap="viridis_r", alpha=0.85)
    cs = ax.contour(ga,  gb, Z, levels=levels, colors="white", linewidths=0.4,
                    alpha=0.5)
    plt.colorbar(cf, ax=ax, label="Predicted diameter (nm)")

    # Target band overlay
    ax.contourf(ga, gb, Z,
                levels=[TARGET_LO, TARGET_HI],
                colors=["#00FF88"], alpha=0.25)
    ax.contour(ga, gb, Z,
               levels=[TARGET_LO, TARGET_HI],
               colors=["#00CC66"], linewidths=2.0, linestyles="--")

    ax.set_xticks(x_ticks_coded)
    ax.set_xticklabels([f"{v:.1f}" for v in x_ticks_nat])
    ax.set_yticks(y_ticks_coded)
    ax.set_yticklabels([f"{v:.1f}" for v in y_ticks_nat])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Predicted Fibre Diameter ({fix_lbl})", fontsize=9)

    # Mark optimum (found later) — placeholder patch for sweet-spot legend
    from matplotlib.patches import Patch
    sweet_patch = Patch(facecolor="#00CC66", alpha=0.4, label="200–400 nm target")
    ax.legend(handles=[sweet_patch], loc="lower right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   Saved: {path}")


# ===========================================================================
# Section 5 — Desirability-function optimisation (Derringer & Suich, 1980)
# ===========================================================================
# Two simultaneous objectives:
#   Primary  : diameter desirability — target T=300 nm, acceptable [200, 400] nm
#   Secondary: throughput desirability — maximise flow rate Q (higher is better)
#
# Individual desirabilities (linear ramp, s=1):
#   d_diam : 0 outside [L,U]; ramps 0→1 from L→T and 1→0 from T→U
#   d_Q    : 0 at Q_LO (coded -1), 1 at Q_HI (coded +1)  [one-sided, larger-is-better]
#
# Overall desirability D = (d_diam^w1 * d_Q^w2)^(1/(w1+w2)), w1=2, w2=1
# Maximise D  ⟺  minimise -D.
# ===========================================================================
print("\n[5] Desirability-function optimisation (target 300 nm, max throughput) ...")

D_TARGET = 300.0
D_LO     = 200.0
D_HI     = 400.0
W_DIAM   = 2.0   # diameter is more important than throughput
W_Q      = 1.0

def desirability_diameter(d_nm):
    """Triangular desirability peaked at D_TARGET, zero outside [D_LO, D_HI]."""
    d = np.where(
        d_nm <= D_TARGET,
        np.clip((d_nm - D_LO) / (D_TARGET - D_LO), 0.0, 1.0),
        np.clip((D_HI - d_nm) / (D_HI - D_TARGET), 0.0, 1.0),
    )
    return d

def desirability_Q(x2_coded):
    """Larger-is-better: linearly maps coded Q from [-1,1] → desirability [0,1]."""
    return (x2_coded + 1.0) / 2.0

def neg_overall_desirability(x_coded):
    d_nm  = float(rsm_predict(x_coded[0], x_coded[1], x_coded[2]))
    dd    = desirability_diameter(d_nm)
    dq    = desirability_Q(x_coded[1])
    # Guard against zero desirability (log(0)) by adding a tiny floor
    dd    = max(dd, 1e-9)
    dq    = max(dq, 1e-9)
    D_overall = (dd ** W_DIAM * dq ** W_Q) ** (1.0 / (W_DIAM + W_Q))
    return -D_overall   # minimise → maximise D

bounds = [(-1, 1), (-1, 1), (-1, 1)]
best = None
best_val = np.inf

rng = np.random.default_rng(42)
for _ in range(200):
    x0 = rng.uniform(-1, 1, 3)
    res = minimize(neg_overall_desirability, x0, method="L-BFGS-B", bounds=bounds)
    if res.fun < best_val:
        best_val = res.fun
        best = res

opt_coded = best.x
opt_V  = decode(opt_coded[0], V_LO, V_HI) * 1e-3
opt_Q  = decode(opt_coded[1], Q_LO, Q_HI)
opt_C  = decode(opt_coded[2], C_LO, C_HI)
opt_d  = float(rsm_predict(opt_coded[0], opt_coded[1], opt_coded[2]))
opt_d_physics = thompson_diameter(opt_V * 1e3, opt_Q, opt_C) * 1e9
opt_D  = -best_val

print(f"   Optimal conditions:")
print(f"     Voltage      : {opt_V:.1f} kV")
print(f"     Flow rate    : {opt_Q:.3f} mL/h  (throughput maximised)")
print(f"     Concentration: {opt_C:.1f} wt%")
print(f"   RSM predicted  : {opt_d:.1f} nm")
print(f"   Physics model  : {opt_d_physics:.1f} nm")
print(f"   Overall desirability D = {opt_D:.4f}  (1.0 = ideal)")


# ===========================================================================
# Section 6 — ANOVA / Coefficient Importance Chart
# ===========================================================================
print("\n[6] Generating coefficient importance chart ...")

fig, ax = plt.subplots(figsize=(8.0, 4.5))

# Skip intercept for bar chart; use absolute coefficients for ordering
labels = TERM_NAMES[1:]
coefs  = beta[1:]
sig    = p_val[1:]

colors = []
for s in sig:
    if np.isnan(s):
        colors.append("#AAAAAA")
    elif s < 0.05:
        colors.append("#2196F3")
    elif s < 0.10:
        colors.append("#90CAF9")
    else:
        colors.append("#CFD8DC")

bars = ax.barh(labels[::-1], coefs[::-1], color=colors[::-1],
               edgecolor="black", linewidth=0.8)

ax.axvline(0, color="black", linewidth=1.8)
ax.set_xlabel("RSM coefficient (nm per coded unit)")
ax.set_title("RSM Coefficient Magnitudes", fontsize=9)

# Annotate bar values
for bar, c in zip(bars, coefs[::-1]):
    xpos = bar.get_width()
    ha = "left" if xpos >= 0 else "right"
    offset = 1.5 if xpos >= 0 else -1.5
    ax.text(xpos + offset, bar.get_y() + bar.get_height() / 2,
            f"{c:.1f}", va="center", ha=ha, fontsize=8)

fig.tight_layout()
path = os.path.join(OUTPUT_DIR, "ms10_fig4_anova_coefficients.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"   Saved: {path}")


# ===========================================================================
# Summary
# ===========================================================================
print("\n" + "=" * 70)
print("Mini-study 10 complete.  Summary:")
print(f"  Design           : Box-Behnken, {n_runs} runs, 3 factors")
print(f"  RSM R²           : {r2:.4f}")
print(f"  Optimal voltage  : {opt_V:.1f} kV")
print(f"  Optimal flow rate: {opt_Q:.3f} mL/h")
print(f"  Optimal conc.    : {opt_C:.1f} wt%")
print(f"  Predicted diam.  : {opt_d:.1f} nm  (target 300 nm)")
print(f"  Outputs saved to : {OUTPUT_DIR}")
print("=" * 70)
