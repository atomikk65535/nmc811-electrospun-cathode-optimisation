"""
Mini-study 5 (Revised): Electronic Structure Analysis from Literature Data
==========================================================================
Literature-parameterised electronic structure analysis for NMC811.
No HPC required — pure numpy/matplotlib with optional Materials Project API.
Runtime: <10 seconds (API-free mode) or ~30 seconds (with MP API fetch).

Deliverables
------------
ms5_fig1_dos.png
    Spin-resolved partial DOS for LiNiO2 (R-3m).  Panel (a) shows the
    GGA+U computed DOS fetched from the Materials Project (or a schematic
    reconstruction when no API key is available), with Ni 3d and O 2p
    partial contributions.  Panel (b) shows a schematic DOS corrected to
    the HSE06 band gap (Banerjee et al. 2024), annotating the half-metallic
    artefact of GGA+U and the physical 0.6 eV gap.

ms5_fig2_tables.png
    Two publication-quality tables:
      (a) Band gap comparison: GGA+U vs HSE06 vs experiment for NMC811
          and NMC411 end-members.
      (b) Hubbard U comparison across four literature sources.

ms5_fig3_orbital_diagram.png
    Schematic orbital energy diagram showing Ni 3d / O 2p hybridisation
    and the delithiation redox sequence (Ni2+ -> Ni3+ -> Ni4+ then O2p).

Approach
--------
The Materials Project API (mp-api) is used to fetch the LiNiO2 DOS
(mp-25381, R-3m).  If the API key is absent or the fetch fails the script
falls back to a Gaussian-broadened reconstruction of literature DOS data
(Chakraborty et al. 2018) so that all figures are still generated.

Set your API key in one of three ways (checked in order):
  1. Environment variable:  MP_API_KEY=<key>
  2. File ~/.mp_api_key containing the key on the first line.
  3. Edit the API_KEY constant below.

References
----------
Banerjee et al., Chem. Mater. (2024) -- HSE06 band gaps
Hsieh et al., Solid State Ionics (2024) -- band gap / space group
Chakraborty et al., npj Comput. Mater. 4, 60 (2018) -- SCAN benchmarking
McClelland et al., Chem. Mater. 35, 4149 (2023) -- lattice params (exp)
Materials Project -- mp-25381 LiNiO2, mp-554862 LiNiO2 (R-3m)
"""

import io
import os
import sys

# Force UTF-8 for Unicode labels on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# API key (leave as None to use environment variable or ~/.mp_api_key)
API_KEY = "YftpMWgwY4Yexfz69NUlG1FQh7Xypsvz" 

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Literature data (hard-coded — no API dependency)
# ---------------------------------------------------------------------------

# Band gap comparison table  (Banerjee et al. 2024, Hsieh et al. 2024)
BAND_GAP_TABLE = [
    {"System": "NMC811 (R-3m)", "Method": "GGA+U",      "Gap_eV": 0.0,  "Note": "Half-metallic artefact"},
    {"System": "NMC811 (R-3m)", "Method": "HSE06",      "Gap_eV": 0.6,  "Note": "Banerjee et al. 2024"},
    {"System": "NMC811 (R-3m)", "Method": "Experiment", "Gap_eV": 0.35, "Note": "0.3-0.5 eV from conductivity"},
    {"System": "NMC411 (R-3m)", "Method": "HSE06",      "Gap_eV": 0.3,  "Note": "Banerjee et al. 2024"},
    {"System": "LiNiO2 (R-3m)", "Method": "GGA+U (MP)", "Gap_eV": 0.0,  "Note": "Half-metallic, mp-25381"},
]

# Hubbard U comparison table
U_TABLE = [
    {"Source": "Materials Project", "U_Ni": 6.20, "U_Co": 3.32, "U_Mn": 3.90},
    {"Source": "Banerjee 2024",     "U_Ni": 6.00, "U_Co": 6.00, "U_Mn": 4.50},
    {"Source": "Hsieh 2024",        "U_Ni": 6.50, "U_Co": 4.90, "U_Mn": 4.50},
    {"Source": "Chakraborty 2018",  "U_Ni": 5.96, "U_Co": 3.00, "U_Mn": 5.10},
]

# Lattice parameter comparison
LATTICE_TABLE = [
    {"Method": "Experiment",  "a_A": 2.874, "c_A": 14.21, "Source": "McClelland et al. 2023"},
    {"Method": "PBE+U (MP)", "a_A": None,  "c_A": None,  "Source": "Materials Project (fetched)"},
    {"Method": "PBE",     "a_A": 2.887, "c_A": 14.202, "Source": "Chakraborty 2018"},
    {"Method": "SCAN",       "a_A": 2.823, "c_A": 14.094, "Source": "Chakraborty 2018"},
]

# ---------------------------------------------------------------------------
# Helper: resolve Materials Project API key
# ---------------------------------------------------------------------------

def _resolve_api_key():
    if API_KEY is not None:
        return API_KEY
    env = os.environ.get("MP_API_KEY", "").strip()
    if env:
        return env
    home = os.path.expanduser("~/.mp_api_key")
    if os.path.isfile(home):
        with open(home) as f:
            key = f.readline().strip()
        if key:
            return key
    return None

# ---------------------------------------------------------------------------
# Materials Project fetch (optional)
# ---------------------------------------------------------------------------

def fetch_mp_dos_and_lattice(mp_id="mp-25381"):
    """
    Try to fetch the DOS and lattice from the Materials Project.
    Returns (dos, lattice_a, lattice_c) or (None, None, None) on failure.
    """
    key = _resolve_api_key()
    if key is None:
        print("[MS5] No MP API key found — running in API-free (schematic) mode.")
        return None, None, None

    try:
        from mp_api.client import MPRester  # noqa: import inside function
        print(f"[MS5] Fetching DOS for {mp_id} from Materials Project …")
        with MPRester(key) as mpr:
            dos = mpr.materials.electronic_structure.get_dos_from_material_id(mp_id)
            struct = mpr.materials.get_structure_by_material_id(mp_id)
        lat_a = struct.lattice.a
        lat_c = struct.lattice.c
        print(f"[MS5] Fetched: a = {lat_a:.4f} A, c = {lat_c:.4f} A")
        return dos, lat_a, lat_c

    except ImportError:
        print("[MS5] mp-api not installed (pip install mp-api). Using schematic mode.")
        return None, None, None
    except Exception as exc:
        print(f"[MS5] MP fetch failed ({exc}). Using schematic mode.")
        return None, None, None

# ---------------------------------------------------------------------------
# Schematic DOS construction (Gaussian broadening of literature peak data)
# ---------------------------------------------------------------------------

def _gaussian(E, center, width, height):
    return height * np.exp(-0.5 * ((E - center) / width) ** 2)

def build_schematic_dos_gga(E):
    """
    Reconstruct a qualitative GGA+U DOS for LiNiO2 from literature peak
    positions (Chakraborty 2018, Hsieh 2024).  Returns dict of DOS arrays.
    The GGA+U result is nominally half-metallic (no gap at E_F).
    """
    # O 2p bonding band: broad feature -6 to -2 eV
    O2p_lower  = _gaussian(E, -4.5, 1.0, 1.8) + _gaussian(E, -2.8, 0.7, 1.2)
    # Ni 3d t2g: mostly occupied, -2 to 0 eV, crosses Fermi level
    Ni3d_t2g   = _gaussian(E, -1.2, 0.5, 2.5) + _gaussian(E,  0.2, 0.4, 1.5)
    # Ni 3d eg*: partially occupied crossing E_F (half-metallic artefact)
    Ni3d_eg    = _gaussian(E,  0.5, 0.6, 1.0) + _gaussian(E,  2.2, 0.5, 0.8)
    # O 2p antibonding / hybridised: above 3 eV
    O2p_upper  = _gaussian(E,  3.5, 0.8, 0.5)
    # Total DOS
    total = O2p_lower + Ni3d_t2g + Ni3d_eg + O2p_upper + \
            _gaussian(E, -0.8, 0.9, 0.6)   # Mn/Co background

    return {
        "total":   total,
        "Ni_3d":   Ni3d_t2g + Ni3d_eg,
        "O_2p":    O2p_lower + O2p_upper,
    }

def build_schematic_dos_hse06(E):
    """
    Schematic HSE06-corrected DOS: same peak structure but shifted to open
    a 0.6 eV gap.  Ni 3d eg* entirely above E_F.
    """
    O2p_lower  = _gaussian(E, -4.5, 1.0, 1.8) + _gaussian(E, -2.8, 0.7, 1.2)
    Ni3d_t2g   = _gaussian(E, -1.4, 0.5, 2.5) + _gaussian(E, -0.3, 0.4, 1.2)
    Ni3d_eg    = _gaussian(E,  1.0, 0.6, 1.0) + _gaussian(E,  2.5, 0.5, 0.8)
    O2p_upper  = _gaussian(E,  3.8, 0.8, 0.5)
    total = O2p_lower + Ni3d_t2g + Ni3d_eg + O2p_upper + \
            _gaussian(E, -1.0, 0.9, 0.6)

    return {
        "total":   total,
        "Ni_3d":   Ni3d_t2g + Ni3d_eg,
        "O_2p":    O2p_lower + O2p_upper,
    }


def extract_mp_dos_arrays(dos, E_window=(-8, 4)):
    """
    Convert a pymatgen CompleteDos object to numpy arrays in the energy window.
    Returns (E, dos_dict) where dos_dict has keys 'total', 'Ni_3d', 'O_2p'.
    """
    try:
        from pymatgen.electronic_structure.core import OrbitalType, Spin

        energies = np.array(dos.energies) - dos.efermi
        mask = (energies >= E_window[0]) & (energies <= E_window[1])
        E = energies[mask]

        # Total DOS (sum both spins if available)
        def _sum_spins(dos_arr_dict):
            up = np.array(dos_arr_dict.get(Spin.up, np.zeros(len(E))))
            dn = np.array(dos_arr_dict.get(Spin.down, np.zeros(len(E))))
            return (up + dn)[mask]

        total = _sum_spins(dos.densities)

        # Element-projected
        elem_dos = dos.get_element_dos()
        # Ni d
        ni_key = next((k for k in elem_dos if str(k) == "Ni"), None)
        o_key  = next((k for k in elem_dos if str(k) == "O"), None)

        spd_ni = dos.get_element_spd_dos("Ni") if ni_key else {}
        spd_o  = dos.get_element_spd_dos("O")  if o_key  else {}

        ni_d = _sum_spins(spd_ni[OrbitalType.d].densities) if OrbitalType.d in spd_ni else np.zeros_like(E)
        o_p  = _sum_spins(spd_o[OrbitalType.p].densities)  if OrbitalType.p in spd_o  else np.zeros_like(E)

        return E, {"total": total, "Ni_3d": ni_d, "O_2p": o_p}

    except Exception as exc:
        print(f"[MS5] DOS extraction failed ({exc}). Falling back to schematic.")
        return None, None

# ---------------------------------------------------------------------------
# Figure 1 — DOS panels
# ---------------------------------------------------------------------------

def plot_dos(out_path):
    E_window = (-8, 4)
    E = np.linspace(*E_window, 800)

    dos_mp, lat_a, lat_c = fetch_mp_dos_and_lattice()

    # Try real MP data; fall back to schematic
    E_plot_gga, dos_gga = None, None
    mp_label = "GGA+U (Materials Project, mp-25381)"
    if dos_mp is not None:
        E_plot_gga, dos_gga = extract_mp_dos_arrays(dos_mp, E_window)
    if dos_gga is None:
        E_plot_gga = E
        dos_gga = build_schematic_dos_gga(E)
        mp_label = "GGA+U (schematic from Chakraborty 2018)"

    dos_hse = build_schematic_dos_hse06(E)

    # Update lattice table if we got real values
    if lat_a is not None:
        for row in LATTICE_TABLE:
            if row["Method"] == "PBE+U (MP)":
                row["a_A"] = round(lat_a, 3)
                row["c_A"] = round(lat_c, 3)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fig.suptitle(
        "MS5 — Electronic structure of LiNiO$_2$ (R-$\\bar{3}$m, NMC811 Ni end-member)\n"
        "Garcia et al. 2017 / Banerjee et al. 2024 / Chakraborty et al. 2018",
        fontsize=11)

    colours = {"total": "#555555", "Ni_3d": "#2166ac", "O_2p": "#d6604d"}
    labels  = {"total": "Total DOS", "Ni_3d": "Ni 3d", "O_2p": "O 2p"}

    # ----- Panel (a): GGA+U -----
    ax = axes[0]
    for key in ("total", "Ni_3d", "O_2p"):
        ax.plot(E_plot_gga, dos_gga[key], color=colours[key],
                label=labels[key], lw=1.6 if key == "total" else 1.2,
                alpha=0.9 if key == "total" else 0.75)
        ax.fill_between(E_plot_gga, 0, dos_gga[key],
                        color=colours[key], alpha=0.10)

    ax.axvline(0, color="k", lw=1.2, ls="--", label="$E_F$")
    ax.set_xlim(*E_window)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Energy relative to $E_F$ (eV)", fontsize=11)
    ax.set_ylabel("DOS (arb. units)", fontsize=11)
    ax.set_title("(a) GGA+U DOS", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")

    # Annotate the Fermi-level crossing
    ax.annotate("Half-metallic\nartefact:\nstates at $E_F$",
                xy=(0.05, dos_gga["Ni_3d"][np.searchsorted(E_plot_gga, 0.05)]),
                xytext=(1.5, 2.2),
                arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
                fontsize=8, color="red", ha="left")

    # ----- Panel (b): HSE06-corrected schematic -----
    ax = axes[1]
    for key in ("total", "Ni_3d", "O_2p"):
        ax.plot(E, dos_hse[key], color=colours[key],
                label=labels[key], lw=1.6 if key == "total" else 1.2,
                alpha=0.9 if key == "total" else 0.75)
        ax.fill_between(E, 0, dos_hse[key],
                        color=colours[key], alpha=0.10)

    ax.axvline(0, color="k", lw=1.2, ls="--", label="$E_F$")

    # Shade the band gap region
    ax.axvspan(0, 0.6, color="#ffee88", alpha=0.6, label="HSE06 gap (0.6 eV)")
    ax.annotate("", xy=(0.6, 3.4), xytext=(0.0, 3.4),
                arrowprops=dict(arrowstyle="<->", color="goldenrod", lw=1.8))
    ax.text(0.30, 3.55, "0.6 eV\n(Banerjee 2024)", ha="center",
            fontsize=8, color="goldenrod")

    ax.set_xlim(*E_window)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Energy relative to $E_F$ (eV)", fontsize=11)
    ax.set_title("(b) HSE06-corrected DOS", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MS5] Saved {os.path.basename(out_path)}")

# ---------------------------------------------------------------------------
# Figure 2 — Tables
# ---------------------------------------------------------------------------

def _wrap(s, w):
    """Hard-wrap string at width w for table cells."""
    if len(s) <= w:
        return s
    return s[:w-1] + "…"

def plot_tables(out_path):
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("MS5 — NMC811 Electronic Structure: Literature Tables", fontsize=9)

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)
    ax_bg   = fig.add_subplot(gs[0, 0])
    ax_u    = fig.add_subplot(gs[0, 1])
    ax_lat  = fig.add_subplot(gs[0, 2])

    for ax in (ax_bg, ax_u, ax_lat):
        ax.axis("off")

    # --- Band gap table ---
    bg_cols = ["System", "Method", "Gap (eV)", "Note"]
    bg_data = [[r["System"], r["Method"],
                "0 (half-met.)" if r["Gap_eV"] == 0 else f"{r['Gap_eV']:.2f}",
                _wrap(r["Note"], 28)]
               for r in BAND_GAP_TABLE]

    colours_bg = []
    for r in bg_data:
        row_c = ["white"] * 4
        if "half-met" in r[2]:
            row_c = ["#ffe0e0"] * 4
        elif r[1] == "HSE06":
            row_c = ["#e0f0ff"] * 4
        elif r[1] == "Experiment":
            row_c = ["#e8ffe0"] * 4
        colours_bg.append(row_c)

    tbl = ax_bg.table(cellText=bg_data, colLabels=bg_cols,
                      cellColours=colours_bg,
                      cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width([0, 1, 2, 3])
    ax_bg.set_title("(a) Band gap comparison\n(Banerjee 2024 / Hsieh 2024)",
                    fontsize=9, pad=4)

    # --- Hubbard U table ---
    u_cols  = ["Source", "U(Ni) eV", "U(Co) eV", "U(Mn) eV"]
    u_data  = [[r["Source"], f"{r['U_Ni']:.2f}", f"{r['U_Co']:.2f}", f"{r['U_Mn']:.2f}"]
               for r in U_TABLE]

    tbl2 = ax_u.table(cellText=u_data, colLabels=u_cols,
                      cellLoc="center", loc="center")
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(8)
    tbl2.auto_set_column_width([0, 1, 2, 3])
    # Highlight MP row (used in this study)
    for col in range(4):
        tbl2[1, col].set_facecolor("#e0f0ff")
    ax_u.set_title("(b) Hubbard U values across\nliterature sources",
                   fontsize=9, pad=4)

    # --- Lattice parameter table ---
    lat_cols = ["Method", "a (A)", "c (A)", "Source"]
    lat_data = [[r["Method"],
                 f"{r['a_A']:.3f}" if r["a_A"] is not None else "—",
                 f"{r['c_A']:.3f}" if r["c_A"] is not None else "—",
                 _wrap(r["Source"], 24)]
                for r in LATTICE_TABLE]

    tbl3 = ax_lat.table(cellText=lat_data, colLabels=lat_cols,
                        cellLoc="center", loc="center")
    tbl3.auto_set_font_size(False)
    tbl3.set_fontsize(8)
    tbl3.auto_set_column_width([0, 1, 2, 3])
    # Highlight experiment row
    for col in range(4):
        tbl3[1, col].set_facecolor("#e8ffe0")
    ax_lat.set_title("(c) Lattice Parameters", fontsize=9, pad=4)

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MS5] Saved {os.path.basename(out_path)}")

# ---------------------------------------------------------------------------
# Figure 3 — Schematic orbital energy diagram
# ---------------------------------------------------------------------------

def plot_orbital_diagram(out_path):
    """
    Schematic showing the Ni 3d / O 2p crystal-field and hybridisation
    picture, and the delithiation redox sequence for NMC811.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(
        "MS5 — NMC811 orbital energy diagram and delithiation redox sequence\n"
        "(Banerjee et al. 2024; Hsieh et al. 2024)",
        fontsize=9)

    # ------------------------------------------------------------------
    # Panel (a): Crystal-field / molecular-orbital diagram
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 12)
    ax.axis("off")
    ax.set_title("(a) Ni 3d – O 2p Hybridisation", fontsize=9)

    # Energy axis label
    ax.annotate("", xy=(0.3, 11.5), xytext=(0.3, -0.5),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))
    ax.text(0.05, 5.5, "Energy", rotation=90, va="center", fontsize=10)

    def draw_level(ax, x_centre, y, width, color, label, label_side="right"):
        x0, x1 = x_centre - width/2, x_centre + width/2
        ax.plot([x0, x1], [y, y], color=color, lw=2.5)
        if label_side == "right":
            ax.text(x1 + 0.15, y, label, va="center", fontsize=8, color=color)
        else:
            ax.text(x0 - 0.15, y, label, va="center", fontsize=8,
                    color=color, ha="right")

    def draw_electron(ax, x, y, spin_up=True):
        dy = 0.18
        ax.annotate("", xy=(x, y + (dy if spin_up else -dy)),
                    xytext=(x, y + (-dy if spin_up else dy)),
                    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.0))

    # O 2p manifold (left column, moved up to ~4.5–6.5 eV to reflect negative charge-transfer)
    for i, y in enumerate([4.5, 5.5, 6.5]):
            draw_level(ax, 2.5, y, 1.2, "#d6604d", f"O 2p" if i == 0 else "")
            # Fully occupied — two electrons
            draw_electron(ax, 2.3, y, spin_up=True)
            draw_electron(ax, 2.7, y, spin_up=False)

    ax.text(2.5, 7.6, "O 2p\n(negative charge-\ntransfer regime)", ha="center", fontsize=8,
            color="#d6604d")

    # Hybridisation interaction line
    ax.annotate("", xy=(4.5, 5.0), xytext=(3.1, 5.0),
                arrowprops=dict(arrowstyle="<->", color="purple", lw=1.5,
                                linestyle="dashed"))
    ax.text(3.8, 5.35, "hybridise", ha="center", fontsize=8, color="purple")

    # Ni 3d in octahedral crystal field (centre column, 4.5–9 eV schematic)
    # t2g (lower):  y ~ 4–6
    for i, y in enumerate([4.2, 5.0, 5.8]):
        draw_level(ax, 5.5, y, 1.2, "#2166ac", "t$_{2g}$" if i == 0 else "")
        # Ni3+: t2g has 6 electrons (fully filled in NMC811 Ni3+)
        draw_electron(ax, 5.3, y, True)
        draw_electron(ax, 5.7, y, False)
    ax.text(5.5, 6.35, "Ni 3d\nt$_{2g}$", ha="center", fontsize=8,
            color="#2166ac")

    # eg* (upper): partially occupied / empty depending on oxidation state
    for i, y in enumerate([7.2, 8.0]):
        draw_level(ax, 5.5, y, 1.2, "#4393c3", "e$_g^*$" if i == 0 else "")
        # Ni3+: one electron in eg* (half-filled for Ni3+)
        if i == 0:
            draw_electron(ax, 5.3, y, True)   # one e up
            ax.text(5.75, y, "← redox active", fontsize=8,
                    color="#4393c3", va="center")

    ax.text(5.5, 8.6, "Ni 3d\ne$_g^*$", ha="center", fontsize=8,
            color="#4393c3")

    # Fermi level
    ax.axhline(6.8, xmin=0.06, xmax=0.9, color="k", lw=1.8, ls="--")
    ax.text(9.5, 6.8, "$E_F$", va="center", fontsize=9)

    # O 2p antibonding (upper right)
    for i, y in enumerate([9.0, 9.7]):
        draw_level(ax, 8.5, y, 1.2, "#f4a582", "O 2p*" if i == 0 else "")
    ax.text(8.5, 10.3, "O 2p\n(antibonding)", ha="center", fontsize=8,
            color="#f4a582")

    # Hybridisation arrow (Ni eg* — O 2p*)
    ax.annotate("", xy=(7.9, 9.2), xytext=(6.1, 7.5),
                arrowprops=dict(arrowstyle="<->", color="purple", lw=1.5,
                                linestyle="dashed"))

    ax.text(7.1, 9.5, "Ni 3d – O 2p\nhybridisation\n(ligand holes)", ha="center",
            fontsize=8, color="purple",
            bbox=dict(boxstyle="round,pad=0.2", fc="lavender", alpha=0.7))

    # HSE06 gap bracket
    ax.annotate("", xy=(4.5, 7.2), xytext=(4.5, 6.8),
                arrowprops=dict(arrowstyle="<->", color="goldenrod", lw=1.8))
    ax.text(4.3, 7.0, "0.6 eV\nHSE06 gap", ha="right", fontsize=8,
            color="goldenrod")

    # ------------------------------------------------------------------
    # Panel (b): Delithiation redox sequence bar
    # ------------------------------------------------------------------
    ax2 = axes[1]
    ax2.set_title("(b) Delithiation redox sequence in NMC811", fontsize=9)

    soc_vals  = [0.0, 0.15, 0.60, 1.0]  # fraction of Li removed
    labels    = ["Li$_1$NMC\n(~87.5% Ni$^{3+}$,\n12.5% Ni$^{2+}$)",
                 "Ni$^{2+}\\to$Ni$^{3+}$\n(0-15% deLi)",
                 "Ni$^{3+}\\to$Ni$^{4+}$\n(15-60% deLi)",
                 "O 2p redox\n(>60% deLi,\nligand holes)"]
    colours_b = ["#92c5de", "#4393c3", "#2166ac", "#d6604d"]
    voltages  = [3.60, 3.78, 3.95, 4.20]   # approx OCP midpoints

    bars = ax2.bar(range(4),
                   [0.18, 0.17, 0.17, 0.17],  # uniform bar height for schematic
                   bottom=[3.60, 3.78, 3.95, 4.20],
                   color=colours_b, edgecolor="k", linewidth=0.8, width=0.6)

    ax2.set_xticks(range(4))
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Approximate OCP (V vs. Li/Li$^+$)", fontsize=9)
    ax2.set_ylim(3.4, 4.65)
    ax2.set_xlim(-0.5, 3.5)
    ax2.yaxis.set_tick_params(labelsize=8)

    # Voltage annotations
    for i, v in enumerate(voltages):
        ax2.text(i, v - 0.05, f"{v:.2f} V", ha="center", va="top",
                 fontsize=8, color="white", fontweight="bold")

    # Oxygen redox warning
    ax2.text(3, 4.50,
             "O$_2$ release risk\n(Irreversible lattice\nO loss > 80% delit.)",
             ha="center", fontsize=8, color="#b2182b",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fde0d9", alpha=0.85))

    # Delithiation arrow
    ax2.annotate("Increasing delithiation  →", xy=(3.45, 3.46),
                 xytext=(-0.45, 3.46),
                 arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2),
                 fontsize=9, va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MS5] Saved {os.path.basename(out_path)}")

# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def print_summary():
    print("\n=== MS5: Band Gap Comparison Table ===")
    print(f"{'System':<20} {'Method':<12} {'Gap (eV)':<10} Note")
    print("-" * 65)
    for r in BAND_GAP_TABLE:
        gap_s = "0 (half-met.)" if r["Gap_eV"] == 0 else f"{r['Gap_eV']:.2f}"
        print(f"{r['System']:<20} {r['Method']:<12} {gap_s:<14} {r['Note']}")

    print("\n=== MS5: Hubbard U Comparison ===")
    print(f"{'Source':<22} {'U(Ni)':<8} {'U(Co)':<8} {'U(Mn)':<8}")
    print("-" * 50)
    for r in U_TABLE:
        print(f"{r['Source']:<22} {r['U_Ni']:<8.2f} {r['U_Co']:<8.2f} {r['U_Mn']:<8.2f}")

    print("\n=== MS5: Lattice Parameters (LiNiO2, R-3m) ===")
    print(f"{'Method':<18} {'a (A)':<10} {'c (A)':<10} Source")
    print("-" * 70)
    for r in LATTICE_TABLE:
        a_s = f"{r['a_A']:.3f}" if r["a_A"] is not None else "—"
        c_s = f"{r['c_A']:.3f}" if r["c_A"] is not None else "—"
        print(f"{r['Method']:<18} {a_s:<10} {c_s:<10} {r['Source']}")

    print(
            "\nThesis narrative:\n"
            "  GGA+U with standard Hubbard U parameters incorrectly predicts a\n"
            "  half-metallic ground state for NMC811 — a well-documented artefact\n"
            "  arising from incomplete treatment of electron correlation in the Ni 3d\n"
            "  manifold.  Hybrid functional calculations (HSE06) by Banerjee et al.\n"
            "  (2024) open a band gap of ~0.6 eV, consistent with the semiconducting\n"
            "  behaviour observed experimentally.  Because NMC811 sits in a negative\n"
            "  charge-transfer regime, the electronic structure is dominated by strong\n"
            "  Ni 3d–O 2p hybridisation near the Fermi level, with O 2p states\n"
            "  extending up to E_F. Charge compensation during initial delithiation\n"
            "  (>15% SOC) heavily involves the creation of ligand holes on oxygen\n"
            "  atoms (reversible oxygen redox), while irreversible lattice oxygen\n"
            "  release—a key degradation mechanism—requires deep delithiation (>80%).\n"
            "  Furthermore, accurate lattice geometries can be obtained using the\n"
            "  SCAN meta-GGA functional without empirical U corrections, avoiding\n"
            "  the severe structural inaccuracies of standard PBE."
        )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("[MS5] Starting electronic structure analysis …")

    fig1_path = os.path.join(OUTPUT_DIR, "ms5_fig1_dos.png")
    fig2_path = os.path.join(OUTPUT_DIR, "ms5_fig2_tables.png")
    fig3_path = os.path.join(OUTPUT_DIR, "ms5_fig3_orbital_diagram.png")

    plot_dos(fig1_path)
    plot_tables(fig2_path)
    plot_orbital_diagram(fig3_path)
    print_summary()

    print(f"\n[MS5] Done. Outputs written to: {OUTPUT_DIR}")
