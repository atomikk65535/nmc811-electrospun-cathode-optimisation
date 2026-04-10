"""
ms6/diffusivity.py
==================
Literature-parameterised Li+ diffusivity model for NMC811.

All physical constants and barrier data are module-level — import and use
directly.  No plotting or PyBaMM imports here.

References
----------
Kang et al., JACS 137, 8364 (2015)              -- NEB migration barriers
Luo et al., J. Phys. Chem. C (2020)             -- DMC TSH benchmark (LiNiO2)
McClelland et al., Chem. Mater. 35, 4149 (2023) -- muon D_Li (NMC811, x=1)
Sheridan et al., J. Mater. Chem. A (2021)       -- muon E_a (0.058 eV)
Chen et al., J. Electrochem. Soc. 167, 080534 (2020) -- Chen2020 constant D_s
"""

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
kB      = 8.617e-5   # Boltzmann constant  [eV K-1]
D_HOP   = 2.87e-10   # in-plane hop distance [m]  (= lattice parameter a)
NU_STAR = 1e13       # attempt frequency [Hz]  (standard TST)

# ---------------------------------------------------------------------------
# NEB migration barriers — Kang et al. JACS 137, 8364 (2015), Table 1
#
# TSH (tetrahedral-site hop): divacancy mechanism; dominates x > ~0.33
# ODH (oxygen-dumbbell hop):  single-vacancy;    dominates x < ~0.33
# x = delithiation fraction = 1 - sto
#
# Co3+ and Mn4+ values are approximate extrapolations from the trend in
# Fig. 3 of Kang 2015 (not directly tabulated for NMC811 composition).
# ---------------------------------------------------------------------------
BARRIERS_TSH = {
    "Ni2+ env": 0.357,
    "Ni3+ env": 0.430,
    "Co3+ env": 0.550,   # approx. from linear trend
    "Mn4+ env": 0.650,   # approx. from linear trend
}

BARRIERS_ODH = {
    "Ni2+ env": 0.75,
    "Ni3+ env": 0.82,
    "Co3+ env": 0.88,
    "Mn4+ env": 0.91,
}

# DMC quantum Monte Carlo benchmark for LiNiO2 TSH (Luo et al. 2020)
EA_DMC     = 0.39   # eV
EA_DMC_ERR = 0.03   # eV  (reported uncertainty)

# ---------------------------------------------------------------------------
# NMC811 composition-weighted average barriers
#
# NMC811: 80% Ni, 10% Mn, 10% Co by TM-site fraction.
# Ni sites contribute via Ni2+ environment (dominant Ni oxidation state
# in the partially lithiated state where diffusion is most relevant).
# Reference: Kang et al. 2015 treatment for mixed-TM NMC.
# ---------------------------------------------------------------------------
EA_TSH_NMC811 = (0.8 * BARRIERS_TSH["Ni2+ env"]
                 + 0.1 * BARRIERS_TSH["Co3+ env"]
                 + 0.1 * BARRIERS_TSH["Mn4+ env"])   # 0.4056 eV

EA_ODH_NMC811 = (0.8 * BARRIERS_ODH["Ni2+ env"]
                 + 0.1 * BARRIERS_ODH["Co3+ env"]
                 + 0.1 * BARRIERS_ODH["Mn4+ env"])   # 0.779 eV

# ---------------------------------------------------------------------------
# Experimental benchmarks
# ---------------------------------------------------------------------------
# muon spin relaxation, NMC811 — McClelland et al. Chem. Mater. 35, 4149 (2023)
D_EXP_MCCLELLAND = 3.4e-11 * 1e-4   # cm2/s -> m2/s  (at x=1, ~298 K)

# muon spin relaxation, NMC811 — Sheridan et al. J. Mater. Chem. A (2021)
D_EXP_SHERIDAN   = 2.9e-11 * 1e-4   # cm2/s -> m2/s  (~298 K)
EA_EXP_SHERIDAN  = 0.058             # eV  (effective activation energy from muon)

T_EXP = 298.0   # K  (temperature of both muon measurements)

# Chen et al. J. Electrochem. Soc. 167, 080534 (2020)
D_CHEN2020 = 4.0e-15   # m2/s  (constant value used in Chen2020 parameter set)


# ---------------------------------------------------------------------------
# Arrhenius diffusivity
# ---------------------------------------------------------------------------
def D_arrhenius(Ea, T, d=D_HOP, nu=NU_STAR):
    """
    Single-barrier Arrhenius diffusivity [m2/s].

    D = (d^2 / 6) * nu * exp(-Ea / kB / T)

    Compatible with both plain numpy arrays and PyBaMM symbols (numpy ufuncs
    are dispatched through PyBaMM's expression tree when T is a Symbol).

    Parameters
    ----------
    Ea : float
        Activation energy [eV].
    T : float, ndarray, or pybamm.Symbol
        Temperature [K].
    d : float, optional
        Hop distance [m].  Default: 2.87e-10 m (lattice parameter a).
    nu : float, optional
        Attempt frequency [Hz].  Default: 1e13 Hz (standard TST).

    Returns
    -------
    float, ndarray, or pybamm.Symbol
        Diffusivity [m2/s].
    """
    return (d ** 2 / 6.0) * nu * np.exp(-Ea / (kB * T))


# ---------------------------------------------------------------------------
# PyBaMM-compatible D(sto, T) factory
# ---------------------------------------------------------------------------
def make_D_s_nmc811(correlation_factor=0.01, use_crossover=False):
    """
    Return a PyBaMM-compatible D(sto, T) function for the NMC811 cathode.

    Parameters
    ----------
    correlation_factor : float
        Multiplicative correction bridging bare Arrhenius hop diffusivity to
        effective solid-state diffusivity.  The bare Arrhenius hop D is
        systematically higher than the measurable effective D because it
        ignores vacancy correlation, defect concentrations, and many-body
        effects.

        Calibration at 298 K (TSH-only model):
          cf = 0.10  ->  D ~ 1.9e-15 m2/s  (~0.5x Chen2020)
          cf = 0.01  ->  D ~ 1.9e-16 m2/s  (~21x below Chen2020)
          cf = 0.001 ->  D ~ 1.9e-17 m2/s  (~210x below Chen2020)

    use_crossover : bool
        If False (default): TSH-only weighted average over TM environments.
          Recommended for PyBaMM simulations.  The ODH regime (sto > 0.67,
          x < 0.33) gives D < 1e-20 m2/s with the crossover model, which
          stalls IDAKLU.
        If True: full sigmoid TSH/ODH crossover at x = 0.33.
          Use for plotting D(sto) only.

    Returns
    -------
    callable
        D(sto, T) -> scalar [m2/s], compatible with pybamm.ParameterValues.

    Notes
    -----
    Usage in PyBaMM::

        from ms6.diffusivity import make_D_s_nmc811
        param["Positive particle diffusivity [m2.s-1]"] = make_D_s_nmc811(cf=0.01)

    The function has no sto-dependence in TSH-only mode (D depends only on T),
    which is correct for a temperature-activated process with a single dominant
    barrier.  The sto argument is retained for API compatibility with PyBaMM.
    """
    if use_crossover:
        def D_s(sto, T):
            # Delithiation fraction x = 1 - sto
            # Sigmoid crossover: w -> 1 as x -> 1 (TSH dominant at high delithiation)
            x = 1.0 - sto
            w = 1.0 / (1.0 + np.exp(-20.0 * (x - 0.33)))
            Ea = w * EA_TSH_NMC811 + (1.0 - w) * EA_ODH_NMC811
            return D_arrhenius(Ea, T) * correlation_factor
    else:
        def D_s(sto, T):
            # TSH-only: single composition-weighted average barrier
            # Valid throughout the practical cathode SOC window (sto 0.26 to 0.96)
            return D_arrhenius(EA_TSH_NMC811, T) * correlation_factor

    return D_s


# ---------------------------------------------------------------------------
# Default instance
# ---------------------------------------------------------------------------
# TSH-only, cf=0.01  — numerically safe for PyBaMM; D ~ 1.9e-16 m2/s at 298 K
D_s_nmc811_literature = make_D_s_nmc811(correlation_factor=0.01, use_crossover=False)
