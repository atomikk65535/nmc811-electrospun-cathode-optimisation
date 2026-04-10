"""
MS4.2 DFN degradation model builder.

Public API
----------
build_model(morphology) -> pybamm.lithium_ion.DFN

Imports: pybamm, ms4_2.morphologies (type hint only).
Does NOT import config, protocols, runner, or plotting.
"""
import pybamm

from ms4_2.morphologies import Morphology


def build_model(
    morphology: Morphology,
    force_no_cracking: bool = False,
    sei_porosity_change: bool = True,
) -> pybamm.lithium_ion.DFN:
    """Build a DFN model with degradation physics for *morphology*.

    Degradation options (always applied)
    -------------------------------------
    SEI                    : solvent-diffusion limited
    SEI porosity change    : true (Bulk) / false (Nano — see below)
    particle mechanics     : (swelling and cracking, swelling only)
                             negative electrode cracks, positive swells only
    loss of active material: stress-driven

    Particle diffusion (morphology-dependent)
    -----------------------------------------
    uniform_pos=False (Bulk):
        particle: "Fickian diffusion"
        Full radial PDE for both electrodes.

    uniform_pos=True (Nanoparticle / Nanofibre):
        particle: ("Fickian diffusion", "uniform profile")
        For sub-200 nm particles the solid-state diffusion timescale
        R^2/D_s ~ 5 s is orders of magnitude shorter than the discharge
        timescale (~3600 s at 1C), making the radial Fickian PDE
        numerically stiff.  "uniform profile" replaces it with an algebraic
        constraint that is equally accurate at this scale and far faster to
        solve.  The physical side effect — near-zero concentration gradients
        => near-zero hoop stress => near-zero stress-driven LAM — is correct:
        particles below the Griffith critical size do not crack.

    Particle mechanics (morphology-dependent)
    -----------------------------------------
    uniform_pos=False (Bulk), force_no_cracking=False:
        mechanics: ("swelling and cracking", "swelling only")
        Full crack-nucleation Heaviside on the negative electrode is included
        because graphite particles at 5 µm are above the Griffith critical size.

    uniform_pos=True (Nanoparticle / Nanofibre), or force_no_cracking=True:
        mechanics: ("swelling only", "swelling only")
        Particle cracking in the negative electrode introduces a Heaviside
        discontinuity that makes the DAE Jacobian singular for these morphologies
        (IDA_LSETUP_FAIL at a fixed time step, irrespective of tolerance).
        Physically justified: nano-scale graphite fragments and nano-oxide
        particles are both below the Griffith critical crack size, so
        crack-nucleation mechanics are inapplicable.
        force_no_cracking=True is used as a last-resort solver fallback for
        Bulk at high C-rates, where the Heaviside triggers IDA_ERR_FAIL.

    Parameters
    ----------
    morphology : Morphology
    force_no_cracking : bool
        If True, override to ("swelling only", "swelling only") regardless of
        morphology.  Used by runner.py as a third-attempt solver fallback.
    sei_porosity_change : bool
        If True (default), enable pore-volume reduction by SEI growth.
        sei_porosity_change=False disables pore-volume reduction by SEI.
        Required for Nanofibre: small radius (150 nm) gives ~1000x higher
        specific surface area than Bulk, depleting pore volume within ~6
        cycles when porosity change is enabled (physical singularity →
        IDA_LSETUP_FAIL). SEI capacity loss via Li inventory is still
        modelled — only the pore-clogging coupling is removed.
    """
    if morphology.uniform_pos or force_no_cracking:
        particle_opt = ("Fickian diffusion", "uniform profile") if morphology.uniform_pos else "Fickian diffusion"
        mechanics_opt = ("swelling only", "swelling only")
    else:
        particle_opt = "Fickian diffusion"
        mechanics_opt = ("swelling and cracking", "swelling only")

    options = {
        "SEI"                    : "solvent-diffusion limited",
        "SEI porosity change"    : "true" if sei_porosity_change else "false",
        "particle mechanics"     : mechanics_opt,
        "loss of active material": "stress-driven",
        "particle"               : particle_opt,
    }

    return pybamm.lithium_ion.DFN(options=options)
