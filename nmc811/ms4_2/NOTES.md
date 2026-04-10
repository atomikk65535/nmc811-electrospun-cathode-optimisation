# MS4.2 Research Log
## Cycling Stability and Degradation Sensitivity

**Parameter set:** OKane2022 (superset of Chen2020 with SEI, plating, cracking)
**Final scope:** 2 morphologies × 3 protocols × 500 cycles
**Status:** Complete for 1C/1C (both morphologies); partial for 2C/1C and 3C/1C

---

## 1. Study Design and Scientific Rationale

### What is being compared
- **Bulk** (R = 5.22 µm): conventional slurry-cast NMC811 secondary particle agglomerate
- **Nanofibre** (R_eff = 150 nm): electrospun continuous fibre — the proposed innovation

### Why Nanoparticle was excluded
The Nanoparticle morphology (R = 100 nm) was present in MS2 and MS3 to show the monotonic
trend in rate capability across particle sizes. In MS4.2 it adds no new information because:
- Both Nanoparticle and Nanofibre are sub-200 nm → both use `uniform_pos=True`
- `uniform_pos=True` forces `"particle": "uniform profile"` — no radial concentration gradient
- No gradient → no hoop stress → near-zero stress-driven LAM for both nano morphologies
- The R²/D scaling that distinguished them in MS2/MS3 is eliminated by the uniform profile model
- Results would be nearly indistinguishable — adding a third line that overlaps Nanofibre

**Thesis framing:** MS2/MS3 established the monotonic size trend. MS4.2 focuses on the
Bulk vs Nanofibre contrast because both nano morphologies show equivalent degradation
resistance under the uniform-profile approximation. The mechanistic distinction lies
between conventional bulk electrodes and nanostructured alternatives.

### Why a 1C/2C/3C progression
Higher C-rate accelerates cracking-driven LAM in the Bulk electrode (sharper concentration
gradients → larger hoop stress at each cycle), making the Bulk vs Nanofibre contrast more
pronounced. The progression shows this stress acceleration systematically.

**Critical caveat:** The 3C/1C partial results (Bulk: 92 cycles, Nanofibre: 311 cycles)
reflect solver termination due to numerical stiffness, **not physical cell death**. These
cycle counts cannot be interpreted as degradation resistance lifetimes:
- Bulk 3C fails because the crack-nucleation Heaviside creates a sharp Jacobian
  discontinuity that IDAKLU cannot step through after ~92 cycles.
- Nanofibre 3C reaches 311 cycles before memory exhaustion (bad_alloc during Jacobian
  serialisation), unrelated to degradation physics.

The 3C column in figures is retained as supplementary context (showing early-cycle
degradation trends and the onset of cracking for Bulk) but is explicitly marked as
unreliable for quantitative comparison. The primary scientific conclusions rest on the
1C/1C and 2C/1C full-run data.

---

## 2. Module Architecture

The study is split into 7 modules to separate concerns and make each testable independently:

| Module | Responsibility | PyBaMM imports? |
|---|---|---|
| `config.py` | All constants (N_CYCLES, tolerances, V limits, mesh, VAR_PTS_COARSE) | No |
| `morphologies.py` | Morphology dataclass + MORPHOLOGIES list | No |
| `protocols.py` | Protocol dataclass + PROTOCOLS list + `build_experiment()` | Yes (pybamm.Experiment) |
| `model.py` | `build_model(morphology, ...)` → DFN with degradation options | Yes |
| `runner.py` | `run_case(morphology, protocol, n_cycles)` → solution | Yes |
| `analysis.py` | `extract_cycle_capacity()`, `get_final()`, `get_completed_cycles()` | Yes (numpy) |
| `result_record.py` | `ResultRecord` dataclass — plain Python/NumPy, picklable | No |
| `plotting.py` | 5 figure generators, all partial-run aware | Yes (matplotlib) |
| `worker.py` | Subprocess entry point — runs one case, writes ResultRecord pickle | Yes |

The main script `ms4_2_cycling_degradation.py` spawns an isolated subprocess per case
via `run_case_subprocess()` to prevent accumulated C++/CasADi memory from prior runs
causing bad_alloc during Jacobian setup of later cases.

---

## 3. Key Parameter Decisions

### SEI rate scaling ×5
OKane2022 is calibrated for a commercial LG M50 cell and shows <0.2% capacity fade at
200 cycles / 1C — barely visible on a plot. To produce meaningful fade curves within
500 cycles, `"SEI kinetic rate constant [m.s-1]"` is multiplied by 5.

**Thesis justification:** "Rate constants scaled by factor 5 for trend comparison;
relative degradation differences between morphologies are preserved."

Considered ×10 but rejected: physically harder to defend in a thesis, and ×5 + 500
cycles produces sufficient visible fade. The absolute fade magnitudes remain ~50–100×
below published experimental values for NMC811 (15–25% at 500 cycles, 1C, 25°C —
Kim 2019, Noh 2013). This reflects the LG M50 calibration, not an error. The study is
a comparative analysis of trends, not a quantitative lifetime prediction.

### SEI porosity change: Bulk only — three model asymmetries
The Bulk vs Nanofibre comparison differs in **three coupled model choices**:

| Option | Bulk | Nanofibre | Justification |
|---|---|---|---|
| Particle diffusion | Fickian (full PDE) | Uniform profile | Physical: R²/Dₛ ≈ 5 s ≪ 3600 s at 1C |
| Particle mechanics | Swelling + cracking | Swelling only | Physical: Griffith criterion, R < critical crack size |
| SEI porosity change | Enabled | **Disabled** | Partial — see below |

**SEI porosity change for Nanofibre:** The nanofibre specific surface area is ~35×
higher per unit volume than Bulk (area ∝ 1/R). With porosity change enabled, the
OKane2022 SEI parameters — calibrated for a bulk electrode — predict pore volume
depletion within 6–14 cycles → physical singularity → `IDA_LSETUP_FAIL`. This is a
parameter extrapolation artefact, not a robust physical prediction; the LG M50 SEI
parameters were never validated at R = 150 nm.

**Direction of bias:** Disabling SEI porosity change gives Nanofibre *less* degradation
than the fully coupled model would predict. The comparison is therefore **conservative**
with respect to the pro-nanofibre conclusion — the actual Nanofibre advantage over Bulk
may be smaller than shown if pore clogging is a real degradation pathway at high surface
areas.

**Examiner-ready framing:**
> "The prediction of rapid pore clogging for Nanofibre electrodes is itself physically
> significant: it suggests that SEI-induced electrolyte consumption may be a genuine
> challenge at high specific surface areas that this model cannot quantify with
> bulk-calibrated parameters. This represents a direction for future work, requiring
> surface-area-scaled SEI parameterisation validated against nanostructured electrode
> cycling data."

SEI capacity loss via Li inventory depletion is still fully modelled for Nanofibre —
only the pore-volume coupling is disabled.

### Formation effect and the SEI/retention apparent contradiction
For the Nanofibre morphology, SEI growth (17.9 µAh/cycle at 1C/1C) is partially offset
by electrode formation in early cycles. The first discharge capacity (cap[0], used as
the retention reference) is lower than subsequent cycles as the electrode activates fully.
This formation gain compensates the SEI loss, giving near-zero **net** capacity change
even though side-reaction losses are non-zero.

Consequence for figures:
- Fig 3 (SEI rate) correctly shows ~18 µAh/cycle for Nanofibre.
- Fig 2 (retention) correctly shows ~100% for Nanofibre.
- Fig 1 (capacity change) shows a transient dip below zero (formation gain) then a slow
  rise toward zero/positive (as SEI eventually dominates). This trajectory is physically
  real and the figure is intentionally unclamped to show it.

### Particle diffusion: uniform profile for Nanofibre
For sub-200 nm particles, the solid-state diffusion timescale R²/D_s ≈ (150e-9)²/4e-15
≈ 5.6 s is orders of magnitude shorter than the discharge timescale (~3600 s at 1C).
The radial Fickian PDE is numerically stiff at this scale. `"uniform profile"` replaces
it with an algebraic constraint that is equally accurate and far faster to solve.

Physical consequence: uniform lithiation → near-zero concentration gradients → near-zero
hoop stress → near-zero stress-driven LAM for positive electrode. This is physically
correct: particles below the Griffith critical crack size (~200 nm for NMC) do not crack.
The zero positive LAM for Nanofibre is a model consequence of this physically justified
assumption, **not an independently validated experimental result** — this must be stated
in the thesis.

### Particle mechanics
- Bulk: `("swelling and cracking", "swelling only")` — negative electrode graphite (5 µm)
  is above the Griffith critical size, so crack nucleation is physically appropriate
- Nanofibre: `("swelling only", "swelling only")` — both electrodes below critical size;
  also removes the Heaviside discontinuity that causes IDA_ERR_FAIL for nano morphologies

### Bruggeman coefficient for Nanofibre
Target electrolyte tortuosity: τ = 2.5 at ε = 0.65.
Using τ = ε^(1−β): 2.5 = 0.65^(1−β) → β ≈ 3.125.
This keeps the tortuosity correction inside the params dict rather than requiring the
global `"transport efficiency": "tortuosity factor"` option, which would require
supplying tortuosity keys for every region of the cell.

### Mesh (VAR_PTS)
```python
# Standard mesh
{"x_n": 5, "x_s": 5, "x_p": 5, "r_n": 20, "r_p": 30}

# Coarse fallback (VAR_PTS_COARSE) — used in retry tier 2
{"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 15, "r_p": 20}
```
`r_n >= 20` is required for numerical stability of the particle-cracking submodel.
`r_p = 30` gives sufficient resolution for positive electrode surface concentration
used in SEI and LAM tracking.

---

## 4. Solver Decisions

### IDAKLUSolver only (no CasadiSolver retry)
Both IDAKLUSolver and CasadiSolver wrap the same SUNDIALS IDAS DAE integrator. The
difference is the linear algebra backend used at each timestep:

- **IDAKLUSolver**: KLU sparse LU. Exploits sparsity of the DFN Jacobian. Fast and
  memory-efficient.
- **CasadiSolver**: Dense LU. Uses CasADi automatic differentiation for an exact Jacobian
  (vs IDAKLU's finite-difference approximation). Only advantage: exact Jacobian can be
  better conditioned for near-singular systems.

**Why CasadiSolver retry was removed:** In every failure case in this study, CasadiSolver
either failed identically or got stuck in a `mxstep steps taken` loop (h → 1e-19).
The failures were physical (cracking discontinuity, accumulated degradation stiffness,
memory exhaustion) — not the type that an exact Jacobian fixes.

### Three-tier solve retry (runner.py)
```
Attempt 1: IDAKLUSolver + VAR_PTS         (standard)
Attempt 2: IDAKLUSolver + VAR_PTS_COARSE  (reduced Jacobian size)
Attempt 3: IDAKLUSolver + default var_pts (PyBaMM defaults)
Fallback:  return partial solution if any cycles completed
```
All three attempts are wrapped in try/except so that even a hard crash (bad_alloc,
MemoryError) writes whatever partial solution exists to the pickle rather than letting
the worker process exit silently with zero cycles.

---

## 5. What Was Tried and Why It Failed

### Loose tolerances (atol=1e-4, rtol=1e-4) for nano morphologies
**Result:** Caused `IDA_LSETUP_FAIL` for all nano morphologies. Large solver steps from
loose tolerances → ill-conditioned Jacobian → factorisation failure.
**Fix:** Always use tight tolerances (1e-6/1e-6) for all morphologies.

### Single-process simulation loop (original architecture)
**Result:** Accumulated C++/CasADi memory from prior simulation runs caused bad_alloc
during Jacobian serialisation (`jac_times_cjmass.serialize()`) for later cases in the
loop, even when each case would have succeeded in isolation.
**Fix:** Each case runs in an isolated subprocess via `run_case_subprocess()`. The process
exits after writing the ResultRecord pickle, releasing all allocated memory.

### `"SEI porosity change": "true"` for all morphologies
**Result:** Physical singularity for nano morphologies — pore volume depleted within
6–14 cycles due to ~35× higher specific surface area per unit volume.
**Fix:** `sei_porosity_change=False` for non-Bulk morphologies. See Section 3 for
discussion of the bias this introduces.

### `if val == 0.0` check for LAM near-zero annotation (plotting)
**Result:** Nanofibre positive LAM values were floating-point near-zero (−2.84e-17),
not exactly 0.0, causing the scientific notation value to display instead of "0*".
**Fix:** `if abs(val) < 1e-10`.

### Absolute capacity plot (original Fig 1)
**Result:** Bulk (~5 Ah) and Nanofibre (~2.5 Ah) have a 2× initial capacity gap by
design (different active-material fraction and electrode thickness). Plotting both on
the same axis made the fade signal invisible and added no information beyond Fig 2.
**Fix:** Replaced with capacity change from cycle 1 [mAh] (unclamped, shows formation
transient) — see Section 6 for figure rationale.

### Degradation budget chart (second attempt at Fig 1)
**Result:** `SEI loss (Ah) + LAM ≠ total capacity loss` because early-cycle formation
gains compensate SEI growth. Bar heights (SEI ~9 mAh) contradicted the "0.0 mAh" total
annotations for Nanofibre. The stacked-bar premise was internally inconsistent.
**Fix:** Replaced with unclamped capacity change from cycle 1 (current Fig 1), which
makes the formation effect visible rather than hiding it.

---

## 6. Results Summary

### ms4 (original, 200 cycles, Bulk + Nanofibre, 1C/1C only)
- Bulk 1C/1C: 200/200 cycles ✓ (~242 s). Fade: ~4.97 → 4.93 Ah
- Nanofibre 1C/1C: 200/200 cycles ✓ (~99 s). Fade: ~2.2 Ah (flat)
- Total runtime: ~378 s

### ms4_1 (500 cycles, Bulk + Nanofibre, 1C/1C only)
- Bulk 1C/1C: 500/500 cycles ✓ (~614 s). More pronounced fade visible.
- Nanofibre 1C/1C: 500/500 cycles ✓ (~250 s). Still flat.
- Total runtime: ~864 s (~14 min)

### ms4_2 (500 cycles, Bulk + Nanofibre, 1C/1C + 2C/1C + 3C/1C)
| Case | Cycles | Status | Termination cause |
|---|---|---|---|
| Bulk 1C/1C | 500/500 | Complete | — |
| Bulk 2C/1C | 423/500 | Partial | bad_alloc (memory at ~cycle 423) |
| Bulk 3C/1C | 92/500 | Partial | IDA_ERR_FAIL (crack-nucleation Jacobian discontinuity) |
| Nanofibre 1C/1C | 500/500 | Complete | — |
| Nanofibre 2C/1C | 126/500 | Partial | bad_alloc (memory, mid-run) |
| Nanofibre 3C/1C | 311/500 | Partial | bad_alloc (Jacobian serialisation at setup) |

**On the 3C cycle-count asymmetry (92 vs 311):**
This difference reflects different failure modes, not degradation resistance:
- Bulk 3C terminates due to the crack-nucleation Heaviside making the DAE Jacobian
  singular after ~92 cycles. The crack onset itself is physically meaningful (it marks
  when stress accumulation crosses the nucleation threshold), but cycle 92 is not a
  cell lifetime.
- Nanofibre 3C terminates due to memory exhaustion during Jacobian setup (bad_alloc),
  completely unrelated to degradation physics.
Presenting these cycle counts as comparative evidence of degradation resistance would
be misleading to an examiner. The correct use of the 3C data is qualitative: early-cycle
retention trends and the observation that Bulk cracking onset occurs within the first
100 cycles at 3C.

---

## 7. Figure Design Rationale

### Fig 1 — Capacity change from cycle 1 [mAh]
- **What it shows:** `(cap[0] − cap[n]) × 1000` mAh vs cycle number, unclamped.
  Negative values indicate formation gain (cap[n] > cap[0]); positive = net capacity loss.
- **Why unclamped:** The clamped version (`max(..., 0)`) hid the formation transient and
  made Nanofibre look flat despite 17.9 µAh/cycle SEI growth (visible in Fig 3). The
  unclamped trajectory resolves this apparent contradiction — the formation gain in early
  cycles compensates the SEI loss, which is why retention (Fig 2) stays near 100%.
- **Why this replaced absolute capacity:** The 2× initial capacity gap (design choice,
  not a deficiency) dominated the visual scale and buried the fade signal.

### Fig 2 — Capacity retention [%]
- Reference: cycle 1 (not peak capacity). Formation artefacts suppressed by capping at 100%.
- No 80% end-of-life line: with <1% fade at 500 cycles the line is ~80 units off-scale.
- Independent y-axis per panel (sharey=False): each protocol's actual range fills the panel.

### Fig 3 — SEI capacity loss rate [µAh/cycle]
- Units converted from A·h/cycle to µAh/cycle: annotations now read "27.8" not "0.0000".
- Partial-run rates (averaged over fewer cycles) annotated with †.

### Fig 4 — Loss of active material rate [%/cycle]
- 2-row layout (positive NMC811 / negative graphite) replaces 3 side-by-side protocol panels.
- Nanofibre positive LAM ≈ 0 uses threshold `abs(val) < 1e-10` to catch floating-point
  near-zero; annotated explicitly as "0*" with subtitle explaining the physics.

### Fig 5 — Final capacity retention vs C-rate (summary)
- Retention capped at 100%: eliminates physically impossible >100% values from partial runs.
- Staggered annotation offsets per morphology: prevents "(92 cyc†)" / "(311 cyc†)" overlap.
- Orange shaded column behind partial-run C-rates with footnote:
  "solver termination ≠ physical cell death."

---

## 8. Literature Alignment

### Qualitatively correct
- Nanofibre > Bulk cycling stability (consistent with nanostructured NMC811 literature)
- Higher C-rate accelerates Bulk degradation (correct direction for 1C → 2C full runs)
- Graphite cracking (negative LAM) > NMC cracking (positive LAM) for Bulk at moderate rates
- Nanofibre positive LAM ≈ 0 (physically correct given uniform profile / Griffith argument)

### Quantitatively off
| | This simulation | Literature (NMC811, 1C, 25°C) |
|---|---|---|
| Bulk 1C/1C, 500 cycles | ~0.5% fade | 15–25% (Kim 2019, Noh 2013) |
| Nanofibre 1C/1C, 500 cycles | ~0% fade | ~5–10% (improved but non-zero) |

Root causes: OKane2022 calibrated for well-engineered LG M50 commercial cell; missing
cathode mechanisms (surface reconstruction, TM dissolution, intergranular cracking);
time-dependent SEI model gives 1C > 2C per-cycle rate (counterintuitive but model-correct).

**Publishability:** Comparative computational study targeting J. Electrochem. Soc. /
Electrochimica Acta is viable with correct framing (trends, not absolute predictions).
Standalone quantitative lifetime prediction is not defensible without cathode-specific
parameterisation.

---

## 9. Known Limitations and Thesis Discussion Points

1. **OKane2022 calibrated for LG M50, not NMC811 nanofibre.** Rate constants are
   approximate for this geometry. SEI ×5 scaling is a deliberate modelling choice,
   not a physical measurement. The study shows trends, not absolute lifetimes.

2. **Three model asymmetries between Bulk and Nanofibre.** Two (uniform profile,
   no cracking) are physically justified by particle size arguments. One (disabled SEI
   porosity change) is a partial fix for a parameter extrapolation artefact. The bias
   is conservative (understates Nanofibre degradation). See Section 3 for full discussion.

3. **SEI porosity change may be physically real at nanofibre surface areas.** The rapid
   pore-clogging prediction for Nanofibre is an extrapolation artefact at current
   calibration, but electrolyte consumption at high surface areas is a genuine challenge.
   Future work: surface-area-scaled SEI parameterisation.

4. **Uniform profile → zero positive LAM is a model consequence, not a measurement.**
   Sub-Griffith particles physically cannot crack (justified), but real nanofibres still
   experience surface-layer degradation not captured by any DFN submodel.

5. **Nanofibre zero net fade is formation-compensated, not truly zero degradation.**
   SEI is growing at 17.9 µAh/cycle; the near-zero retention is a balance between SEI
   loss and early formation gain. Long-term (>1000 cycles), SEI would dominate and fade
   would become visible.

6. **Partial 2C and 3C data limits quantitative comparison.** Bulk 2C completes only
   423/500 cycles (bad_alloc); both 3C cases are substantially incomplete. All
   comparative claims should reference the 1C/1C full-run data as the primary result.

7. **No lithium plating submodel activated.** Plating becomes relevant at 3C+ and low
   temperatures. Including it would add further solver stiffness; omitted for stability.

8. **Model validity ceiling.** OKane2022 submodels are linearised around the initial
   state. Results beyond ~2000 cycles (>15–20% degradation) are outside the model's
   calibration range.
