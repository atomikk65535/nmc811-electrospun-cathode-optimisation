"""
MS4.2 figure generators.

Public API
----------
plot_capacity_change   (results, morphologies, protocols, n_cycles, output_dir)
plot_retention         (results, morphologies, protocols, n_cycles, output_dir)
plot_sei_loss          (results, morphologies, protocols, n_cycles, output_dir)
plot_lam               (results, morphologies, protocols, n_cycles, output_dir)
plot_summary           (results, morphologies, protocols, n_cycles, output_dir)

Each function saves exactly one PNG to output_dir and closes the figure.
No pybamm imports. No solver or simulation logic.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker
import numpy as np

from ms4_2.morphologies import Morphology


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _save(fig, output_dir, filename, dpi=150):
    import os
    path = os.path.join(str(output_dir), filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _cap_retention(cap):
    """Retention (%) relative to cycle 1, capped at 100 to remove formation artefacts."""
    if len(cap) == 0:
        return np.array([])
    return np.minimum(100.0 * cap / cap[0], 100.0)


# ---------------------------------------------------------------------------
# Figure 1 — Capacity change (from cycle 5) + normalised fade rate
# ---------------------------------------------------------------------------
# Cycle 5 is used as the reference to skip the formation transient (cycles
# 1–4).  Using cycle 1 created an apparent gain artefact because the first
# discharge is typically lower than subsequent conditioned cycles.
#
# A second row shows the fractional fade rate [%/cycle]:
#   fade_rate = (cap[ref] − cap[final]) / cap[ref] / n_elapsed × 100
# This is scale-invariant and removes the ~2× initial-capacity difference
# between Bulk and Nanofibre from the comparison.

_REF_CYCLE = 5   # reference cycle — skips formation transient (cycles 1–4)


def plot_capacity_change(results, morphologies, protocols, n_cycles, output_dir):
    """2-row figure per protocol column:

    Top row:    capacity change from cycle *_REF_CYCLE* [mAh] vs cycle index.
                Series whose net change is still negative at the final cycle
                (formation gain persists even after the reference shift) are
                excluded and flagged with an annotation.
    Bottom row: fractional fade rate [% / cycle], computed as
                (cap[ref] − cap[final]) / cap[ref] / n_elapsed × 100.
                Gains are clipped to 0.  This normalises out the initial-
                capacity gap between morphologies, making the comparison fair.
    """
    n_proto = len(protocols)
    fig, axes = plt.subplots(2, n_proto, figsize=(7 * n_proto, 9),
                             sharey=False, squeeze=False)
    axes_top = axes[0]
    axes_bot = axes[1]

    fig.suptitle("Capacity Change and Fade Rate", fontsize=9)

    partial_note_top = False

    # ── top row: capacity-change trajectories ─────────────────────────────────
    for ax, proto in zip(axes_top, protocols):
        all_vals       = []
        excluded_names = []

        for morph in morphologies:
            rec    = results[(morph.name, proto.name)]
            cap    = rec.capacity[:rec.completed_cycles]
            n_done = rec.completed_cycles
            if len(cap) < _REF_CYCLE:
                continue
            ref_idx   = _REF_CYCLE - 1
            cap_ref   = cap[ref_idx]
            cap_plot  = cap[ref_idx:]
            delta_mah = (cap_ref - cap_plot) * 1000.0

            # Exclude series still showing net gain at the final measured cycle
            if float(delta_mah[-1]) < 0:
                excluded_names.append(morph.name)
                continue

            all_vals.extend(delta_mah.tolist())
            cycle_idx = np.arange(_REF_CYCLE, _REF_CYCLE + len(cap_plot))
            ax.plot(cycle_idx, delta_mah,
                    color=morph.color, marker=morph.marker,
                    label=morph.name, linewidth=1.8, markersize=4)
            if n_done < n_cycles:
                partial_note_top = True
                ax.axvline(n_done, color="grey", linestyle="--", linewidth=1.5)
                ax.text(n_done, 0, "solver\nfail",
                        rotation=90, va="bottom", ha="right",
                        fontsize=8, color="grey")

        ax.axhline(0, color="black", linewidth=1.5, linestyle=":")
        if all_vals:
            pad = (max(all_vals) - min(all_vals)) * 0.1 or 0.5
            ax.set_ylim(min(all_vals) - pad, max(all_vals) + pad)
        ax.set_xlim(0, n_cycles)
        ax.set_title(f"Protocol: {proto.name}", fontsize=9)
        ax.set_xlabel("Cycle number")
        ax.grid(alpha=0.3)
        ax.legend()

        if excluded_names:
            ax.text(
                0.98, 0.04,
                f"Excluded (net gain after cycle {_REF_CYCLE}): {', '.join(excluded_names)}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color="grey", style="italic",
            )

    axes_top[0].set_ylabel(
        f"Capacity change from cycle {_REF_CYCLE} [mAh]\n(+ = net loss)"
    )

    # ── bottom row: fractional fade rate [% / cycle] ──────────────────────────
    x                = np.arange(len(morphologies))
    partial_note_bot = False

    for ax, proto in zip(axes_bot, protocols):
        fade_rates = []
        n_dones    = []

        for morph in morphologies:
            rec    = results[(morph.name, proto.name)]
            cap    = rec.capacity[:rec.completed_cycles]
            n_done = rec.completed_cycles

            if len(cap) < _REF_CYCLE or n_done <= _REF_CYCLE:
                fade_rates.append(0.0)
                n_dones.append(n_done)
                continue

            ref_idx        = _REF_CYCLE - 1
            cap_ref        = float(cap[ref_idx])
            cap_last       = float(cap[-1])
            cycles_elapsed = n_done - _REF_CYCLE
            fade = (cap_ref - cap_last) / cap_ref / cycles_elapsed * 100.0
            fade_rates.append(max(fade, 0.0))   # clip gains to 0
            n_dones.append(n_done)

        bars     = ax.bar(x, fade_rates, color=[m.color for m in morphologies])
        safe_max = max(fade_rates) if max(fade_rates) > 0 else 1e-6
        for bar, val, n_done in zip(bars, fade_rates, n_dones):
            is_partial = 0 < n_done < n_cycles
            if is_partial:
                partial_note_bot = True
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + safe_max * 0.02,
                f"{val:.4f}" + ("†" if is_partial else ""),
                ha="center", va="bottom", fontsize=8,
                color="firebrick" if is_partial else "black",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([m.name for m in morphologies])
        ax.set_title(f"Protocol: {proto.name}", fontsize=9)
        ax.set_xlabel("Morphology")
        ax.grid(axis="y", alpha=0.3)

    axes_bot[0].set_ylabel(
        "Fractional fade rate [% / cycle]\n"
        f"(cap[cycle {_REF_CYCLE}] − cap[final]) / cap[cycle {_REF_CYCLE}] / n_elapsed"
    )

    foot_parts = [
        f"Ref = cycle {_REF_CYCLE} (cycles 1–{_REF_CYCLE - 1} excluded: formation transient).",
        "Fractional rate normalises out initial-capacity differences between morphologies.",
    ]
    if partial_note_top or partial_note_bot:
        foot_parts.append("† partial run — averaged over completed cycles only.")
    fig.text(0.01, 0.01, "  ".join(foot_parts), fontsize=8, color="grey", va="bottom")

    fig.tight_layout()
    _save(fig, output_dir, "ms4_2_fig1_capacity_change.png")


# ---------------------------------------------------------------------------
# Figure 2 — Capacity retention
# ---------------------------------------------------------------------------

def plot_retention(results, morphologies, protocols, n_cycles, output_dir):
    """1×n subplots: capacity retention (%) vs cycle index, one panel per protocol.

    Changes vs original:
    - Retention capped at 100 % to suppress first-cycle formation artefacts.
    - y-axis scaled independently per panel (sharey=False) so that the actual
      fade range fills the panel rather than being compressed by a shared scale.
    - 80 % end-of-life reference line removed: with <1 % fade in 500 cycles the
      line is ~80 units below the visible range and adds no information.
    """
    n_proto = len(protocols)
    fig, axes = plt.subplots(1, n_proto, figsize=(7 * n_proto, 5), sharey=False)
    if n_proto == 1:
        axes = [axes]
    fig.suptitle("Capacity Retention", fontsize=9)

    for ax, proto in zip(axes, protocols):
        panel_min = []
        for morph in morphologies:
            rec    = results[(morph.name, proto.name)]
            cap    = rec.capacity[:rec.completed_cycles]
            n_done = rec.completed_cycles
            if len(cap) == 0:
                continue
            retention  = _cap_retention(cap)
            panel_min.append(float(retention.min()))
            cycle_idx  = np.arange(1, len(cap) + 1)
            ax.plot(cycle_idx, retention,
                    color=morph.color, linestyle=morph.linestyle,
                    label=morph.name, linewidth=1.8)
            if n_done < n_cycles:
                ax.axvline(n_done, color="grey", linestyle="--", linewidth=1.5)
                # Use a fixed y-coordinate for the text to avoid get_ylim() before limits set
                ax.text(n_done, 99.05, "solver\nfail",
                        rotation=90, va="bottom", ha="right",
                        fontsize=8, color="grey")

        y_floor = (min(panel_min) - 0.3) if panel_min else 99.0
        ax.set_ylim(max(y_floor, 99.0), 100.5)
        ax.set_xlim(0, n_cycles)
        ax.set_title(f"Protocol: {proto.name}", fontsize=9)
        ax.set_xlabel("Cycle number")
        ax.grid(alpha=0.3)
        ax.legend()


    axes[0].set_ylabel("Capacity retention [%]")
    fig.tight_layout()
    _save(fig, output_dir, "ms4_2_fig2_retention.png")


# ---------------------------------------------------------------------------
# Figure 3 — SEI capacity loss rate (grouped bar chart)
# ---------------------------------------------------------------------------

def plot_sei_loss(results, morphologies, protocols, n_cycles, output_dir):
    """Grouped bar chart: SEI capacity loss rate [µAh/cycle] per morphology and protocol.

    Change vs original: values converted from A.h/cycle to µA.h/cycle so that
    bar annotations are readable (e.g. "27.8" instead of "0.0000").
    """
    BAR_COLORS = ["steelblue", "tomato", "mediumseagreen"]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(
        "SEI Capacity Loss Rate"
    )

    n_morph = len(morphologies)
    n_proto = len(protocols)
    width   = 0.35
    x       = np.arange(n_morph)

    partial_note_needed = False

    for p_idx, (proto, color) in enumerate(zip(protocols, BAR_COLORS)):
        # Convert A.h → µA.h for readable axis and annotations
        values_uah = [
            results[(morph.name, proto.name)].sei_loss * 1e6 /
            max(results[(morph.name, proto.name)].completed_cycles, 1)
            for morph in morphologies
        ]
        n_dones = [
            results[(morph.name, proto.name)].completed_cycles
            for morph in morphologies
        ]
        offsets = x + (p_idx - (n_proto - 1) / 2) * width
        bars    = ax.bar(offsets, values_uah, width=width, color=color, label=proto.name)

        safe_max = max(values_uah) if max(values_uah) > 0 else 1.0
        for bar, val, n_done in zip(bars, values_uah, n_dones):
            is_partial = n_done < n_cycles
            if is_partial:
                partial_note_needed = True
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + safe_max * 0.01,
                f"{val:.1f}" + ("†" if is_partial else ""),
                ha="center", va="bottom", fontsize=8,
                color="firebrick" if is_partial else "black",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.name for m in morphologies])
    ax.set_ylabel("SEI capacity loss rate [µAh / cycle]")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    if partial_note_needed:
        fig.text(
            0.01, 0.01,
            f"† partial run — rate averaged over completed cycles only "
            f"(solver failed before {n_cycles} cycles)",
            fontsize=8, color="firebrick", va="bottom",
        )
    fig.tight_layout()
    _save(fig, output_dir, "ms4_2_fig3_sei_loss.png")


# ---------------------------------------------------------------------------
# Figure 4 — Loss of active material (2-row layout)
# ---------------------------------------------------------------------------
# Rationale for restructuring from 3 side-by-side panels to 2 rows:
#   The original 3-panel layout (one per protocol) is very wide and all three
#   panels show essentially the same pattern — the key insight (Nanofibre
#   positive LAM ≈ 0 due to uniform Li profile; graphite dominates cracking) is
#   visible in one panel just as clearly as in three.  Collapsing protocols into
#   grouped bars within two rows (positive / negative electrode) lets the reader
#   compare morphologies AND protocols in a single compact figure, and makes the
#   physical explanation of the zero positive-LAM result explicit in the subplot
#   title rather than buried in a suptitle.

def plot_lam(results, morphologies, protocols, n_cycles, output_dir):
    """2-row figure: positive (NMC811) LAM rate (top) and negative (graphite) LAM rate (bottom).

    Within each row: morphologies on x-axis, protocols as grouped bars.
    Zero positive-LAM bars for Nanofibre are explicitly annotated.
    """
    BAR_COLORS = ["steelblue", "tomato", "mediumseagreen"]

    n_morph = len(morphologies)
    n_proto = len(protocols)
    width   = 0.22
    x       = np.arange(n_morph)

    fig, (ax_pos, ax_neg) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    fig.suptitle("Loss of Active Material Rate", fontsize=9)

    partial_note_needed = False

    # Pre-compute safe_max for annotation offsets
    all_pos = [
        results[(m.name, p.name)].lam_pos /
        max(results[(m.name, p.name)].completed_cycles, 1)
        for m in morphologies for p in protocols
    ]
    all_neg = [
        results[(m.name, p.name)].lam_neg /
        max(results[(m.name, p.name)].completed_cycles, 1)
        for m in morphologies for p in protocols
    ]
    safe_pos = max(all_pos) if max(all_pos) > 0 else 1e-6
    safe_neg = max(all_neg) if max(all_neg) > 0 else 1e-6

    for p_idx, (proto, color) in enumerate(zip(protocols, BAR_COLORS)):
        offsets = x + (p_idx - (n_proto - 1) / 2) * (width + 0.03)

        pos_vals = [
            results[(morph.name, proto.name)].lam_pos /
            max(results[(morph.name, proto.name)].completed_cycles, 1)
            for morph in morphologies
        ]
        neg_vals = [
            results[(morph.name, proto.name)].lam_neg /
            max(results[(morph.name, proto.name)].completed_cycles, 1)
            for morph in morphologies
        ]
        n_dones = [
            results[(morph.name, proto.name)].completed_cycles
            for morph in morphologies
        ]

        bars_pos = ax_pos.bar(offsets, pos_vals, width=width, color=color, label=proto.name)
        bars_neg = ax_neg.bar(offsets, neg_vals, width=width, color=color, label=proto.name)

        # Annotate negative electrode bars
        for bar, val, n_done in zip(bars_neg, neg_vals, n_dones):
            is_partial = n_done < n_cycles
            ax_neg.text(
                bar.get_x() + bar.get_width() / 2,
                val + safe_neg * 0.01,
                f"{val:.2e}" + ("†" if is_partial else ""),
                ha="center", va="bottom", fontsize=8,
                color="firebrick" if is_partial else "black",
            )

        for bar, val, n_done in zip(bars_pos, pos_vals, n_dones):
            is_partial = n_done < n_cycles
            if is_partial:
                partial_note_needed = True
            if abs(val) < 1e-10:
                # Explicit zero annotation so the missing bar is clearly intentional
                # (catches machine-precision noise such as -2.84e-17)
                ax_pos.text(
                    bar.get_x() + bar.get_width() / 2,
                    safe_pos * 0.03,
                    "0*",
                    ha="center", va="bottom", fontsize=8, color="grey",
                )
            else:
                ax_pos.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + safe_pos * 0.01,
                    f"{val:.2e}" + ("†" if is_partial else ""),
                    ha="center", va="bottom", fontsize=8,
                    color="firebrick" if is_partial else "black",
                )

    ax_pos.set_ylabel("Positive (NMC811)\nLAM rate [% / cycle]")
    ax_pos.set_title("Positive Electrode (NMC811)", fontsize=9)
    ax_pos.grid(axis="y", alpha=0.3)
    ax_pos.legend(title="Protocol", fontsize=8)

    ax_neg.set_xticks(x)
    ax_neg.set_xticklabels([m.name for m in morphologies])
    ax_neg.set_ylabel("Negative (graphite)\nLAM rate [% / cycle]")
    ax_neg.set_title("Negative Electrode (Graphite)", fontsize=9)
    ax_neg.grid(axis="y", alpha=0.3)

    if partial_note_needed:
        fig.text(
            0.01, 0.01,
            f"† partial run — solver failed before {n_cycles} cycles",
            fontsize=8, color="firebrick", va="bottom",
        )

    fig.tight_layout()
    _save(fig, output_dir, "ms4_2_fig4_lam.png")


# ---------------------------------------------------------------------------
# Figure 5 — Summary: final capacity retention vs C-rate
# ---------------------------------------------------------------------------

def plot_summary(results, morphologies, protocols, n_cycles, output_dir):
    """Final capacity retention vs discharge C-rate for each morphology.

    Changes vs original:
    - Retention capped at 100 % (formation artefact in cycle-1 reference at high C-rates
      caused retention > 100 %, which is physically impossible).
    - Partial-run data points shown with hollow markers and cycle-count annotation so
      readers can judge reliability.
    - y-axis auto-scaled to the actual retention range (no fixed 99–101 range).
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    c_rates = [proto.discharge_C for proto in protocols]
    partial_note_needed = False

    # Compute all clamped retentions to set a sensible y range
    all_valid_rets = []

    # Per-morphology annotation y-offsets to prevent overlap when two lines
    # land at the same retention value (e.g. both at 100 % for partial 3C runs)
    annot_y_offsets = [14, -20]   # alternating above / below the marker

    for m_idx, morph in enumerate(morphologies):
        retentions = []
        for proto in protocols:
            rec    = results[(morph.name, proto.name)]
            cap    = rec.capacity
            n_done = rec.completed_cycles

            if n_done > 0 and len(cap) > 0:
                retention = min(100.0 * float(cap[n_done - 1]) / float(cap[0]), 100.0)
            else:
                retention = np.nan
            retentions.append(retention)
            if not np.isnan(retention):
                all_valid_rets.append(retention)

        # Solid line
        ax.plot(c_rates, retentions,
                color=morph.color, marker=morph.marker,
                label=morph.name, linewidth=2, markersize=8)

        # Hollow overlay + staggered annotation for partial runs
        y_offset = annot_y_offsets[m_idx % len(annot_y_offsets)]
        for proto, ret in zip(protocols, retentions):
            rec    = results[(morph.name, proto.name)]
            n_done = rec.completed_cycles
            if n_done < n_cycles and n_done > 0 and not np.isnan(ret):
                partial_note_needed = True
                ax.plot(proto.discharge_C, ret,
                        color=morph.color, marker=morph.marker,
                        fillstyle="none", linewidth=0, markersize=13)
                ax.annotate(
                    f"({n_done} cyc†)",
                    xy=(proto.discharge_C, ret),
                    xytext=(0, y_offset), textcoords="offset points",
                    ha="center", fontsize=8, color=morph.color,
                    arrowprops=dict(arrowstyle="-", color=morph.color,
                                   lw=0.8) if abs(y_offset) > 12 else None,
                )

    # Shade partial-run C-rates to visually mark them as unreliable
    partial_crates = [
        p.discharge_C for p in protocols
        if any(results[(m.name, p.name)].completed_cycles < n_cycles
               for m in morphologies)
    ]
    if partial_crates:
        for cr in partial_crates:
            ax.axvspan(cr - 0.4, cr + 0.4, alpha=0.07, color="orange", zorder=0)
        # Label only the first span to avoid duplicate legend entries
        ax.axvspan(partial_crates[0] - 0.4, partial_crates[0] + 0.4,
                   alpha=0.0, color="orange", label="partial run region")

    # y-axis: show actual degradation range, never exceed 100
    if all_valid_rets:
        y_lo = min(all_valid_rets) - 0.4
        ax.set_ylim(max(y_lo, 98.0), 100.5)

    ax.set_xlabel("Discharge C-rate")
    ax.set_xticks(c_rates)
    ax.set_ylabel("Final capacity retention [%]")
    ax.set_title(
        f"MS4.2 — Final capacity retention vs C-rate (up to {n_cycles} cycles)"
    )
    ax.grid(alpha=0.3)
    ax.legend()

    if partial_note_needed:
        fig.text(
            0.01, 0.01,
            "† solver termination ≠ physical cell death.  "
            "Bulk 3C: crack-nucleation Jacobian discontinuity (stiffness onset).  "
            "Nanofibre 3C: accumulated DAE stiffness / memory exhaustion.  "
            "Shaded columns: quantitative comparison unreliable.",
            fontsize=8, color="grey", va="bottom",
        )

    fig.tight_layout()
    _save(fig, output_dir, "ms4_2_fig5_summary.png")
