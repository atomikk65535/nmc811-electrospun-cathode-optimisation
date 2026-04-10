"""
MS4.1 figure generators.

Public API
----------
plot_capacity_fade(results, morphologies, protocols, n_cycles, output_dir)
plot_retention    (results, morphologies, protocols, n_cycles, output_dir)
plot_sei_loss     (results, morphologies, protocols, n_cycles, output_dir)
plot_lam          (results, morphologies, protocols, n_cycles, output_dir)

Each function saves exactly one PNG to output_dir and closes the figure.
No pybamm imports. No solver or simulation logic.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from ms4_1.analysis import extract_cycle_capacity, get_final, get_completed_cycles
from ms4_1.morphologies import Morphology

# Reference cycle for capacity-change plots — skips formation transient (cycles 1–4)
_REF_CYCLE = 5


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _save(fig, output_dir, filename, dpi=150):
    import os
    path = os.path.join(str(output_dir), filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 1 — Capacity change from cycle _REF_CYCLE + normalised fade rate
# ---------------------------------------------------------------------------
# Cycle _REF_CYCLE is used as the reference to skip the formation transient
# (cycles 1–4 typically show lower capacity than conditioned cycles, creating
# an artefactual "gain" when referenced from cycle 1).
#
# Second row: fractional fade rate [%/cycle] normalises out the initial-
# capacity difference between morphologies (e.g. 4.95 Ah Bulk vs 2.2 Ah
# Nanofibre), making cross-morphology comparison fair.

def plot_capacity_fade(results, morphologies, protocols, n_cycles, output_dir):
    """2-row figure per protocol column.

    Top row:    capacity change from cycle *_REF_CYCLE* [mAh] vs cycle index.
                Series whose net change is still negative at the final cycle
                (gain persists even after the reference shift) are excluded
                and annotated.
    Bottom row: fractional fade rate [% / cycle]:
                (cap[ref] − cap[final]) / cap[ref] / n_elapsed × 100.
                Gains clipped to 0.  Normalises out initial-capacity gap.
    """
    n_proto = len(protocols)
    fig, axes = plt.subplots(2, n_proto, figsize=(7 * n_proto, 9),
                             sharey=False, squeeze=False)
    axes_top = axes[0]
    axes_bot = axes[1]

    fig.suptitle(
        f"MS4.1 \u2014 Capacity change from cycle {_REF_CYCLE} over {n_cycles} cycles\n"
        f"Top: cumulative loss [mAh] (ref = cycle {_REF_CYCLE})  |  "
        "Bottom: fractional fade rate [%/cycle] (gains clipped to 0)"
    )

    partial_note = False

    # ── top row ───────────────────────────────────────────────────────────────
    for ax, proto in zip(axes_top, protocols):
        all_vals = []
        excluded = []

        for morph in morphologies:
            sol    = results[(morph.name, proto.name)]
            cap    = extract_cycle_capacity(sol)
            n_done = get_completed_cycles(sol, n_cycles)
            cap    = cap[:n_done]
            if len(cap) < _REF_CYCLE:
                continue
            ref_idx   = _REF_CYCLE - 1
            cap_ref   = cap[ref_idx]
            cap_plot  = cap[ref_idx:]
            delta_mah = (cap_ref - cap_plot) * 1000.0

            # Exclude series that still show net gain at the final cycle
            if float(delta_mah[-1]) < 0:
                excluded.append(morph.name)
                continue

            all_vals.extend(delta_mah.tolist())
            cycle_idx = np.arange(_REF_CYCLE, _REF_CYCLE + len(cap_plot))
            ax.plot(cycle_idx, delta_mah,
                    color=morph.color, marker=morph.marker,
                    label=morph.name, linewidth=1.5, markersize=4)
            if n_done < n_cycles:
                partial_note = True
                ax.axvline(n_done, color="grey", linestyle="--", linewidth=1.0)
                ax.text(n_done, 0, "solver\nfail",
                        rotation=90, va="bottom", ha="right",
                        fontsize=7, color="grey")

        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        if all_vals:
            pad = (max(all_vals) - min(all_vals)) * 0.1 or 0.5
            ax.set_ylim(min(all_vals) - pad, max(all_vals) + pad)
        ax.set_xlim(0, n_cycles)
        ax.set_title(f"Protocol: {proto.name}")
        ax.set_xlabel("Cycle number")
        ax.grid(alpha=0.3)
        ax.legend()

        if excluded:
            ax.text(
                0.98, 0.04,
                f"Excluded (net gain after cycle {_REF_CYCLE}): {', '.join(excluded)}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color="grey", style="italic",
            )

    axes_top[0].set_ylabel(
        f"Capacity change from cycle {_REF_CYCLE} [mAh]\n(+ = net loss)"
    )

    # ── bottom row: fractional fade rate ──────────────────────────────────────
    x = np.arange(len(morphologies))

    for ax, proto in zip(axes_bot, protocols):
        fade_rates = []
        n_dones    = []

        for morph in morphologies:
            sol    = results[(morph.name, proto.name)]
            cap    = extract_cycle_capacity(sol)
            n_done = get_completed_cycles(sol, n_cycles)
            cap    = cap[:n_done]

            if len(cap) < _REF_CYCLE or n_done <= _REF_CYCLE:
                fade_rates.append(0.0)
                n_dones.append(n_done)
                continue

            ref_idx        = _REF_CYCLE - 1
            cap_ref        = float(cap[ref_idx])
            cap_last       = float(cap[-1])
            cycles_elapsed = n_done - _REF_CYCLE
            fade = (cap_ref - cap_last) / cap_ref / cycles_elapsed * 100.0
            fade_rates.append(max(fade, 0.0))
            n_dones.append(n_done)

        bars     = ax.bar(x, fade_rates, color=[m.color for m in morphologies])
        safe_max = max(fade_rates) if max(fade_rates) > 0 else 1e-6
        for bar, val, n_done in zip(bars, fade_rates, n_dones):
            is_partial = 0 < n_done < n_cycles
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + safe_max * 0.02,
                f"{val:.4f}" + ("\u2020" if is_partial else ""),
                ha="center", va="bottom", fontsize=8,
                color="firebrick" if is_partial else "black",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([m.name for m in morphologies])
        ax.set_title(f"Protocol: {proto.name}")
        ax.set_xlabel("Morphology")
        ax.grid(axis="y", alpha=0.3)

    axes_bot[0].set_ylabel(
        "Fractional fade rate [% / cycle]\n"
        f"(cap[cycle {_REF_CYCLE}] \u2212 cap[final]) / cap[cycle {_REF_CYCLE}] / n_elapsed"
    )

    foot_parts = [
        f"Ref = cycle {_REF_CYCLE} (cycles 1\u2013{_REF_CYCLE - 1} excluded: formation transient).",
        "Fractional rate normalises out initial-capacity differences between morphologies.",
    ]
    if partial_note:
        foot_parts.append("\u2020 partial run \u2014 averaged over completed cycles only.")
    fig.text(0.01, 0.01, "  ".join(foot_parts), fontsize=7, color="grey", va="bottom")

    fig.tight_layout()
    _save(fig, output_dir, "ms4_1_fig1_capacity_fade.png")



# ---------------------------------------------------------------------------
# Figure 2 — Capacity retention
# ---------------------------------------------------------------------------

def plot_retention(results, morphologies, protocols, n_cycles, output_dir):
    """1×n subplots: capacity retention (%) vs cycle index, one panel per protocol."""
    n_proto = len(protocols)
    if n_proto == 1:
        fig, ax_single = plt.subplots(1, 1, figsize=(7, 5))
        axes = [ax_single]
    else:
        fig, axes = plt.subplots(1, n_proto, figsize=(7 * n_proto, 5), sharey=True)
    fig.suptitle(f"MS4.1 \u2014 Capacity retention over {n_cycles} cycles")

    for ax, proto in zip(axes, protocols):
        all_retentions = []
        for morph in morphologies:
            sol = results[(morph.name, proto.name)]
            cap = extract_cycle_capacity(sol)
            n_done = get_completed_cycles(sol, n_cycles)
            cap = cap[:n_done]
            retention = 100.0 * cap / cap[0]
            all_retentions.extend(retention.tolist())
            cycle_idx = np.arange(1, len(cap) + 1)
            ax.plot(
                cycle_idx, retention,
                color=morph.color,
                marker=morph.marker,
                label=morph.name,
                linewidth=1.5,
                markersize=4,
            )
            if n_done < n_cycles:
                ax.axvline(
                    n_done, color="grey", linestyle="--", linewidth=1.0,
                )
                ax.text(
                    n_done, ax.get_ylim()[0],
                    "solver fail", rotation=90, va="bottom", ha="right",
                    fontsize=7, color="grey",
                )
        # 80 % end-of-life line
        ax.axhline(80, color="red", linestyle="--", linewidth=1.2, label="80 % end-of-life")
        y_min = min(all_retentions) if all_retentions else 68.0
        ax.set_ylim(max(y_min - 1.0, 68), 101)
        ax.set_title(f"Protocol: {proto.name}")
        ax.set_xlabel("Cycle number")
        ax.grid(alpha=0.3)
        ax.legend()

        # ── nanofibre-specific zoomed inset ──────────────────────────────
        # The shared y-axis (down to ~68 %) makes sub-0.05 % nanofibre fade
        # invisible.  A zoomed inset at 99.95–100.05 % reveals whatever fade
        # exists without hiding it behind the wide shared scale.
        nf_morph = next(
            (m for m in morphologies if "nanofibre" in m.name.lower()), None
        )
        if nf_morph is not None:
            nf_sol = results[(nf_morph.name, proto.name)]
            nf_cap = extract_cycle_capacity(nf_sol)
            nf_n   = get_completed_cycles(nf_sol, n_cycles)
            nf_cap = nf_cap[:nf_n]
            if len(nf_cap) > 0:
                nf_ret = 100.0 * nf_cap / nf_cap[0]
                nf_cyc = np.arange(1, len(nf_cap) + 1)
                axins  = ax.inset_axes([0.52, 0.55, 0.45, 0.40])
                axins.plot(
                    nf_cyc, nf_ret,
                    color=nf_morph.color, marker=nf_morph.marker,
                    linewidth=1.0, markersize=2,
                    markevery=max(1, len(nf_cyc) // 20),
                )
                axins.set_ylim(99.95, 100.05)
                axins.set_xlim(0, n_cycles)
                axins.set_title(f"{nf_morph.name} (zoomed)", fontsize=6)
                axins.tick_params(labelsize=6)
                axins.yaxis.set_major_formatter(
                    matplotlib.ticker.FormatStrFormatter("%.3f")
                )
                axins.grid(alpha=0.3)
                ax.indicate_inset_zoom(axins, edgecolor="grey", alpha=0.5)

    axes[0].set_ylabel("Capacity retention [%]")
    fig.tight_layout()
    _save(fig, output_dir, "ms4_1_fig2_retention.png")


# ---------------------------------------------------------------------------
# Figure 3 — SEI capacity loss (grouped bar chart)
# ---------------------------------------------------------------------------

def plot_sei_loss(results, morphologies, protocols, n_cycles, output_dir):
    """Single axes grouped bar chart: SEI capacity loss per morphology and protocol."""
    VAR = "Total capacity lost to side reactions [A.h]"
    BAR_COLORS = ["steelblue", "tomato"]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(f"MS4.1 \u2014 Total SEI capacity loss after {n_cycles} cycles")

    n_morph = len(morphologies)
    n_proto = len(protocols)
    width = 0.35
    x = np.arange(n_morph)

    partial_note_needed = False
    for p_idx, (proto, color) in enumerate(zip(protocols, BAR_COLORS)):
        values = [
            get_final(results[(morph.name, proto.name)], VAR)
            for morph in morphologies
        ]
        n_dones = [
            get_completed_cycles(results[(morph.name, proto.name)], n_cycles)
            for morph in morphologies
        ]
        offsets = x + (p_idx - (n_proto - 1) / 2) * width
        bars = ax.bar(offsets, values, width=width, color=color, label=proto.name)

        # annotate bars
        safe_max = max(values) if max(values) > 0 else 1.0
        for bar, val, n_done in zip(bars, values, n_dones):
            is_partial = n_done < n_cycles
            if is_partial:
                partial_note_needed = True
            label_text = f"{val:.3f}"
            if is_partial:
                label_text += f"\n({n_done} cyc)"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + safe_max * 0.01,
                label_text,
                ha="center", va="bottom", fontsize=8,
                color="red" if is_partial else "black",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.name for m in morphologies])
    ax.set_ylabel("Capacity lost to side reactions [A h]")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    if partial_note_needed:
        fig.text(
            0.01, 0.01,
            f"* partial run — solver failed before {n_cycles} cycles",
            fontsize=7, color="red", va="bottom",
        )
    fig.tight_layout()
    _save(fig, output_dir, "ms4_1_fig3_sei_loss.png")


# ---------------------------------------------------------------------------
# Figure 4 — Loss of active material
# ---------------------------------------------------------------------------

def plot_lam(results, morphologies, protocols, n_cycles, output_dir):
    """1×2 subplots: LAM bars (positive + negative) per morphology, one panel per protocol."""
    VAR_POS = "Loss of active material in positive electrode [%]"
    VAR_NEG = "Loss of active material in negative electrode [%]"

    suptitle = (
        f"MS4.1 \u2014 Loss of active material after {n_cycles} cycles\n"
        "(Positive LAM \u2248 0 for nano morphologies: uniform Li \u2192 near-zero hoop stress)"
    )

    n_proto = len(protocols)
    if n_proto == 1:
        fig, ax_single = plt.subplots(1, 1, figsize=(7, 5))
        axes = [ax_single]
    else:
        fig, axes = plt.subplots(1, n_proto, figsize=(7 * n_proto, 5), sharey=True)
    fig.suptitle(suptitle)

    width = 0.35
    x = np.arange(len(morphologies))

    partial_note_needed = False
    for ax, proto in zip(axes, protocols):
        pos_vals = [
            get_final(results[(morph.name, proto.name)], VAR_POS)
            for morph in morphologies
        ]
        neg_vals = [
            get_final(results[(morph.name, proto.name)], VAR_NEG)
            for morph in morphologies
        ]
        n_dones = [
            get_completed_cycles(results[(morph.name, proto.name)], n_cycles)
            for morph in morphologies
        ]

        bars_pos = ax.bar(x - width / 2, pos_vals, width=width,
                          color="coral", label="Positive (NMC811)")
        bars_neg = ax.bar(x + width / 2, neg_vals, width=width,
                          color="steelblue", label="Negative (graphite)")

        all_vals = pos_vals + neg_vals
        safe_max = max(all_vals) if max(all_vals) > 0 else 1.0
        for i, (n_done, morph) in enumerate(zip(n_dones, morphologies)):
            is_partial = n_done < n_cycles
            if is_partial:
                partial_note_needed = True
                for bar in (bars_pos[i], bars_neg[i]):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + safe_max * 0.01,
                        f"({n_done} cyc)",
                        ha="center", va="bottom", fontsize=7, color="red",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([m.name for m in morphologies])
        ax.set_title(f"Protocol: {proto.name}")
        ax.set_xlabel("Morphology")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Loss of active material [%]")
    if partial_note_needed:
        fig.text(
            0.01, 0.01,
            f"* partial run — solver failed before {n_cycles} cycles",
            fontsize=7, color="red", va="bottom",
        )
    fig.tight_layout()
    _save(fig, output_dir, "ms4_1_fig4_lam.png")
