"""Figures for the leakage audit.

Both figures pin their own rendering style in a per-figure rc context rather
than mutating global rcParams, so a clean checkout renders identically whatever
the reader's matplotlibrc says, and importing this module does not change the
behaviour of any other plotting code in the process.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pipelines import PROTOCOLS

_STYLE = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.solid_capstyle": "round",
}

# One colour per protocol, threaded across both figures. The honest protocol is
# the focal series: dark and saturated. The three leaky protocols are one hue
# family (§4.3 -- they nest under "wrong") sampled by severity. No red/green
# opposition anywhere.
COLOUR_HONEST = "#1f3a5f"
COLOUR_LEAK = {
    "leaky_features": "#c8622a",
    "leaky_scaling": "#e0a253",
    "leaky_groups": "#a8823c",
}
COLOUR_EXTERNAL = "#7d7d7d"

PROTOCOL_COLOUR = {**COLOUR_LEAK, "honest": COLOUR_HONEST}

# Plain-language names. The code identifiers are internal (§5.6) and appear
# only in the results CSVs.
PROTOCOL_LABEL = {
    "leaky_features": "genes picked\non all data",
    "leaky_scaling": "scaled\non all data",
    "leaky_groups": "split by\nsample",
    "honest": "all inside\nthe fold",
}

# Longer forms for panel a, where the labels sit on the y-axis and have room.
PROTOCOL_LABEL_LONG = {
    "leaky_features": "genes picked on all data",
    "leaky_scaling": "scaled on all data",
    "leaky_groups": "split by sample, not patient",
    "honest": "everything inside the fold",
}

TASK_LABEL = {
    "tissue": "tumour vs normal tissue",
    "smoking": "ever- vs never-smoker\n(tumour only, unpaired)",
    "smoking_paired": "ever- vs never-smoker\n(both tissues, paired)",
}


def fig_protocol_comparison(
    repeated: dict[str, pd.DataFrame],
    external: dict[str, float],
    n_samples: dict[str, int],
    out: str | Path,
) -> Path:
    """Repeated-CV distribution per protocol, one panel per task.

    Each point is one fold assignment's mean AUC (§6.1: show the distribution,
    not just the summary -- the spread is the reason repeated CV was needed).
    The external-validation AUC is drawn as a dashed rule: it is the only
    estimate no protocol choice can inflate, so it is the reference every CV
    number should be read against.
    """
    out = Path(out)
    tasks = list(repeated)

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(
            1, len(tasks), figsize=(2.95 * len(tasks) + 0.5, 3.3), sharey=True,
            gridspec_kw={"wspace": 0.10},
        )
        axes = np.atleast_1d(axes)
        rng = np.random.default_rng(0)

        for ax, task in zip(axes, tasks, strict=True):
            df = repeated[task]
            for i, protocol in enumerate(PROTOCOLS):
                vals = df.loc[df.protocol == protocol, "mean_auc"].to_numpy()
                jitter = rng.uniform(-0.16, 0.16, size=len(vals))
                colour = PROTOCOL_COLOUR[protocol]
                focal = protocol == "honest"
                ax.scatter(
                    i + jitter, vals, s=9 if focal else 7,
                    color=colour, alpha=0.85 if focal else 0.6,
                    linewidths=0.3 if focal else 0.0,
                    edgecolors="white" if focal else "none", zorder=3,
                )
                med = float(np.median(vals))
                ax.plot(
                    [i - 0.28, i + 0.28], [med, med],
                    color=colour, lw=1.6 if focal else 1.1, zorder=4,
                    solid_capstyle="butt",
                )

            ext = external[task]
            ax.axhline(ext, color=COLOUR_EXTERNAL, lw=0.9, ls=(0, (4, 2)), zorder=2)
            # Sit the label below the rule when the rule is near the top of the
            # axis, where the marks themselves are; above it otherwise.
            crowded = ext > 0.92
            ax.annotate(
                f"external cohort: {ext:.2f}",
                xy=(len(PROTOCOLS) - 0.55, ext),
                xytext=(0, -5 if crowded else 4),
                textcoords="offset points", ha="right",
                va="top" if crowded else "bottom",
                fontsize=7, color=COLOUR_EXTERNAL,
            )

            ax.set_xticks(range(len(PROTOCOLS)))
            ax.set_xticklabels([PROTOCOL_LABEL[p] for p in PROTOCOLS], fontsize=6)
            ax.set_title(
                f"{TASK_LABEL[task]}  (n = {n_samples[task]})",
                loc="left", fontweight="normal",
            )
            ax.margins(x=0.10)

        axes[0].set_ylabel("Cross-validated AUC")
        axes[0].set_ylim(0.45, 1.03)
        axes[0].annotate(
            "each point = one of 20 fold assignments;\nbar = median",
            xy=(0.02, 0.03), xycoords="axes fraction", fontsize=6,
            color="#555555", ha="left", va="bottom",
        )

        # y above 1 keeps the figure title clear of the panel titles; with
        # bbox_inches="tight" the extra height is trimmed back off.
        fig.suptitle(
            "Leakage inflates the estimate only where the task leaves room",
            x=0.005, y=1.04, ha="left", fontsize=8,
        )
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return out


def fig_diagnostics(
    contrasts: pd.DataFrame,
    stability: pd.DataFrame,
    diagnostics: dict[str, float],
    out: str | Path,
) -> Path:
    """Three panels bounding what the comparison does and does not show.

    a: within-seed inflation per leaky protocol, with the paired test's spread.
       Plotted as differences, not as two means, because the comparison is
       paired by fold assignment.
    b: feature stability. Full-data selection returns an identical gene list
       every fold -- which looks like reproducibility and is an artefact of the
       leak, since the selection never saw a fold boundary.
    c: why the external AUC is near chance. A classifier separates the two
       cohorts perfectly, so the honest CV estimate does not survive the
       platform change; the permutation null bounds what "near chance" means.
    """
    out = Path(out)
    leaky = [p for p in PROTOCOLS if p != "honest"]

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(
            1, 3, figsize=(6.9, 2.6),
            gridspec_kw={"wspace": 0.72, "width_ratios": [1.15, 1.15, 0.85]},
        )
        ax_a, ax_b, ax_c = axes

        # -- a: paired inflation --------------------------------------------
        ypos = np.arange(len(leaky))
        for y, protocol in zip(ypos, leaky, strict=True):
            row = contrasts.loc[protocol]
            colour = COLOUR_LEAK[protocol]
            # An effect whose paired test does not clear 0.05 is drawn hollow
            # and unlabelled-by-value. Giving all three the same solid marker
            # invites the reader to compare +0.093 with +0.016 as if both were
            # measured effects, when only the first is distinguishable from
            # zero across fold assignments.
            significant = bool(row.p_value < 0.05)
            ax_a.plot(
                [row.q05_inflation, row.q95_inflation], [y, y],
                color=colour, lw=1.0 if significant else 0.7,
                alpha=1.0 if significant else 0.55,
                solid_capstyle="round", zorder=2,
            )
            ax_a.scatter(
                [row.median_inflation], [y], s=22,
                color=colour if significant else "white",
                zorder=3, linewidths=0.4 if significant else 0.9,
                edgecolors="white" if significant else colour,
            )
            # Above the marker, not to the right of the interval: to the right
            # runs the label off the axis and into the next panel's labels.
            label = (
                f"{row.median_inflation:+.3f}" if significant
                else f"{row.median_inflation:+.3f} (n.s.)"
            )
            ax_a.annotate(
                label,
                xy=(row.median_inflation, y), xytext=(0, 7),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=6, color=colour,
                alpha=1.0 if significant else 0.75,
            )
        ax_a.axvline(0.0, color=COLOUR_HONEST, lw=0.8, zorder=1)
        ax_a.annotate(
            "honest protocol",
            xy=(0.0, len(leaky) - 0.55), xytext=(3, 0),
            textcoords="offset points", fontsize=6, color=COLOUR_HONEST,
            va="center",
        )
        ax_a.set_yticks(ypos)
        ax_a.set_yticklabels([PROTOCOL_LABEL_LONG[p] for p in leaky], fontsize=6)
        ax_a.set_xlabel("AUC inflation vs honest\n(same fold assignment)")
        # Not "how much the leak buys": only one of the three contrasts is
        # distinguishable from zero, and the title should not assert otherwise.
        ax_a.set_title(
            "Only one leak pays", loc="left", fontweight="normal"
        )
        ax_a.margins(x=0.22, y=0.28)

        # -- b: feature stability -------------------------------------------
        # Horizontal, matching panel a: the four protocol names do not fit as
        # x-tick labels at this panel width without rotating them into each
        # other, and rotated labels are harder to read than a y-axis list.
        order = list(reversed(PROTOCOLS))
        vals = [float(stability.loc[p, "feature_stability"]) for p in order]
        for i, (protocol, value) in enumerate(zip(order, vals, strict=True)):
            colour = PROTOCOL_COLOUR[protocol]
            ax_b.plot([0, value], [i, i], color=colour, lw=0.8, zorder=2)
            ax_b.scatter([value], [i], s=22, color=colour, zorder=3,
                         linewidths=0.4, edgecolors="white")
        top = order.index("leaky_features")
        ax_b.annotate(
            "same list\nevery fold",
            xy=(vals[top], top), xytext=(-4, -4), textcoords="offset points",
            fontsize=6, color=COLOUR_LEAK["leaky_features"],
            ha="right", va="top",
        )
        ax_b.set_yticks(range(len(order)))
        ax_b.set_yticklabels([PROTOCOL_LABEL_LONG[p] for p in order], fontsize=6)
        ax_b.set_xlabel("Gene-list overlap\nbetween folds")
        ax_b.set_xlim(0, 1.08)
        ax_b.margins(y=0.22)
        ax_b.set_title("A false stability", loc="left", fontweight="normal")

        # -- c: external validation in context ------------------------------
        # Short and parallel: two ticks on a narrow panel, so the labels have to
        # fit the slot rather than the slot stretch for the labels. What is
        # being predicted is the distinction; the title supplies the point.
        labels = ["predicting\nthe study", "predicting\nsmoking"]
        values = [
            diagnostics["cohort_discriminability_auc"],
            diagnostics["external_auc"],
        ]
        colours = [COLOUR_LEAK["leaky_features"], COLOUR_HONEST]
        for i, (value, colour) in enumerate(zip(values, colours, strict=True)):
            ax_c.plot([i, i], [0.5, value], color=colour, lw=0.8, zorder=2)
            ax_c.scatter([i], [value], s=22, color=colour, zorder=3,
                         linewidths=0.4, edgecolors="white")
            ax_c.annotate(
                f"{value:.2f}", xy=(i, value), xytext=(6, 0),
                textcoords="offset points", fontsize=6, color=colour,
                va="center",
            )
        ax_c.axhspan(
            diagnostics["permutation_q025"], diagnostics["permutation_q975"],
            color=COLOUR_EXTERNAL, alpha=0.20, lw=0, zorder=1,
        )
        # The band is 0.02 AUC tall at the axis floor: no anchored text position
        # is free (above it sits on the 0.52 marker, inside it has no room,
        # below it hits the tick labels) and a leader from the panel's empty
        # upper-left crosses the left stem. Keyed with a frameless legend in the
        # upper-right whitespace instead, which resolves the glyph without
        # placing anything near the band.
        ax_c.legend(
            handles=[
                mpl.patches.Patch(
                    facecolor=COLOUR_EXTERNAL, alpha=0.20,
                    label="chance (label-permuted)",
                )
            ],
            loc="upper right", frameon=False, fontsize=6,
            handlelength=1.2, handletextpad=0.5, borderpad=0.0,
        )
        ax_c.set_xticks(range(len(labels)))
        ax_c.set_xticklabels(labels, fontsize=6)
        ax_c.set_ylabel("AUC")
        ax_c.set_ylim(0.45, 1.06)
        # Modest, deliberately: widening the x-limits pushes the two ticks
        # closer together in display space, which is what crowded the labels.
        ax_c.margins(x=0.30)
        ax_c.set_title(
            "The study, not the smoker", loc="left", fontweight="normal"
        )

        for letter, ax in zip("abc", axes, strict=True):
            ax.annotate(
                letter, xy=(0, 1), xycoords="axes fraction",
                xytext=(-30, 10), textcoords="offset points",
                fontweight="bold", fontsize=9,
            )

        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return out


# Which task's contrasts feed fig2. The paired smoking task is the only one
# where every protocol's contrast measures the error its name describes: the
# tissue task is saturated, and the tumour-only smoking task has no paired
# patients, so its group-leak contrast is fold geometry rather than leakage.
CONTRAST_TASK = "smoking_paired"


def build_all(results: str | Path, figures: str | Path, tasks=None):
    """Render both figures from a results directory.

    Single source of truth for which results feed which panel. Both the audit
    entrypoint and the development collision check call this: when they each
    built the figures themselves, the two drifted -- the checker kept rendering
    an older two-task layout and silently overwrote the real figures with it.

    Returns the two figure objects without closing them, so a caller can
    measure their geometry. Callers that only want the files should close them.
    """
    results, figures = Path(results), Path(figures)
    figures.mkdir(parents=True, exist_ok=True)

    if tasks is None:
        tasks = [
            p.stem.removeprefix("repeated_")
            for p in sorted(results.glob("repeated_*.csv"))
        ]
        # Keep the reading order of the argument: control, then the two variants.
        order = ["tissue", "smoking", "smoking_paired"]
        tasks = sorted(tasks, key=lambda t: order.index(t) if t in order else 99)

    repeated = {t: pd.read_csv(results / f"repeated_{t}.csv") for t in tasks}
    contrasts = pd.read_csv(
        results / f"contrasts_{CONTRAST_TASK}.csv", index_col=0
    )
    external = json.loads((results / "external.json").read_text())
    diagnostics = json.loads((results / "diagnostics.json").read_text())

    stability = (
        repeated[CONTRAST_TASK].groupby("protocol")[["feature_stability"]].mean()
    )

    figs = []
    real_close = plt.close
    plt.close = lambda *a, **k: figs.append(a[0]) if a else None
    try:
        fig_protocol_comparison(
            repeated,
            {t: external[t]["external"]["auc"] for t in tasks},
            {t: external[t]["task"]["n_samples"] for t in tasks},
            figures / "fig1_protocols.png",
        )
        fig_diagnostics(
            contrasts, stability, diagnostics, figures / "fig2_diagnostics.png"
        )
    finally:
        plt.close = real_close
    return figs
