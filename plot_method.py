"""Rebuild the manuscript's vector method figure with Matplotlib and NumPy."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


INK = "#172B3C"
MUTED = "#45596A"
OUTLINE = "#A6B8C5"
GRID = "#DDE5EB"
BLUE = "#175484"
TEAL = "#007568"
ORANGE = "#AA4A17"


def box(ax, left, center, width, height, label, fill="#F3F7FA", edge=OUTLINE):
    patch = FancyBboxPatch(
        (left, center - height / 2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.055",
        facecolor=fill, edgecolor=edge, linewidth=0.8,
    )
    ax.add_patch(patch)
    ax.text(left + width / 2, center, label, ha="center", va="center",
            fontsize=9.5, color=INK, linespacing=1.25)


def arrow(ax, start, end, connection="arc3"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
        color=MUTED, shrinkA=0, shrinkB=0, connectionstyle=connection,
    ))


def draw_architecture(ax):
    ax.set(xlim=(0, 7.0), ylim=(0, 1.78))
    ax.axis("off")
    ax.text(0.02, 1.68, "(a)  Spiking actor and critic updates", color=INK,
            fontsize=12, fontweight="bold", va="center")

    actor_blocks = (
        (0.03, 0.88, "Observation\n$o$", "#F3F7FA"),
        (1.08, 0.98, "Repeat across\n$T$ steps", "#F3F7FA"),
        (2.23, 1.15, "Affine + LIF\n(two layers)", "#E6F3F0"),
        (3.55, 1.05, "Mean spike\nrate over $T$", "#E6F3F0"),
        (4.77, 1.06, "Policy heads\n" r"$\mu,\;\log\sigma$", "#F3F7FA"),
        (6.00, 0.96, "Squashed\naction $a$", "#F3F7FA"),
    )
    for left, width, label, fill in actor_blocks:
        box(ax, left, 1.12, width, 0.50, label, fill)
    for first, second in zip(actor_blocks, actor_blocks[1:]):
        arrow(ax, (first[0] + first[1] + 0.036, 1.12), (second[0] - 0.036, 1.12))

    box(ax, 0.03, 0.31, 2.03, 0.43,
        r"Twin critics  $Q_1(o,a),\;Q_2(o,a)$", "#EDF3F9")
    box(ax, 2.24, 0.31, 2.00, 0.43,
        "Actor objective uses $Q_1$", "#EDF3F9")
    box(ax, 4.42, 0.31, 2.54, 0.43,
        "Bootstrap uses $\\min(Q_1^{\\prime},Q_2^{\\prime})$", "#EDF3F9")


def draw_derivatives(left, right):
    voltage = np.linspace(-0.2, 2.8, 1001)
    curves = (
        (1.0, 4, BLUE, "-", r"$V_{\mathrm{th}}=1.0$, $\alpha=4$"),
        (1.6, 4, TEAL, (0, (5, 2)), r"$V_{\mathrm{th}}=1.6$, $\alpha=4$"),
        (1.0, 7, ORANGE, (0, (1.6, 1.5)), r"$V_{\mathrm{th}}=1.0$, $\alpha=7$"),
    )
    handles = []
    for threshold, slope, color, style, label in curves:
        q = 1.0 / (1.0 + np.exp(-slope * (voltage - threshold)))
        proxy = slope * q * (1.0 - q)
        left.plot(voltage, proxy, color=color, linestyle=style, linewidth=1.8)
        right.plot(voltage, slope * proxy * (1.0 - 2.0 * q), color=color,
                   linestyle=style, linewidth=1.8)
        handles.append(Line2D([0], [0], color=color, linestyle=style,
                              linewidth=1.75, label=label))

    for ax in (left, right):
        ax.set(xlim=(-0.1, 2.7), xticks=(0, 0.5, 1, 1.5, 2, 2.5),
               xlabel=r"Membrane potential $V$")
        ax.grid(axis="y", color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.axvline(1.0, color=OUTLINE, linewidth=0.7, zorder=0)
        ax.axvline(1.6, color=OUTLINE, linewidth=0.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(OUTLINE)
        ax.tick_params(length=2.5, color=OUTLINE, labelcolor=MUTED, labelsize=9)
        ax.xaxis.label.set_color(INK)

    left.set_title(r"(b)  Smooth proxy $g=\alpha q(1-q)$", loc="left", pad=8)
    left.set(ylim=(0, 1.9), yticks=(0, 0.5, 1, 1.5))
    right.set_title(r"(c)  Backward derivative $\partial g/\partial x$",
                    loc="left", pad=8)
    right.set(ylim=(-5.25, 5.25), yticks=(-4, -2, 0, 2, 4))
    right.axhline(0, color=OUTLINE, linewidth=0.8, zorder=0)
    return handles


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "mathtext.fontset": "dejavusans",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.2, 4.55), facecolor="white")
    architecture = fig.add_axes((0.025, 0.565, 0.950, 0.405))
    left = fig.add_axes((0.090, 0.219, 0.395, 0.271))
    right = fig.add_axes((0.568, 0.219, 0.395, 0.271))
    draw_architecture(architecture)
    handles = draw_derivatives(left, right)
    fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.057), fontsize=9.5, columnspacing=2.0,
               handlelength=2.3, labelcolor=INK)
    fig.text(0.5, 0.031, r"$x=V-V_{\mathrm{th}},\quad q=\sigma(\alpha x)$",
             ha="center", va="center", fontsize=9.5, color=MUTED)

    destination = Path(__file__).resolve().parent / "figures" / "method_overview.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"Title": "Spiking SAC actor and surrogate derivative",
                                       "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
