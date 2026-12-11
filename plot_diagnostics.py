"""Regenerate the LIF schematic and archive-based diagnostic figures.

Usage: python plot_diagnostics.py <path to supplied snn_adaptive_rl directory>
Requires NumPy and Matplotlib. Only load NumPy run logs from the trusted archive.
"""
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from summarize_results import ENVS, OUT, get_rows, loads, rows_for

COLORS = {
    "fixed": "#30343A",
    "layer_shared": "#147865",
    "asg": "#AD502B",
    "ats_asg": "#7850A1",
    "gas_ats": "#125CA5",
    "neuron_wise": "#5C6D7C",
    "homeostatic": "#A97918",
}
LABELS = {
    "fixed": "Fixed",
    "layer_shared": "Layer-shared",
    "asg": "Slope-only",
    "ats_asg": "Joint",
    "gas_ats": "GAS-ATS",
    "neuron_wise": "Neuron-wise",
    "homeostatic": "Homeostatic",
}
TASK_LABEL = dict(zip(ENVS, ("Pendulum-v1", "LunarLander", "HalfCheetah-v5", "Hopper-v5")))
LAYER_COLORS = ("#137A68", "#125CA5")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.pdf")
    plt.close(fig)


def title(ax, index, label):
    ax.set_title(f"({chr(97 + index)})  {label}", loc="left", fontweight="semibold")


def legend(fig, modes):
    handles = [Line2D([], [], color=COLORS[mode], lw=2, label=LABELS[mode])
               for mode in modes]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(modes), frameon=False)


def lif_illustration():
    current = np.array([.1, .7, .9, 1.2, 1.4, 1.4, .7, 1.4, 1.4, 1.1, .8, 1.1])
    steps = np.arange(1, len(current) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.3), sharex=True, layout="constrained")
    for i, (ax, threshold, color) in enumerate(zip(axes, (1.0, .6), LAYER_COLORS)):
        v = 0.0
        before, after, spikes = [], [], []
        for t, aff in zip(steps, current):
            u = .5 * v + .5 * aff
            if u >= threshold:
                v = 0.0
                spikes.append((t, u))
            else:
                v = u
            before.append(u)
            after.append(v)
        ax.plot(steps, before, "-o", color=color, markersize=4, label="Pre-reset voltage")
        ax.plot(steps, after, "s", ms=4, mfc="white", mec=color, label="Post-reset voltage")
        ax.axhline(threshold, lw=1, color="#555555", ls="--", label="Firing threshold")
        for t, u in spikes:
            ax.vlines(t, 0, u, color=color, alpha=.55, lw=1.2)
            ax.scatter(t, u, marker="D", color=color, s=25, zorder=4)
        title(ax, i, f"Threshold = {threshold:.1f}")
        ax.set_ylim(-.07, 1.45)
        ax.set_ylabel("Voltage")
        ax.grid(axis="y", alpha=.15)
    axes[-1].set_xticks(steps)
    axes[-1].set_xlabel("Simulation step")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#444444", marker="D", ls=""))
    labels.append("Spike")
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    save(fig, "lif_reset")


def run_scores(rows):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.9), layout="constrained")
    for i, (ax, env) in enumerate(zip(axes.flat, ENVS)):
        modes = [mode for mode in LABELS if rows_for(rows, env, mode)]
        for y, mode in enumerate(modes):
            vals = np.asarray(rows_for(rows, env, mode))[:, -3:].mean(axis=1)
            jitter = np.linspace(-.16, .16, len(vals))
            col = COLORS[mode]
            ax.scatter(np.sort(vals), y + jitter, s=26, facecolors="white", edgecolors=col,
                       linewidths=1.1, zorder=3)
            ax.scatter(vals.mean(), y, s=40, marker="D", color=col,
                       edgecolors="white", linewidths=.5, zorder=4)
        ax.set_yticks(range(len(modes)), [LABELS[mode] for mode in modes])
        ax.invert_yaxis()
        ax.set_xlabel("Mean of last three evaluations")
        ax.grid(axis="x", alpha=.18)
        title(ax, i, TASK_LABEL[env])
    save(fig, "run_scores")


def parameter_trajectories(rows):
    thresholds = defaultdict(list)
    slopes = defaultdict(list)
    target_modes = ("layer_shared", "ats_asg", "gas_ats")
    for (env, mode, _), (path, _) in rows.items():
        if mode not in target_modes:
            continue
        data = loads(path)
        if env in ENVS[:2]:
            history = data["threshold_history"]
            steps = np.array([entry["step"] for entry in history])
            assert len(steps) and np.all(np.diff(steps) > 0) and steps[-1] <= 50000, path
            for layer in (0, 1):
                values = np.array([entry[f"layer_{layer}"] for entry in history])
                assert np.isfinite(values).all() and np.all((values >= .299) & (values <= 3.001)), path
                thresholds[env, mode, layer].append((steps, values))
        if mode == "gas_ats":
            history = data["stabilization_history"]
            steps = np.arange(1000, 50001, 1000)
            sampled = [h for h in history if h["step"] in range(1000, 50001, 1000)]
            np.testing.assert_array_equal([h["step"] for h in sampled], steps)
            for layer in (0, 1):
                vals = [h["gas"][f"layer_{layer}"]["alpha"] for h in sampled]
                assert np.isfinite(vals).all() and 0.5 <= min(vals) <= max(vals) <= 20.0, path
                slopes[env, layer].append(vals)
    return thresholds, slopes


def threshold_figure(thresholds):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.1), layout="constrained", sharex=True)
    modes = ("layer_shared", "ats_asg", "gas_ats")
    for i, ax in enumerate(axes.flat):
        env, layer = ENVS[i // 2], i % 2
        for mode in modes:
            for steps, values in thresholds[env, mode, layer]:
                ax.plot(steps / 1000, values, color=COLORS[mode], alpha=.48, lw=1)
        ax.axhline(1., ls=":", color="#626262", lw=.85)
        ax.set_xlim(0, 50)
        ax.grid(axis="y", alpha=.18)
        title(ax, i, f"{TASK_LABEL[env]}, layer {layer + 1}")
        if i % 2 == 0:
            ax.set_ylabel("Firing threshold")
        if i >= 2:
            ax.set_xlabel("Environment steps (thousands)")
    legend(fig, modes)
    save(fig, "threshold_trajectories")


def slope_figure(slopes):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.1), layout="constrained", sharex=True, sharey=True)
    for i, (ax, env) in enumerate(zip(axes.flat, ENVS)):
        for layer, color in enumerate(LAYER_COLORS):
            tracks = np.asarray(slopes[env, layer])
            steps = np.arange(1, 51)
            for vals in tracks:
                ax.plot(steps, vals, color=color, lw=.65, alpha=.21)
            ax.plot(steps, np.median(tracks, axis=0), lw=2.1, color=color)
        ax.axhline(20, lw=.85, color="#555555", ls="--")
        ax.axhline(4, lw=.75, color="#888888", ls=":")
        ax.set_xlim(1, 50)
        ax.set_ylim(.3, 20.8)
        ax.set_yticks([4, 8, 12, 16, 20])
        ax.grid(axis="y", alpha=.18)
        title(ax, i, TASK_LABEL[env])
        if i % 2 == 0:
            ax.set_ylabel("Surrogate slope")
        if i >= 2:
            ax.set_xlabel("Environment steps (thousands)")
    hs = [Line2D([], [], color=c, lw=2, label=f"Layer {i + 1}") for i, c in enumerate(LAYER_COLORS)]
    fig.legend(handles=hs, loc="outside lower center", ncols=2, frameon=False)
    save(fig, "slope_trajectories")


def checkpoint_sensitivity(rows):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), layout="constrained")
    for i, (ax, env) in enumerate(zip(axes.flat, ENVS)):
        fixed = {s: np.asarray(v) for (e, m, s), (_, v) in rows.items()
                 if e == env and m == "fixed"}
        gas = {s: np.asarray(v) for (e, m, s), (_, v) in rows.items()
               if e == env and m == "gas_ats"}
        assert fixed.keys() == gas.keys()
        a = np.stack([fixed[s] for s in sorted(fixed)])
        b = np.stack([gas[s] for s in sorted(gas)])
        contrasts = np.c_[b[:, -1] - a[:, -1],
                          b[:, -3:].mean(axis=1) - a[:, -3:].mean(axis=1),
                          b.max(axis=1) - a.max(axis=1)]
        for vals in contrasts:
            ax.plot(range(3), vals, color=COLORS["gas_ats"], alpha=.24, lw=.75, marker=".", ms=4)
        ax.plot(range(3), contrasts.mean(axis=0), color=COLORS["gas_ats"], lw=1.7, marker="D", ms=5)
        ax.axhline(0, color="#555555", ls="--", lw=.8)
        ax.set_xlim(-.18, 2.18)
        ax.set_xticks(range(3), ["Final", "Last three", "Best"])
        title(ax, i, TASK_LABEL[env])
        if i % 2 == 0:
            ax.set_ylabel("GAS-ATS minus fixed return")
        ax.grid(axis="y", alpha=.15)
    save(fig, "checkpoint_sensitivity")


if __name__ == "__main__":
    runs = get_rows()
    lif_illustration()
    run_scores(runs)
    thresholds, slopes = parameter_trajectories(runs)
    threshold_figure(thresholds)
    slope_figure(slopes)
    checkpoint_sensitivity(runs)
    print(f"Generated five diagnostic figures from the LIF equations and {len(runs)} archive paths.")

