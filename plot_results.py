"""Regenerate every figure in ``assets/`` from the JSON files in ``results/``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
RESULTS = json.loads((ROOT / "results" / "llama3_8b_results.json").read_text())
HIST = json.loads((ROOT / "results" / "awq_scale_histogram.json").read_text())
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)

BASE = RESULTS["baseline_ppl"]
COLORS = {"awq": "#2b6cb0", "mixed": "#dd6b20"}
NAMES = {"awq": "AWQ-style scaling", "mixed": "Mixed precision (1%)"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def annotate(ax, xs, ys, dy):
    for x, y in zip(xs, ys):
        ax.text(x, y + dy, f"{y:.2f}", ha="center", fontsize=8)


def sweep_plot(data, xs, xlabel, title, fname, log2=False):
    fig, axes = plt.subplots(1, len(data), figsize=(5.5 * len(data), 4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (method, vals) in zip(axes, data.items()):
        ys = [vals[str(x)] for x in xs]
        ax.plot(xs, ys, marker="o", color=COLORS[method], lw=2)
        ax.axhline(BASE, ls="--", color="gray", label=f"FP baseline ({BASE:.2f})")
        if log2:
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs)
            ax.set_xticklabels(xs)
        annotate(ax, xs, ys, (max(ys) - BASE) * 0.03)
        ax.set_xlabel(xlabel)
        ax.set_title(NAMES[method])
        ax.legend(loc="upper left" if len(xs) < 8 else "upper right")
    axes[0].set_ylabel("WikiText-2 perplexity (lower is better)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def bit_configs():
    labels = ["w16a16", "w8a8", "w8a4", "w4a8", "w4a4"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, m in enumerate(["awq", "mixed"]):
        ys = [RESULTS["bit_configs"][m][l] for l in labels]
        bars = ax.bar(x + (i - 0.5) * 0.38, ys, 0.38, color=COLORS[m], label=NAMES[m])
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.04, f"{y:.2f}", ha="center", fontsize=8)
    ax.axhline(BASE, ls="--", color="gray")
    ax.set_xticks(x)
    ax.set_xticklabels([l.upper() for l in labels])
    ax.set_ylim(5, 7.6)
    ax.set_ylabel("Perplexity")
    ax.set_title("LLaMA-3-8B across weight/activation bit-widths (group size 128)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "bit_configs.png")
    plt.close(fig)


def scale_histogram():
    edges = np.array(HIST["bin_edges"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.stairs(HIST["counts"], edges, fill=True, color=COLORS["awq"], alpha=0.8)
    ax.axvline(1, color="k", ls="--", lw=1, label="scale = 1 (no change)")
    ax.set_xlabel("Scaling factor")
    ax.set_ylabel("Number of channels")
    ax.set_title(f"AWQ scales found for LLaMA-3-8B ({HIST['total']:,} channels)", fontweight="bold")
    ax.text(0.97, 0.7, f"median {HIST['median']:.2f}\n99th pct {HIST['p99']:.2f}\nmax {HIST['max']:.0f}",
            transform=ax.transAxes, ha="right", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "awq_scale_distribution.png")
    plt.close(fig)


def salient_plot():
    xs = [1, 2, 4, 8, 16, 32, 64]
    ys = [RESULTS["salient_percent_w4a4_mixed"][str(x)] for x in xs]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(xs, ys, marker="o", color=COLORS["mixed"], lw=2)
    ax.axhline(BASE, ls="--", color="gray", label=f"FP baseline ({BASE:.2f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(xs)
    annotate(ax, xs, ys, 0.04)
    ax.set_xlabel("% of channels kept in full precision")
    ax.set_ylabel("Perplexity")
    ax.set_title("Protecting salient channels (W4A4, mixed precision)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "salient_channels.png")
    plt.close(fig)


if __name__ == "__main__":
    bit_configs()
    sweep_plot(RESULTS["activation_bits_w4"], [16, 12, 10, 8, 7, 6, 5, 4, 3], "Bits per activation",
               "Activation bit-width vs perplexity (W4, LLaMA-3-8B)", "activation_bits.png")
    sweep_plot(RESULTS["group_size_w4a4"], [16, 32, 64, 128, 256, 512], "Quantization group size",
               "Group size vs perplexity (W4A4, LLaMA-3-8B)", "group_size.png", log2=True)
    salient_plot()
    scale_histogram()
    print("figures written to", OUT)
