"""Render ``assets/demo.gif``: what W{n}A{n} quantization does to a weight group.

Pure numpy/matplotlib, no model download needed. A synthetic weight vector with a
few large outlier channels is quantized to progressively fewer bits, with and
without keeping the salient channels in full precision.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from quantization_numpy import quantize

OUT = Path(__file__).parent / "assets" / "demo.gif"
rng = np.random.default_rng(0)
N, GROUP = 128, 128
w = rng.normal(0, 0.02, N)
salient = np.array([17, 63, 101])
w[salient] = [0.35, -0.28, 0.31]  # outlier channels stretch the min/max range

BLUE, ORANGE, GRAY = "#2b6cb0", "#dd6b20", "#a0aec0"


def frame(bits: int) -> Image.Image:
    plain = quantize(w, bits)
    mixed = quantize(w, bits)
    mixed[salient] = w[salient]
    # for mixed precision the range is set by the non-salient channels only
    mask = np.ones(N, bool)
    mask[salient] = False
    mixed[mask] = quantize(w[mask], bits)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, q, title, color in [
        (axes[0], plain, "Uniform quantization", BLUE),
        (axes[1], mixed, "Mixed precision (salient channels kept)", ORANGE),
    ]:
        ax.vlines(range(N), 0, w, color=GRAY, lw=1.2, label="original")
        ax.plot(range(N), q, ".", color=color, ms=4, label=f"{bits}-bit")
        err = np.mean((q - w) ** 2)
        ax.set_title(f"{title}\nMSE = {err:.2e}", fontsize=10)
        ax.set_xlabel("input channel")
        ax.set_ylim(-0.4, 0.42)
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("weight value")
    fig.suptitle(f"{bits}-bit quantization of one weight group", fontweight="bold")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE)


if __name__ == "__main__":
    bits = [8, 7, 6, 5, 4, 3, 2]
    frames = [frame(b) for b in bits]
    seq = frames + frames[-2:0:-1]
    OUT.parent.mkdir(exist_ok=True)
    seq[0].save(OUT, save_all=True, append_images=seq[1:], duration=800, loop=0, optimize=True)
    print("wrote", OUT)
