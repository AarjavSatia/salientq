"""Tiny numpy twin of ``quantization.pseudo_quantize_tensor`` for the demo GIF."""

import numpy as np


def quantize(w: np.ndarray, n_bit: int) -> np.ndarray:
    """Asymmetric min/max quantize-dequantize of a 1-D group."""
    max_int = 2**n_bit - 1
    lo, hi = w.min(), w.max()
    scale = max(hi - lo, 1e-5) / max_int
    zero = np.clip(-np.round(lo / scale), 0, max_int)
    q = np.clip(np.round(w / scale) + zero, 0, max_int)
    return (q - zero) * scale
