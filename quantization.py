"""Simulated ("fake") quantization methods for LLM linear layers.

All methods here *pseudo*-quantize: values are rounded to a low-bit grid and
immediately de-quantized back to floating point. This lets us measure the
accuracy impact of W{n}A{m} quantization without custom low-bit kernels.

Methods
-------
* ``pseudo_quantize_model_weights``   - weight-only round-to-nearest baseline.
* ``pseudo_quantize_mixed_precision`` - keep the most salient input channels in
  full precision, quantize everything else (weights and activations).
* ``pseudo_quantize_awq_naive``       - scale salient channels by a fixed factor.
* ``pseudo_quantize_awq``             - AWQ-style per-channel scale search.
"""

from __future__ import annotations

import torch
import torch.nn as nn

AWQ_GRID_SIZE = 20  # number of candidate exponents tried per layer


# --------------------------------------------------------------------------- #
# Core primitive
# --------------------------------------------------------------------------- #
def pseudo_quantize_tensor(w: torch.Tensor, n_bit: int = 4, q_group_size: int = -1) -> torch.Tensor:
    """Asymmetric min/max quantize-dequantize, optionally per group.

    Each group of ``q_group_size`` consecutive values along the last dimension
    gets its own scale and zero point. ``q_group_size <= 0`` quantizes each row
    as a single group.
    """
    org_shape = w.shape
    if q_group_size > 0:
        assert org_shape[-1] % q_group_size == 0, "last dim must be divisible by group size"
        w = w.reshape(-1, q_group_size)
    assert w.dim() == 2

    max_val = w.amax(dim=1, keepdim=True)
    min_val = w.amin(dim=1, keepdim=True)

    max_int = 2**n_bit - 1
    scales = (max_val - min_val).clamp(min=1e-5) / max_int
    zeros = (-torch.round(min_val / scales)).clamp_(0, max_int)

    w = torch.clamp(torch.round(w / scales) + zeros, 0, max_int)  # quantize
    w = (w - zeros) * scales  # dequantize

    assert not torch.isnan(w).any()
    return w.reshape(org_shape)


def _linear_layers(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            yield name, module


def _top_channels(importance: torch.Tensor, percent: float) -> torch.Tensor:
    """Indices of the top ``percent``% most important input channels."""
    k = int(len(importance) * 0.01 * percent)
    return torch.topk(importance, k).indices


# --------------------------------------------------------------------------- #
# Weight-only baseline
# --------------------------------------------------------------------------- #
@torch.no_grad()
def pseudo_quantize_model_weights(model: nn.Module, w_bit: int, q_group_size: int) -> None:
    """Round-to-nearest weight-only quantization (activations untouched)."""
    for _, m in _linear_layers(model):
        m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bit=w_bit, q_group_size=q_group_size)


# --------------------------------------------------------------------------- #
# Mixed precision: protect salient channels
# --------------------------------------------------------------------------- #
@torch.no_grad()
def pseudo_quantize_mixed_precision(
    model: nn.Module,
    w_bit: int,
    a_bit: int,
    q_group_size: int,
    input_feat: dict,
    salient_weight_p: float,
) -> None:
    """Quantize weights and activations, but keep salient channels in full precision.

    Channel saliency is the mean absolute activation observed on calibration
    data. The top ``salient_weight_p`` percent of input channels of every linear
    layer are left untouched, in both the weight matrix and the incoming
    activations.
    """
    for name, m in _linear_layers(model):
        importance = sum(input_feat[name]).float()
        m.outlier_indices = _top_channels(importance, salient_weight_p).clone()

        # weights: quantize, then restore the salient columns
        outlier_w = m.weight.data[:, m.outlier_indices].clone()
        m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bit=w_bit, q_group_size=q_group_size)
        m.weight.data[:, m.outlier_indices] = outlier_w

        # activations: quantize on the fly, then restore the salient channels
        def pre_hook(module, inputs, a_bit=a_bit, group=q_group_size):
            x = inputs[0]
            salient = x[..., module.outlier_indices].clone()
            x = pseudo_quantize_tensor(x, n_bit=a_bit, q_group_size=group)
            x[..., module.outlier_indices] = salient
            return x

        m.register_forward_pre_hook(pre_hook)


# --------------------------------------------------------------------------- #
# AWQ-style scaling
# --------------------------------------------------------------------------- #
@torch.no_grad()
def pseudo_quantize_awq_naive(
    model: nn.Module,
    w_bit: int,
    a_bit: int,
    q_group_size: int,
    input_feat: dict,
    salient_weight_p: float,
    scaling_factor: float,
) -> None:
    """Scale salient weight channels up (and activations down) by a constant."""
    for name, m in _linear_layers(model):
        importance = sum(input_feat[name]).float()
        m.outlier_indices = _top_channels(importance, salient_weight_p).clone()
        m.scaling_factor = scaling_factor

        m.weight.data[:, m.outlier_indices] *= scaling_factor
        m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bit=w_bit, q_group_size=q_group_size)

        def pre_hook(module, inputs, a_bit=a_bit, group=q_group_size):
            x = inputs[0].clone()  # never mutate the caller's tensor
            x[..., module.outlier_indices] /= module.scaling_factor
            return pseudo_quantize_tensor(x, n_bit=a_bit, q_group_size=group)

        m.register_forward_pre_hook(pre_hook)


@torch.no_grad()
def pseudo_quantize_awq(
    model: nn.Module,
    w_bit: int,
    a_bit: int,
    q_group_size: int,
    input_feat: dict,
) -> list[float]:
    """AWQ-style quantization with a per-layer, per-channel scale search.

    For each linear layer the scales ``s = mean(|x|) ** alpha`` are searched over
    a grid of ``alpha`` values, minimising the layer's output MSE under
    quantization. Weights are multiplied by ``s`` and incoming activations are
    divided by ``s`` so the layer's function is preserved.

    Returns the flat list of every scale chosen (useful for plotting).
    """
    all_scales: list[float] = []
    for name, m in _linear_layers(model):
        m.scales = _search_module_scale(m, input_feat[name], w_bit, a_bit, q_group_size).to(m.weight.device)
        all_scales.extend(m.scales.tolist())

        m.weight.mul_(m.scales)
        m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bit=w_bit, q_group_size=q_group_size)

        def pre_hook(module, inputs, a_bit=a_bit, group=q_group_size):
            return pseudo_quantize_tensor(inputs[0] / module.scales, n_bit=a_bit, q_group_size=group)

        m.register_forward_pre_hook(pre_hook)
    return all_scales


def _search_module_scale(module: nn.Linear, calib_inputs, w_bit: int, a_bit: int, q_group_size: int) -> torch.Tensor:
    """Grid-search the scale exponent that minimises the layer output error."""
    x = torch.stack(list(calib_inputs), dim=0).unsqueeze(0).to(module.weight.device)
    org_output = module(x)
    if isinstance(org_output, tuple):
        org_output = org_output[0]

    s_x = x.view(-1, x.shape[-1]).abs().mean(0)

    best_error, best_scales = float("inf"), None
    history = []
    old_weights = module.state_dict()

    for step in range(AWQ_GRID_SIZE):
        alpha = step / AWQ_GRID_SIZE
        scales = (s_x**alpha).clamp(min=1e-4)
        scales = scales / (scales.max() * scales.min()).sqrt().view(1, -1)
        scales = scales.to(module.weight.device)

        module.weight.mul_(scales)
        module.weight.data = pseudo_quantize_tensor(module.weight.data, w_bit, q_group_size)

        out = module(pseudo_quantize_tensor(x / scales, n_bit=a_bit, q_group_size=q_group_size))
        if isinstance(out, tuple):
            out = out[0]

        loss = (org_output - out).float().pow(2).mean().item()  # float prevents overflow
        history.append(loss)
        if loss < best_error:
            best_error, best_scales = loss, scales

        module.load_state_dict(old_weights)  # restore the weights

    if best_scales is None:
        raise RuntimeError(f"scale search failed, loss history: {history}")

    best_scales = best_scales.view(-1)
    assert not torch.isnan(best_scales).any()
    return best_scales.detach()
