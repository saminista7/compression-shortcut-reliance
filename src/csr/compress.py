"""Two ways of shrinking a trained network in place: magnitude pruning and weight quantisation.

Both act on convolution and linear weights only. Normalisation parameters and biases are
left alone, which is the usual convention.
"""

from __future__ import annotations

import torch
from torch import nn


def prunable(model: nn.Module) -> list[torch.Tensor]:
    return [m.weight for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


@torch.no_grad()
def global_magnitude_masks(model: nn.Module, sparsity: float) -> list[torch.Tensor]:
    """Masks that zero the smallest `sparsity` fraction of weights, ranked across all layers."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    ws = prunable(model)
    flat = torch.cat([w.detach().abs().flatten().float() for w in ws])
    k = int(round(sparsity * flat.numel()))
    if k == 0:
        return [torch.ones_like(w, dtype=torch.bool) for w in ws]
    thresh = torch.kthvalue(flat.cpu(), k).values.item()
    return [w.detach().abs() > thresh for w in ws]


@torch.no_grad()
def apply_masks(model: nn.Module, masks: list[torch.Tensor]) -> None:
    for w, m in zip(prunable(model), masks):
        w.mul_(m)


@torch.no_grad()
def sparsity_of(model: nn.Module) -> float:
    ws = prunable(model)
    zeros = sum(int((w == 0).sum()) for w in ws)
    return zeros / sum(w.numel() for w in ws)


@torch.no_grad()
def quantize_weights_(model: nn.Module, bits: int) -> None:
    """Uniform symmetric quantisation of each output channel's weights to `bits` bits.

    Weights only. Activations stay in floating point, so this understates what a full
    integer deployment does and is reported as weight quantisation, not as INT8 inference.
    """
    if bits < 2:
        raise ValueError("need at least 2 bits")
    levels = 2 ** (bits - 1) - 1
    for w in prunable(model):
        flat = w.reshape(w.shape[0], -1)  # reshape, not view: weights may be channels_last
        scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / levels
        w.copy_((torch.round(flat / scale).clamp_(-levels, levels) * scale).reshape(w.shape))
