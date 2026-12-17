"""Squared-ReLU causal self-attention with a learned per-query threshold.

For every layer, head and query position the attention weights are

    w_ij = ReLU(q_i @ k_j / sqrt(d) + theta_hi)^2
           / sum_{k <= i} ReLU(q_i @ k_k / sqrt(d) + theta_hi)^2.

``theta`` (Δ) is shared across the batch but not across Transformer layers.
It is initialized to ``delta_init`` (default 1.0) and left unconstrained (may
become negative).  The score transformation and row-wise normalization are
deliberately performed in float32 so the model remains numerically stable
under BF16 AMP.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from core.config import ModelConfig
from core.model import CausalAttention, Transformer


def squared_relu_delta_weights(scores, theta, visible):
    """Return causal, key-normalized squared-ReLU weights in float32.

    ``scores`` has shape ``[B, H, T, T]``, ``theta`` is ``[H, T]``, and
    ``visible`` is the causal ``[T, T]`` mask.  Rows with no positive shifted
    scores are exactly zero.  Replacing their zero denominator by one before
    division avoids NaNs in both the forward and backward passes without
    perturbing any non-empty row.
    """
    scores_fp32 = scores.float()
    theta_fp32 = theta.float()[None, :, :, None]
    visible = visible.to(dtype=torch.bool)[None, None, :, :]

    shifted = torch.where(visible, scores_fp32 + theta_fp32, torch.zeros_like(scores_fp32))
    numerator = torch.relu(shifted).square()
    denominator = numerator.sum(dim=-1, keepdim=True)
    nonzero = denominator > 0
    safe_denominator = torch.where(nonzero, denominator, torch.ones_like(denominator))
    weights = numerator / safe_denominator
    return torch.where(nonzero, weights, torch.zeros_like(weights))


@dataclass
class Config(ModelConfig):
    name: str = "squared_relu_delta"
    delta_init: float = 1.0


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        # One independent [head, query position] Δ table per layer.
        self.theta = nn.Parameter(
            torch.full((config.n_head, config.block_size), float(config.delta_init))
        )

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = squared_relu_delta_weights(scores, self.theta[:, :t], visible)

        # Dropout follows the same placement as the other attention variants.
        # The normalization above stays FP32; only the final value mixing uses
        # V's dtype so BF16 autocast and the surrounding architecture are kept.
        weights = self.attn_dropout(weights).to(dtype=v.dtype)
        return torch.matmul(weights, v)


def build_model(config):
    return Transformer(
        config,
        attention=Attention,
        positional_markers=("transformer.wpe", "attn.theta"),
    )
