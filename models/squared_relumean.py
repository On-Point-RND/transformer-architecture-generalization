"""Mean-centered squared-ReLU causal attention (relumax-style, mean not max).

For every layer, head and query position the attention weights are

    m_i  = mean_{j <= i} s_ij
    w_ij = ReLU(s_ij - m_i + delta_hi)^2
           / sum_{k <= i} ReLU(s_ik - m_i + delta_hi)^2,

where ``s_ij = q_i @ k_j / sqrt(d)`` (+ optional bias).  ``delta`` (Δ) is shared
across the batch but not across Transformer layers — same shape and role as
``theta`` in squared_relu_delta.  Initialized to ``delta_init`` (default 1.0)
and left unconstrained (may become negative).  Score transform and row-wise
normalization stay in float32.  Empty rows (no positive ReLU) are exactly zero.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from core.config import ModelConfig
from core.model import CausalAttention, Transformer


def squared_relumean_weights(scores, delta, visible):
    """Return causal, mean-centered squared-ReLU weights in float32.

    ``scores``: ``[B, H, T, T]``, ``delta``: ``[H, T]``, ``visible``: causal ``[T, T]``.
    Mean is over visible keys only.  Empty rows stay zero (safe denom = 1).
    """
    scores_fp32 = scores.float()
    delta_fp32 = delta.float()[None, :, :, None]
    visible = visible.to(dtype=torch.bool)[None, None, :, :]

    masked = torch.where(visible, scores_fp32, torch.zeros_like(scores_fp32))
    counts = visible.to(dtype=scores_fp32.dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = masked.sum(dim=-1, keepdim=True) / counts

    shifted = torch.where(
        visible,
        scores_fp32 - mean + delta_fp32,
        torch.zeros_like(scores_fp32),
    )
    numerator = torch.relu(shifted).square()
    denominator = numerator.sum(dim=-1, keepdim=True)
    nonzero = denominator > 0
    safe_denominator = torch.where(nonzero, denominator, torch.ones_like(denominator))
    weights = numerator / safe_denominator
    return torch.where(nonzero, weights, torch.zeros_like(weights))


@dataclass
class Config(ModelConfig):
    name: str = "squared_relumean"
    delta_init: float = 1.0


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.delta = nn.Parameter(
            torch.full((config.n_head, config.block_size), float(config.delta_init))
        )

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = squared_relumean_weights(scores, self.delta[:, :t], visible)
        weights = self.attn_dropout(weights).to(dtype=v.dtype)
        return torch.matmul(weights, v)


def build_model(config):
    return Transformer(
        config,
        attention=Attention,
        positional_markers=("transformer.wpe", "attn.delta"),
    )
