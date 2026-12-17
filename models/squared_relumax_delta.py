"""Max-centered squared-ReLU^d attention with a strictly positive learned window Δ.

For every layer, head and query position:

    m_i  = max_{j <= i} s_ij
    Δ_hi = softplus(θ_hi)          # always > 0
    w_ij = ReLU(s_ij - m_i + Δ_hi)^degree
           / sum_{k <= i} ReLU(s_ik - m_i + Δ_hi)^degree,

where ``s_ij = q_i @ k_j / sqrt(d)`` (+ optional bias).  Default ``degree=2``.
The unconstrained parameter ``theta`` is initialized to
``log(expm1(delta_init))`` so softplus(θ) starts at ``delta_init`` (default
1.0).  Softplus keeps Δ strictly positive at finite values.

Score transform and row-wise normalization stay in float32.  Empty rows (no
positive ReLU) are exactly zero.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import ModelConfig
from core.model import CausalAttention, Transformer

def squared_relumax_delta_weights(scores, delta, visible, degree):
    """Return causal, max-centered ReLU^degree weights in float32.

    ``scores``: ``[B, H, T, T]``, ``delta``: ``[H, T]`` (already > 0),
    ``visible``: causal ``[T, T]``.
    """
    scores_fp32 = scores.float()
    delta_fp32 = delta.float()[None, :, :, None]
    visible = visible.to(dtype=torch.bool)[None, None, :, :]

    top = scores_fp32.masked_fill(~visible, torch.finfo(scores_fp32.dtype).min)
    top = top.max(dim=-1, keepdim=True).values

    shifted = torch.where(
        visible,
        scores_fp32 - top + delta_fp32,
        torch.zeros_like(scores_fp32),
    )
    numerator = torch.relu(shifted).pow(degree)
    denominator = numerator.sum(dim=-1, keepdim=True)
    nonzero = denominator > 0
    safe_denominator = torch.where(nonzero, denominator, torch.ones_like(denominator))
    weights = numerator / safe_denominator
    return torch.where(nonzero, weights, torch.zeros_like(weights))


@dataclass
class Config(ModelConfig):
    name: str = "squared_relumax_delta"
    degree: int = 2
    delta_init: float = 1.0

    def __post_init__(self):
        if self.degree < 1:
            raise ValueError(f"degree must be at least 1, got {self.degree}")
        if self.delta_init <= 0:
            raise ValueError(
                f"delta_init must be positive for softplus parameterization, "
                f"got {self.delta_init}"
            )


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.degree = config.degree
        # Unconstrained θ; effective Δ = softplus(θ) starts at delta_init.
        theta_init = math.log(math.expm1(float(config.delta_init)))
        self.theta = nn.Parameter(
            torch.full((config.n_head, config.block_size), theta_init)
        )

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        delta = F.softplus(self.theta[:, :t])
        weights = squared_relumax_delta_weights(scores, delta, visible, self.degree)
        weights = self.attn_dropout(weights).to(dtype=v.dtype)
        return torch.matmul(weights, v)


def build_model(config):
    return Transformer(
        config,
        attention=Attention,
        positional_markers=("transformer.wpe", "attn.theta"),
    )
