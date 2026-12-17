"""Taylor attention on mean-centered scores, with negatives clipped after the series.

For each causal query row:

    m_i  = mean_{j <= i} s_ij
    x_ij = s_ij - m_i
    a_ij = sum_{p=0}^{n_taylor-1} x_ij^p / p!     # e.g. 1 + x + x^2/2 + x^3/6
    a_ij = ReLU(a_ij)                              # clip negatives AFTER the polynomial
    w_ij ∝ a_ij

Default ``n_taylor=4`` keeps terms through ``x^3 / 3!``, matching the
``n_taylor`` convention of the plain ``taylor`` model.  Empty / all-clipped
rows are handled by the same ``clamp_min`` denominator guard as ``taylor``.
"""

import math
from dataclasses import dataclass

import torch

from core.config import ModelConfig
from core.model import CausalAttention, Transformer

UNGUARDED_EPS = 1e-8


def taylor_mean_weights(scores, visible, n_taylor, clamp_min):
    """Causal Taylor weights: series on (scores - mean), then ReLU on the result."""
    keep = visible.to(dtype=scores.dtype)
    masked = scores * keep
    counts = keep.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = masked.sum(dim=-1, keepdim=True) / counts
    centered = (scores - mean) * keep

    weights = torch.ones_like(centered)
    term = torch.ones_like(centered)
    for p in range(1, n_taylor):
        term = term * centered / p
        weights = weights + term

    # Clip negative polynomial values after the series (not the centered scores).
    weights = weights.clamp_min(0.0)
    if clamp_min > 0:
        weights = weights.clamp(min=clamp_min)
    weights = weights * keep
    total = weights.sum(dim=-1, keepdim=True)
    if clamp_min > 0:
        return weights / total.clamp(min=clamp_min)
    return weights / (total + UNGUARDED_EPS)


@dataclass
class Config(ModelConfig):
    name: str = "taylor_mean"
    n_taylor: int = 4  # 1 + x + x^2/2! + x^3/3!
    clamp_min: float = 1e-6

    def __post_init__(self):
        if self.n_taylor < 1:
            raise ValueError(f"n_taylor must be at least 1, got {self.n_taylor}")
        if self.clamp_min < 0:
            raise ValueError(f"clamp_min must be >= 0, got {self.clamp_min}")


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.n_taylor = config.n_taylor
        self.clamp_min = config.clamp_min

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = taylor_mean_weights(scores, visible, self.n_taylor, self.clamp_min)
        return torch.matmul(self.attn_dropout(weights), v)


def build_model(config):
    return Transformer(config, attention=Attention)
