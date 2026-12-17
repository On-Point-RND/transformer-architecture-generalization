"""Compact-support ReLU-mean attention (relumax with mean instead of max).

For every causal query row:

    m_i  = mean_{j <= i} s_ij
    w_ij ∝ ReLU(1 + (s_ij - m_i) / window)^degree

No learned Δ — the leading 1 and the window are fixed hyperparameters
(same shape as classic ``relumax``, but centered on the causal mean).
"""

import math
from dataclasses import dataclass

import torch

from core.config import ModelConfig
from core.model import CausalAttention, Transformer

RELUMEAN_EPS = 1e-12


def relumean_weights(scores, visible, degree, window):
    keep = visible.to(dtype=scores.dtype)
    masked = torch.where(visible, scores, torch.zeros_like(scores))
    counts = keep.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = masked.sum(dim=-1, keepdim=True) / counts
    inside = (1.0 + (scores - mean) / window).clamp(min=0.0)
    weights = inside.pow(degree) * keep
    return weights / weights.sum(dim=-1, keepdim=True).clamp(min=RELUMEAN_EPS)


@dataclass
class Config(ModelConfig):
    name: str = "relumean"
    degree: int = 2
    window: float = 1.0

    def __post_init__(self):
        if self.degree < 1:
            raise ValueError(f"degree must be at least 1, got {self.degree}")
        if self.window <= 0:
            raise ValueError(f"window must be positive, got {self.window}")


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.degree = config.degree
        self.window = config.window

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = relumean_weights(scores, visible, self.degree, self.window)
        return torch.matmul(self.attn_dropout(weights), v)


def build_model(config):
    return Transformer(config, attention=Attention)
