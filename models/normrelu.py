"""Normalized ReLU attention (sum-to-one over the causal past).

    w_ij = ReLU(s_ij) / sum_{k<=i} ReLU(s_ik),   s_ij = q_i . k_j / sqrt(d)

Weights are non-negative and sum to one on every row whose scores have at least
one positive entry. If every causal score is <= 0 the denominator is zero: that
row falls back to the uniform distribution over the visible (causal) positions,
so the sum-to-one property still holds.

Explicit T x T path, same pattern as relumax / sparsemax.
"""

import math
from dataclasses import dataclass

import torch

from core.config import ModelConfig
from core.model import CausalAttention, Transformer

NORMRELU_EPS = 1e-12


def normrelu_weights(scores, causal):
    """Row-wise ReLU / sum(ReLU); uniform over causal past if the row is all <=0."""
    visible = causal.to(dtype=scores.dtype)
    relu = scores.clamp(min=0.0) * visible
    denom = relu.sum(dim=-1, keepdim=True)
    weights = relu / denom.clamp(min=NORMRELU_EPS)
    # all-nonpositive causal scores → uniform on the visible prefix
    empty = denom <= NORMRELU_EPS
    if empty.any():
        uniform = visible / visible.sum(dim=-1, keepdim=True).clamp(min=NORMRELU_EPS)
        weights = torch.where(empty, uniform, weights)
    return weights


@dataclass
class Config(ModelConfig):
    name: str = "normrelu"


class Attention(CausalAttention):
    needs_scores = True

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        causal = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        # mask future before ReLU so negatives there never enter the sum
        scores = scores.masked_fill(~causal, 0.0)
        weights = normrelu_weights(scores, causal)
        return torch.matmul(self.attn_dropout(weights), v)


def build_model(config):
    return Transformer(config, attention=Attention)
