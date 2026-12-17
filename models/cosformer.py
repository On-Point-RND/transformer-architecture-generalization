"""cosFormer attention (Qin et al., ICLR 2022): softmax replaced by ReLU
features and a cos-based recency re-weighting.

    w_ij = ReLU(q_i) . ReLU(k_j) * cos(pi/2 * (i - j) / M),   j <= i
    o_i  = sum_j w_ij v_j / sum_j w_ij

The two softmax properties the paper keeps are both here: the weights are
non-negative (ReLU) and the cos term concentrates them on nearby tokens. By
Ptolemy's identity the cos splits into cos*cos + sin*sin of absolute positions,
which is what gives the paper its O(N) form. This repo compares what the
mechanisms can learn, not their speed, so the weights are built as the
equivalent masked T x T matrix, as in taylor and relumax.

M is block_size rather than the current length the reference code uses: with M
fixed, the weights of position i do not depend on how many tokens follow it, so
attention stays causal under right-padding and token-by-token decoding.
block_size >= T also keeps every cos factor positive.

``reweight: false`` drops the cos term, the paper's phi_ReLU ablation (Table 6).
"""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from core.config import ModelConfig
from core.model import CausalAttention, Transformer

COSFORMER_EPS = 1e-6  # denominator floor, as in the reference implementation


def cosformer_weights(q, k, visible, max_len, reweight=True):
    """Row-normalised attention weights [..., T, T] from q, k [..., T, head_dim]."""
    weights = torch.matmul(F.relu(q), F.relu(k).transpose(-2, -1))
    if reweight:
        pos = torch.arange(q.size(-2), device=q.device, dtype=torch.float32)
        # positions in float32: bf16 cannot hold integers above 256 exactly
        cos = torch.cos(math.pi / 2 * (pos[:, None] - pos[None, :]) / max_len)
        weights = weights * cos.to(weights.dtype)
    weights = weights * visible.to(weights.dtype)
    return weights / weights.sum(dim=-1, keepdim=True).clamp(min=COSFORMER_EPS)


@dataclass
class Config(ModelConfig):
    name: str = "cosformer"
    reweight: bool = True  # cos re-weighting; false = ReLU features only


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.max_len = config.block_size  # M in the paper
        self.reweight = config.reweight

    def _mix_values(self, q, k, v, t, device):
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = cosformer_weights(q, k, visible, self.max_len, self.reweight)
        return torch.matmul(self.attn_dropout(weights), v)


def build_model(config):
    return Transformer(config, attention=Attention)
