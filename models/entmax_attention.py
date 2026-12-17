"""Sparse attention through alpha-entmax: Sparsemax, alpha-entmax and ASEntmax.

    weights_i = alpha-entmax(q_i . k_j / sqrt(d)  for j <= i)

alpha-entmax (Peters et al., 2019) interpolates between softmax (alpha -> 1)
and sparsemax (alpha = 2): the weights of a row still sum to one, but every
score below a row-wise threshold gets an exact zero. Three models:

    sparsemax  alpha = 2                 (Martins & Astudillo, 2016)
    entmax     alpha = 4/3 by default; any alpha > 1
    asentmax   alpha = 1.5, and queries scaled by a length-dependent factor
                   q_i <- q_i * (delta + beta_i * log(i + 2) ** gamma_i)
               (Vasylenko et al., 2025, "Long-Context Generalization with
               Sparse Attention"); i is the 0-indexed query position.
               scale_type "adapt": beta_i = softplus(W_b x_i), gamma_i =
               r * tanh(W_g x_i), per head and position (their
               "adapt-softplus-tanh"); "learn": one beta, gamma per head.

The mappings are the authors' `entmax` package (pip install entmax); the
scaling follows deep-spin/asentmax (synthetic/src/models/architectures/
sparse_gemma.py), including the fp32 upcast of the scores before the mapping.
Their fused AdaSplash kernels are not used: the T x T scores are built
explicitly, as in taylor and relumax. Positions come from the repo's learnt
embedding, whereas the authors pair ASEntmax with NAPE (ALiBi on half the
heads, no positional encoding on the scaled ones).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from core.config import ModelConfig
from core.model import CausalAttention, Transformer

MASKED = -1e9  # finite on purpose: the mappings sort and sum scores, -inf gives inf - inf
SCALE_TYPES = ("adapt", "learn")


@dataclass
class SparsemaxConfig(ModelConfig):
    name: str = "sparsemax"


@dataclass
class EntmaxConfig(ModelConfig):
    name: str = "entmax"
    alpha: float = 4 / 3  # > 1; 1.5 and 2 use the exact sort-based mappings
    n_iter: int = 50  # bisection steps for any other alpha

    def __post_init__(self):
        if self.alpha <= 1:
            raise ValueError(f"model.alpha must be > 1 (1 is softmax), got {self.alpha}")


@dataclass
class ASEntmaxConfig(EntmaxConfig):
    name: str = "asentmax"
    alpha: float = 1.5
    scale_type: str = "adapt"  # adapt | learn
    scale_delta: float = 1.0  # delta: the scale's floor
    scale_gamma_range: float = 2.0  # r: |gamma| <= r under "adapt"

    def __post_init__(self):
        super().__post_init__()
        if self.scale_type not in SCALE_TYPES:
            raise ValueError(f"model.scale_type must be {'/'.join(SCALE_TYPES)}, "
                             f"got {self.scale_type!r}")


def entmax_mapping(alpha, n_iter):
    """The row-wise alpha-entmax over the last dimension."""
    try:
        from entmax import entmax15, entmax_bisect, sparsemax
    except ImportError as error:
        raise RuntimeError("models sparsemax/entmax/asentmax need the entmax package: "
                           "pip install entmax") from error
    if alpha == 2:
        return lambda scores: sparsemax(scores, dim=-1)
    if alpha == 1.5:
        return lambda scores: entmax15(scores, dim=-1)
    return lambda scores: entmax_bisect(scores, alpha=alpha, dim=-1, n_iter=n_iter)


class EntmaxAttention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.mapping = entmax_mapping(getattr(config, "alpha", 2.0), getattr(config, "n_iter", 50))

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        causal = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = self.mapping(scores.masked_fill(~causal, MASKED))
        return torch.matmul(self.attn_dropout(weights), v)


class ASEntmaxAttention(EntmaxAttention):
    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.scale_type = config.scale_type
        self.delta = config.scale_delta
        self.gamma_range = config.scale_gamma_range
        if self.scale_type == "adapt":
            self.beta_proj = nn.Linear(config.n_embd, config.n_head, bias=False)
            self.gamma_proj = nn.Linear(config.n_embd, config.n_head, bias=False)
        else:  # 1-D on purpose: weight decay ("matrices") skips them, as the authors' wd = 0
            self.beta = nn.Parameter(torch.empty(config.n_head).uniform_(0.1, 1.0))
            self.gamma = nn.Parameter(torch.empty(config.n_head).normal_(0.0, 0.1))

    def length_scale(self, x):
        """delta + beta * log(i + 2) ** gamma, as [B or 1, n_head, T, 1]."""
        t = x.size(1)
        log_pos = torch.log(torch.arange(2, t + 2, device=x.device, dtype=torch.float32))
        log_pos = log_pos.view(1, 1, t, 1)
        if self.scale_type == "adapt":
            beta = F.softplus(self.beta_proj(x).float()).transpose(1, 2)[..., None]
            gamma = self.gamma_range * torch.tanh(self.gamma_proj(x).float()).transpose(1, 2)[..., None]
        else:
            beta = self.beta.float().view(1, -1, 1, 1)
            gamma = self.gamma.float().view(1, -1, 1, 1)
        return self.delta + beta * log_pos ** gamma

    def forward(self, x):
        b, t, c = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        shape = (b, t, self.n_head, self.head_dim)
        q, k, v = (q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2),
                   v.view(shape).transpose(1, 2))
        q = q * self.length_scale(x).to(q.dtype)
        y = self._mix_values(q, k, v, t, x.device)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))


def build_sparsemax(config):
    return Transformer(config, attention=EntmaxAttention)


def build_entmax(config):
    return Transformer(config, attention=EntmaxAttention)


def build_asentmax(config):
    return Transformer(config, attention=ASEntmaxAttention)
