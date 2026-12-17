"""Rectified attention without sum-to-one: ReLA, TRA and TDA.

    rela  w_ij = ReLU(q_i . k_j / sqrt(d))^p                          (Zhang et al., 2021)
    tra   w_ij = ReLU(q~_i . k~_j - tau_i)^p,  tau_i = beta sqrt(2 log((i+1)/kappa) / d)
    tda   w_ij = tra_1(i, j) - lambda * tra_2(i, j)    two query/key views, one value
    o_i   = RMSNorm(sum_{j<=i} w_ij v_j)  per head, then the usual output projection

TRA and TDA are Huang et al., 2026, "Threshold Differential Attention". q~, k~
are unit vectors, so their scores are cosines and the threshold has a fixed
scale; i is the 0-indexed query position, so tau = 0 at the first token and
grows like the maximum of i noise scores. The weights are not normalised to sum
to one -- no attention sink is needed, and a row may be entirely zero -- which
is why every head's output is RMS-normalised.

Written from the paper and checked against the authors' kernel formula
(github.com/snap-research/TDA: tau with kappa = 1, lambda in [0, 1],
values shared by the two views). Their code is not used: it is CUDA/Triton only
and licensed for non-commercial research. As in their kernel, beta is a fixed
constant by default; learn_beta makes it a softplus-parameterized positive
parameter. TDA's lambda is sigmoid-parameterized into (0, 1). The T x T weights
are built explicitly, as in taylor and relumax.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from core.config import ModelConfig
from core.model import Transformer


def _softplus_inv(y: float) -> float:
    """Inverse of softplus for a positive init so softplus(raw) == y."""
    if y <= 0:
        raise ValueError(f"softplus inverse needs y > 0, got {y}")
    # softplus(x)=x for large x; else log(expm1(y))
    return y if y > 20.0 else math.log(math.expm1(y))


def _logit(p: float) -> float:
    """Inverse sigmoid; p clamped away from {0,1} for a finite logit."""
    eps = 1e-6
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


@dataclass
class ReLAConfig(ModelConfig):
    name: str = "rela"
    power: float = 1.0  # plain ReLU; the paper's ReLA baseline

    def __post_init__(self):
        if self.power < 1:
            raise ValueError(f"model.power must be >= 1, got {self.power}")


@dataclass
class TRAConfig(ModelConfig):
    name: str = "tra"
    power: float = 2.0  # p; the paper finds 2 best
    beta: float = 1.0  # threshold scale
    kappa: float = 1.0  # expected spurious survivors per row
    learn_beta: bool = False

    def __post_init__(self):
        if self.power < 1:
            raise ValueError(f"model.power must be >= 1, got {self.power}")
        if self.beta <= 0 or self.kappa <= 0:
            raise ValueError("model.beta and model.kappa must be positive")


@dataclass
class TDAConfig(TRAConfig):
    name: str = "tda"
    lambda_init: float = 0.5  # inhibition strength; stored as logit, used via sigmoid

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.lambda_init <= 1:
            raise ValueError(f"model.lambda_init must be in [0, 1], got {self.lambda_init}")


class RectifiedAttention(nn.Module):
    """Shared plumbing: projections, causal rectified weights, per-head RMSNorm."""

    n_views = 1  # query/key pairs; TDA has two

    def __init__(self, config, layer_idx=0):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.power = config.power
        self.c_attn = nn.Linear(config.n_embd, (2 * self.n_views + 1) * config.n_embd,
                                bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.head_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def rectified(self, scores, causal, threshold=0.0):
        weights = (scores - threshold).clamp_min(0.0)
        if self.power != 1:
            weights = weights.pow(self.power)
        return weights.masked_fill(~causal, 0.0)

    def weights(self, qk, causal):
        raise NotImplementedError

    def forward(self, x):
        b, t, c = x.size()
        heads = [part.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                 for part in self.c_attn(x).split(c, dim=2)]
        *qk, v = heads  # q1, k1[, q2, k2], v: [B, n_head, T, head_dim]
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        # TRA/TDA build weights in float32 (normalized q/k); cast v / out to match.
        attn = self.attn_dropout(self.weights(qk, causal))
        y = self.head_norm(attn @ v.to(attn.dtype))
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        y = y.to(self.c_proj.weight.dtype)
        return self.resid_dropout(self.c_proj(y))


class ReLAAttention(RectifiedAttention):
    def weights(self, qk, causal):
        q, k = qk
        return self.rectified(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), causal)


class TRAAttention(RectifiedAttention):
    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.learn_beta = bool(config.learn_beta)
        self.kappa = config.kappa
        if self.learn_beta:
            # unconstrained raw; effective beta = softplus(raw) > 0
            self.beta = nn.Parameter(torch.tensor(_softplus_inv(float(config.beta))))
        else:
            self.register_buffer("beta", torch.tensor(float(config.beta)), persistent=False)

    def beta_value(self):
        return F.softplus(self.beta) if self.learn_beta else self.beta

    def threshold(self, t, device):
        """tau for every query position, as [t, 1]; clamped at 0 while (i+1) < kappa."""
        log_ratio = torch.log(torch.arange(1, t + 1, device=device, dtype=torch.float32)
                              / self.kappa)
        beta = self.beta_value().float()
        return (beta * torch.sqrt(2 * log_ratio.clamp_min(0) / self.head_dim))[:, None]

    def view(self, q, k, causal, tau):
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        return self.rectified(q @ k.transpose(-2, -1), causal, tau)

    def weights(self, qk, causal):
        q, k = qk
        return self.view(q, k, causal, self.threshold(q.size(-2), q.device))


class TDAAttention(TRAAttention):
    n_views = 2

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        # unconstrained logit; effective lambda = sigmoid(lam) ∈ (0, 1)
        self.lam = nn.Parameter(torch.tensor(_logit(float(config.lambda_init))))

    def weights(self, qk, causal):
        q1, k1, q2, k2 = qk
        tau = self.threshold(q1.size(-2), q1.device)
        excite = self.view(q1, k1, causal, tau)
        inhibit = self.view(q2, k2, causal, tau)
        return excite - torch.sigmoid(self.lam) * inhibit


def build_rela(config):
    return Transformer(config, attention=ReLAAttention)


def build_tra(config):
    return Transformer(config, attention=TRAAttention)


def build_tda(config):
    return Transformer(config, attention=TDAAttention)
