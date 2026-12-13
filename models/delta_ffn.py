"""Dense GDN and KDA blocks with SwiGLU and FLA chunk attention."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from core.config import ModelConfig
from core.model import Transformer
from models.ffn_gating import GatedMLP


@dataclass
class Config(ModelConfig):
    name: str = "gdn_ffn"
    norm: str = "rms"
    ffn: str = "swiglu"
    ffn_hidden: int = 512
    conv_size: int = 4
    scan_chunk_size: int = 16


def chunk_scan_fp32(q, k, v, g, beta, chunk_size=16):
    """Solve delta updates within each chunk; carry the state between chunks.

    Inputs are [batch, time, head, feature]; g is the log decay on keys.
    Pairwise decay differences avoid exponentiating inverse decays.
    """
    q, k, v, g = (x.transpose(1, 2).float() for x in (q, k, v, g))
    beta = beta.transpose(1, 2).float()
    q = q * (k.shape[-1] ** -0.5)
    state = q.new_zeros(q.shape[0], q.shape[1], k.shape[-1], v.shape[-1])
    outputs = []
    for start in range(0, q.shape[2], chunk_size):
        qc, kc, vc, gc = (x[:, :, start:start + chunk_size] for x in (q, k, v, g))
        bc = beta[:, :, start:start + chunk_size]
        gc = gc.cumsum(2)
        size = qc.shape[2]
        lower = torch.ones(size, size, dtype=torch.bool, device=q.device).tril()
        decay = (gc.unsqueeze(3) - gc.unsqueeze(2)).masked_fill(
            ~lower[None, None, :, :, None], 0).exp()
        kk = torch.einsum("bhik,bhjk,bhijk->bhij", kc, kc, decay)
        system = (kk * bc.unsqueeze(-1)).tril(-1)
        system = system + torch.eye(size, dtype=q.dtype, device=q.device)
        rhs = bc.unsqueeze(-1) * (vc - (kc * gc.exp()) @ state)
        errors = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        qk = torch.einsum("bhik,bhjk,bhijk->bhij", qc, kc, decay).tril()
        outputs.append((qc * gc.exp()) @ state + qk @ errors)
        final_decay = gc[:, :, -1:]
        state = final_decay.transpose(-1, -2).exp() * state
        state = state + (kc * (final_decay - gc).exp()).transpose(-1, -2) @ errors
    return torch.cat(outputs, dim=2).transpose(1, 2)


class DeltaAttention(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        self.is_kda = config.name == "kda"
        self.n_head = config.n_head
        hidden = config.n_embd
        if hidden % (4 * self.n_head):
            raise ValueError("n_embd must be divisible by 4 * n_head")
        self.key_dim = hidden // self.n_head if self.is_kda else 3 * hidden // (4 * self.n_head)
        self.value_dim = hidden // self.n_head if self.is_kda else 3 * hidden // (2 * self.n_head)
        keys, values = self.n_head * self.key_dim, self.n_head * self.value_dim
        self.chunk_size = config.scan_chunk_size
        self.q_proj = nn.Linear(hidden, keys, bias=False)
        self.k_proj = nn.Linear(hidden, keys, bias=False)
        self.v_proj = nn.Linear(hidden, values, bias=False)
        for name, width in (("q_conv", keys), ("k_conv", keys), ("v_conv", values)):
            setattr(self, name, nn.Conv1d(width, width, config.conv_size, groups=width,
                                         padding=config.conv_size - 1, bias=False))
        self.b_proj = nn.Linear(hidden, self.n_head, bias=False)
        gate_width = keys if self.is_kda else self.n_head
        if self.is_kda:
            self.f_proj = nn.Sequential(nn.Linear(hidden, self.value_dim, bias=False),
                                        nn.Linear(self.value_dim, keys, bias=False))
            self.g_proj = nn.Sequential(nn.Linear(hidden, self.value_dim, bias=False),
                                        nn.Linear(self.value_dim, values, bias=True))
        else:
            self.f_proj = nn.Linear(hidden, self.n_head, bias=False)
            self.g_proj = nn.Linear(hidden, values, bias=False)
        self.A_log = nn.Parameter(torch.empty(self.n_head).uniform_(1, 16).log())
        dt = torch.exp(torch.empty(gate_width).uniform_(math.log(0.001), math.log(0.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.o_norm = nn.RMSNorm(self.value_dim, eps=1e-5)
        self.c_proj = nn.Linear(values, hidden, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        projected = []
        for proj, conv, width in ((self.q_proj, self.q_conv, self.key_dim),
                                  (self.k_proj, self.k_conv, self.key_dim),
                                  (self.v_proj, self.v_conv, self.value_dim)):
            y = F.silu(conv(proj(x).transpose(1, 2))[:, :, :length].transpose(1, 2))
            projected.append(y.reshape(batch, length, self.n_head, width))
        q, k, v = projected
        q, k = [(z.float() * torch.rsqrt(z.float().square().sum(-1, keepdim=True) + 1e-6))
                .to(z.dtype) for z in (q, k)]
        raw_gate = self.f_proj(x).float() + self.dt_bias
        width = self.key_dim if self.is_kda else 1
        g = -self.A_log.exp()[None, None, :, None] * F.softplus(
            raw_gate.reshape(batch, length, self.n_head, width))
        beta = self.b_proj(x).float().sigmoid()
        if self.is_kda:
            from fla.ops.kda import chunk_kda
            o, _ = chunk_kda(q, k, v, g, beta, use_qk_l2norm_in_kernel=False)
        else:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            o, _ = chunk_gated_delta_rule(q, k, v, g.squeeze(-1), beta,
                                         use_qk_l2norm_in_kernel=False)
        gate = self.g_proj(x).reshape(batch, length, self.n_head, self.value_dim).float()
        gate = gate.sigmoid() if self.is_kda else F.silu(gate)
        normed = F.rms_norm(o.float(), (self.value_dim,), self.o_norm.weight, 1e-5)
        return self.c_proj((normed * gate).to(v.dtype).reshape(batch, length, -1))


def build_model(config):
    return Transformer(config, attention=DeltaAttention, mlp=GatedMLP, use_pos_embedding=False)
