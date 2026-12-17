import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from core.config import ModelConfig
from core.model import CausalAttention, Transformer


def polynomial_weights(scores, visible, scale, degree):
    keep = visible.to(scores.dtype)
    return scale * scores.pow(degree) * keep


@dataclass
class Config(ModelConfig):
    name: str = "polynomial"
    degree: int = 3

    def __post_init__(self):
        if self.degree < 1:
            raise ValueError(f"degree must be at least 1, got {self.degree}")


class Attention(CausalAttention):
    needs_scores = True

    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.degree = config.degree
        self.scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(config.block_size)))

    def _mix_values(self, q, k, v, t, device):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = self.add_bias(scores, q, k)
        visible = torch.ones(t, t, device=device, dtype=torch.bool).tril()
        weights = polynomial_weights(scores, visible, self.scale, self.degree)
        return torch.matmul(self.attn_dropout(weights), v)


def build_model(config):
    return Transformer(config, attention=Attention)
