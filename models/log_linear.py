"""Log-linear attention (Guo et al., ICLR 2026) through the authors' own code.

The network is the official ``hattention`` package used as is: its backbone
(embeddings; blocks of RMSNorm -> log-linear mixer -> RMSNorm -> SwiGLU MLP;
final RMSNorm), its lambda parameterisation and its weight initialisation.
This file only adapts it to the training loop -- an untied LM head, the loss
with ``ignore_index=-1``, the optimizer groups and the run reports.

    base: mamba2          -> hattention.HAttentionModel      (Log-Linear Mamba-2)
    base: gated_deltanet  -> hattention.HGatedDeltaNetModel  (Log-Linear Gated DeltaNet)

These are the authors' architectures, not models/mamba2.py or
models/gated_deltanet.py with a hierarchy added: their blocks carry an MLP,
their GDN has beta in (0, 1) only (no negative eigenvalues), and they come
from flash-linear-attention 0.1.2.

The package has no license, so nothing from it is copied here; it is an
external dependency, see requirements-loglinear.txt. Its kernels are CUDA-only,
and the FLA it pins is older than the one models/gated_deltanet.py's FLA path
expects, so install it in an environment of its own.
"""

from dataclasses import dataclass

import torch.nn as nn
from torch.nn import functional as F

from core.config import ModelConfig
from core.model import Transformer

MAX_SEQUENCE_LENGTH = 2048 * 8  # fixed in hattention; sets its number of levels
BASES = ("mamba2", "gated_deltanet")


@dataclass
class Config(ModelConfig):
    name: str = "log_linear"
    norm: str = "rms"  # the official blocks use RMSNorm; nothing else is accepted
    base: str = "mamba2"  # mamba2 | gated_deltanet
    head_dim: int = 0  # 0: mamba2 expand*n_embd/n_head, gated_deltanet n_embd/n_head
    expand: int = 2  # mamba2: inner width expand*n_embd; gated_deltanet: expand_v
    d_state: int = 128  # mamba2 SSM state size
    d_conv: int = 4  # short causal convolution width
    chunk_size: int = 256  # mamba2 scan chunk
    initializer_range: float = 0.006  # std of Linear/Embedding init, as in the paper

    def __post_init__(self):
        if self.base not in BASES:
            raise ValueError(f"model.base must be {'/'.join(BASES)}, got {self.base!r}")
        if self.norm != "rms":
            raise ValueError("model.norm: log_linear runs the official blocks, which use "
                             "RMSNorm; only 'rms' is possible")
        if self.dropout:
            raise ValueError("model.dropout: the official blocks have no dropout")
        if self.bias and self.base == "gated_deltanet":
            raise ValueError("model.bias: the official Gated DeltaNet layer has no biases")
        if self.block_size > MAX_SEQUENCE_LENGTH:
            raise ValueError(f"model.block_size must be <= {MAX_SEQUENCE_LENGTH}, the "
                             f"longest sequence hattention builds levels for")
        width = self.expand * self.n_embd if self.base == "mamba2" else self.n_embd
        if not self.head_dim and width % self.n_head:
            raise ValueError(f"cannot derive head_dim: {width} is not divisible by "
                             f"n_head={self.n_head}; set model.head_dim")
        if self.base == "mamba2" and self.n_head * self.resolved_head_dim != width:
            raise ValueError(f"mamba2 needs n_head * head_dim == expand * n_embd "
                             f"({self.n_head} * {self.resolved_head_dim} != {width})")

    @property
    def resolved_head_dim(self):
        if self.head_dim:
            return self.head_dim
        width = self.expand * self.n_embd if self.base == "mamba2" else self.n_embd
        return width // self.n_head


def _import_hattention():
    try:
        import hattention
    except Exception as error:  # missing package, or a CUDA/FLA import failure inside it
        raise RuntimeError(
            "model 'log_linear' needs the authors' hattention package (CUDA only); "
            "install it from requirements-loglinear.txt in a separate environment"
        ) from error
    return hattention


def _official_backbone(config):
    hattention = _import_hattention()
    common = dict(
        vocab_size=config.vocab_size,
        hidden_size=config.n_embd,
        num_hidden_layers=config.n_layer,
        num_heads=config.n_head,
        head_dim=config.resolved_head_dim,
        initializer_range=config.initializer_range,
        pad_token_id=None,  # some tasks use token 0 as data; no padding_idx
        tie_word_embeddings=False,
        use_cache=False,
    )
    if config.base == "mamba2":
        hf_config = hattention.HAttentionConfig(
            **common,
            state_size=config.d_state,
            expand=config.expand,
            conv_kernel=config.d_conv,
            chunk_size=config.chunk_size,
            use_bias=config.bias,
            residual_in_fp32=False,  # HAttentionBlock rejects True
        )
        return hattention.HAttentionModel(hf_config)
    hf_config = hattention.HGatedDeltaNetConfig(
        **common,
        expand_v=config.expand,
        conv_size=config.d_conv,
        max_position_embeddings=config.block_size,
    )
    return hattention.HGatedDeltaNetModel(hf_config)


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.vocab_size is None:
            raise ValueError("vocab_size must be filled from the task")
        self.config = config
        self.backbone = _official_backbone(config)  # initialised by its own post_init
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=config.initializer_range)

    def forward(self, idx, targets=None):
        _, t = idx.size()
        if t > self.config.block_size:
            raise ValueError(f"Cannot forward sequence of length {t}, block size is only "
                             f"{self.config.block_size}")
        if idx.device.type != "cuda":
            raise RuntimeError("model 'log_linear' runs the official CUDA kernels only; "
                               "set hardware.device: gpu")
        x = self.backbone(input_ids=idx, use_cache=False, return_dict=True).last_hidden_state
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                               ignore_index=-1)
        return logits, loss

    def param_report(self):
        return {
            "positional_encoding": "nope",
            "positional_parameters": {"trainable": 0, "frozen": 0, "total": 0},
        }

    def get_num_params(self, non_embedding=True):
        return sum(p.numel() for p in self.parameters())

    def configure_optimizers(self, optimizer, device_type):
        # the weight-decay grouping every other model uses; it reads only parameters
        return Transformer.configure_optimizers(self, optimizer, device_type)

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        return -1.0  # the shared estimate assumes attention


def build_model(config):
    return Model(config)
