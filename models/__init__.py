"""Explicit model registry: config schema plus one concrete builder per model."""

from core.config import ModelConfig
from core.model import Transformer
from models.attention_design import Config as AttentionConfig
from models.attention_design import build_model as build_attention
from models.cosformer import Config as CosformerConfig
from models.cosformer import build_model as build_cosformer
from models.entmax_attention import (
    ASEntmaxConfig, EntmaxConfig, SparsemaxConfig,
    build_asentmax, build_entmax, build_sparsemax,
)
from models.ffn_gating import Config as FFNConfig
from models.ffn_gating import build_model as build_ffn
from models.gated_deltanet import Config as GatedDeltaNetConfig
from models.gated_deltanet import Model as GatedDeltaNetModel
from models.gated_deltanet2 import Config as GatedDeltaNet2Config
from models.gated_deltanet2 import Model as GatedDeltaNet2Model
from models.gdn2_attention import Config as GDN2AttentionConfig
from models.gdn2_attention import Model as GDN2AttentionModel
from models.log_linear import Config as LogLinearConfig
from models.log_linear import build_model as build_log_linear
from models.looped import Config as LoopedConfig
from models.looped import build_model as build_looped
from models.lstm import build_model as build_lstm
from models.lssa import LSSAConfig, LSSARConfig, build_lssa, build_lssar
from models.mamba2 import Config as Mamba2Config
from models.mamba2 import Model as Mamba2Model
from models.mamba3 import Config as Mamba3Config
from models.mamba3 import Model as Mamba3Model
from models.normrelu import Config as NormReLUConfig
from models.normrelu import build_model as build_normrelu
from models.polynomial import Config as PolynomialConfig
from models.polynomial import build_model as build_polynomial
from models.positional import Config as PositionalConfig
from models.positional import build_model as build_positional
from models.relu_delta import Config as ReLUDeltaConfig
from models.relu_delta import build_model as build_relu_delta
from models.relumax import Config as RelumaxConfig
from models.relumax import build_model as build_relumax
from models.relumean import Config as RelumeanConfig
from models.relumean import build_model as build_relumean
from models.squared_relu_delta import Config as SquaredReLUDeltaConfig
from models.squared_relu_delta import build_model as build_squared_relu_delta
from models.squared_relumax_delta import Config as SquaredRelumaxDeltaConfig
from models.squared_relumax_delta import build_model as build_squared_relumax_delta
from models.squared_relumean import Config as SquaredRelumeanConfig
from models.squared_relumean import build_model as build_squared_relumean
from models.taylor import Config as TaylorConfig
from models.taylor import build_model as build_taylor
from models.taylor_mean import Config as TaylorMeanConfig
from models.taylor_mean import build_model as build_taylor_mean
from models.threshold_attention import (
    ReLAConfig, TDAConfig, TRAConfig, build_rela, build_tda, build_tra,
)


def build_vanilla(config):
    return Transformer(config)


MODELS = {
    "vanilla": (ModelConfig, build_vanilla),
    "lstm": (ModelConfig, build_lstm),
    "positional": (PositionalConfig, build_positional),
    "attention_design": (AttentionConfig, build_attention),
    "ffn_gating": (FFNConfig, build_ffn),
    "gated_deltanet": (GatedDeltaNetConfig, GatedDeltaNetModel),
    "gated_deltanet2": (GatedDeltaNet2Config, GatedDeltaNet2Model),
    "gdn2_attention": (GDN2AttentionConfig, GDN2AttentionModel),
    "looped": (LoopedConfig, build_looped),
    "taylor": (TaylorConfig, build_taylor),
    "taylor_mean": (TaylorMeanConfig, build_taylor_mean),
    "cosformer": (CosformerConfig, build_cosformer),
    "polynomial": (PolynomialConfig, build_polynomial),
    "relumax": (RelumaxConfig, build_relumax),
    "relumean": (RelumeanConfig, build_relumean),
    "squared_relumean": (SquaredRelumeanConfig, build_squared_relumean),
    "relu_delta": (ReLUDeltaConfig, build_relu_delta),
    "squared_relu_delta": (SquaredReLUDeltaConfig, build_squared_relu_delta),
    "squared_relumax_delta": (SquaredRelumaxDeltaConfig, build_squared_relumax_delta),
    "normrelu": (NormReLUConfig, build_normrelu),
    "rela": (ReLAConfig, build_rela),
    "tra": (TRAConfig, build_tra),
    "tda": (TDAConfig, build_tda),
    "sparsemax": (SparsemaxConfig, build_sparsemax),
    "entmax": (EntmaxConfig, build_entmax),
    "asentmax": (ASEntmaxConfig, build_asentmax),
    "log_linear": (LogLinearConfig, build_log_linear),
    "lssa": (LSSAConfig, build_lssa),
    "lssar": (LSSARConfig, build_lssar),
    "mamba2": (Mamba2Config, Mamba2Model),
    "mamba3": (Mamba3Config, Mamba3Model),
}

# Legacy checkpoint and script names.
MODELS["squared_relu"] = MODELS["squared_relu_delta"]
MODELS["relumax_delta"] = MODELS["squared_relumax_delta"]


def get_model(name):
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; choose one of: {', '.join(MODELS)}"
        ) from None
