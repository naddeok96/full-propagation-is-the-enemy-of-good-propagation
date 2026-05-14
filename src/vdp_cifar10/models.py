"""CNN model definitions for the CIFAR-10 VDP experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .constants import CIFAR10_MEAN, CIFAR10_STD
from .vdp_layers import (
    VDPConv2d,
    VDPELU,
    VDPReLU,
    VDPFlatten,
    VDPLinear,
    VDPMaxPool2d,
    VDPSoftmax,
    module_kl_divergence,
)

ModelType = Literal["regular", "vdp_full", "vdp_head"]


@dataclass(frozen=True)
class ModelConfig:
    """Shared architecture parameters."""

    num_classes: int = 10
    input_channels: int = 3
    conv_channels: tuple[int, ...] = (32, 32, 64, 64, 128, 128)
    head_hidden_dim: int = 256
    activation: str = "elu"
    normalize_inputs: bool = True
    prior_std: float = 1.0
    rho_init: float = -8.0
    var_eps: float = 1e-8

    @property
    def flat_dim(self) -> int:
        # CIFAR-10 is 32x32. Three 2x2 pools after conv blocks: 32 -> 16 -> 8 -> 4.
        return self.conv_channels[-1] * 4 * 4


def _as_config(**kwargs) -> ModelConfig:
    valid = {field.name for field in ModelConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in kwargs.items() if k in valid and v is not None}
    if "conv_channels" in filtered and not isinstance(filtered["conv_channels"], tuple):
        filtered["conv_channels"] = tuple(filtered["conv_channels"])
    return ModelConfig(**filtered)


class InputNormalize(nn.Module):
    """Normalize [0, 1] CIFAR images inside the model.

    Keeping normalization inside the model makes FGSM attacks easy to express in
    pixel space, while training still uses standard CIFAR-10 mean/std scaling.
    """

    def __init__(self, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        self.register_buffer("mean", torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR10_STD).view(1, 3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled:
            return x
        return (x - self.mean) / self.std


class DeterministicConvStem(nn.Module):
    """Six-convolution CIFAR stem: 32,32,64,64,128,128 with pool after pairs."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        channels = [cfg.input_channels, *cfg.conv_channels]
        layers: List[nn.Module] = []
        for i, (in_ch, out_ch) in enumerate(zip(channels[:-1], channels[1:])):
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True))
            layers.append(nn.ELU(inplace=True) if cfg.activation == "elu" else nn.ReLU(inplace=True))
            if i in {1, 3, 5}:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class VDPConvStem(nn.Module):
    """VDP version of the six-convolution CIFAR stem."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        channels = [cfg.input_channels, *cfg.conv_channels]
        layers: List[nn.Module] = []
        for i, (in_ch, out_ch) in enumerate(zip(channels[:-1], channels[1:])):
            layers.append(
                VDPConv2d(
                    in_ch,
                    out_ch,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    prior_std=cfg.prior_std,
                    rho_init=cfg.rho_init,
                    var_eps=cfg.var_eps,
                )
            )
            layers.append(VDPELU() if cfg.activation == "elu" else VDPReLU())
            if i in {1, 3, 5}:
                layers.append(VDPMaxPool2d(kernel_size=2, stride=2))
        self.layers = nn.ModuleList(layers)

    def forward(self, mu: Tensor, var: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        if var is None:
            var = torch.zeros_like(mu)
        for layer in self.layers:
            if isinstance(layer, VDPConv2d):
                mu, var = layer(mu, var)
            else:
                mu, var = layer(mu, var)
        return mu, var


class DeterministicHead(nn.Module):
    """Fully connected decision head used by the regular CNN."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(cfg.flat_dim, cfg.head_hidden_dim),
            nn.ELU(inplace=True) if cfg.activation == "elu" else nn.ReLU(inplace=True),
            nn.Linear(cfg.head_hidden_dim, cfg.num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class VDPHead(nn.Module):
    """Variance-only VDP fully connected decision head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.flatten = VDPFlatten()
        self.fc1 = VDPLinear(
            cfg.flat_dim,
            cfg.head_hidden_dim,
            prior_std=cfg.prior_std,
            rho_init=cfg.rho_init,
            var_eps=cfg.var_eps,
        )
        self.act1 = VDPELU() if cfg.activation == "elu" else VDPReLU()
        self.fc_out = VDPLinear(
            cfg.head_hidden_dim,
            cfg.num_classes,
            prior_std=cfg.prior_std,
            rho_init=cfg.rho_init,
            var_eps=cfg.var_eps,
        )

    def forward(self, mu: Tensor, var: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        if var is None:
            var = torch.zeros_like(mu)
        mu, var = self.flatten(mu, var)
        mu, var = self.fc1(mu, var)
        mu, var = self.act1(mu, var)
        mu, var = self.fc_out(mu, var)
        return mu, var


class RegularCNN(nn.Module):
    """Deterministic CNN baseline."""

    model_type: ModelType = "regular"

    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.normalize = InputNormalize(self.cfg.normalize_inputs)
        self.features = DeterministicConvStem(self.cfg)
        self.head = DeterministicHead(self.cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = self.normalize(x)
        features = self.features(x)
        return self.head(features)


class VDPFullCNN(nn.Module):
    """All convolutional and fully connected layers are variance-only VDP layers."""

    model_type: ModelType = "vdp_full"

    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.normalize = InputNormalize(self.cfg.normalize_inputs)
        self.features = VDPConvStem(self.cfg)
        self.head = VDPHead(self.cfg)
        self.softmax = VDPSoftmax(var_eps=self.cfg.var_eps)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        x = self.normalize(x)
        mu, var = self.features(x, None)
        logits, logit_var = self.head(mu, var)
        probs, prob_var = self.softmax(logits, logit_var)
        return {
            "logits": logits,
            "logit_var": logit_var,
            "probs": probs,
            "prob_var": prob_var,
        }

    def kl_divergence(self) -> Tensor:
        return module_kl_divergence(self)


class VDPHeadOnlyCNN(nn.Module):
    """Deterministic convolutional stem with a variance-only VDP decision head."""

    model_type: ModelType = "vdp_head"

    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.normalize = InputNormalize(self.cfg.normalize_inputs)
        self.features = DeterministicConvStem(self.cfg)
        self.head = VDPHead(self.cfg)
        self.softmax = VDPSoftmax(var_eps=self.cfg.var_eps)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        x = self.normalize(x)
        features = self.features(x)
        feature_var = torch.zeros_like(features)
        logits, logit_var = self.head(features, feature_var)
        probs, prob_var = self.softmax(logits, logit_var)
        return {
            "logits": logits,
            "logit_var": logit_var,
            "probs": probs,
            "prob_var": prob_var,
        }

    def kl_divergence(self) -> Tensor:
        return module_kl_divergence(self)


def build_model(model_type: ModelType, **kwargs) -> nn.Module:
    """Factory for the three experiment models."""

    cfg = _as_config(**kwargs)
    if model_type == "regular":
        return RegularCNN(cfg)
    if model_type == "vdp_full":
        return VDPFullCNN(cfg)
    if model_type == "vdp_head":
        return VDPHeadOnlyCNN(cfg)
    raise ValueError(f"Unknown model_type={model_type!r}; expected regular, vdp_full, or vdp_head")


def is_vdp_model(model: nn.Module) -> bool:
    return hasattr(model, "kl_divergence") and callable(getattr(model, "kl_divergence"))


def logits_from_output(output: Tensor | Dict[str, Tensor]) -> Tensor:
    if isinstance(output, dict):
        return output["logits"]
    return output


def probs_from_output(output: Tensor | Dict[str, Tensor]) -> Tensor:
    if isinstance(output, dict):
        return output["probs"]
    return F.softmax(output, dim=1)


def model_config_to_dict(cfg: ModelConfig) -> dict:
    data = cfg.__dict__.copy()
    data["conv_channels"] = list(data["conv_channels"])
    return data
