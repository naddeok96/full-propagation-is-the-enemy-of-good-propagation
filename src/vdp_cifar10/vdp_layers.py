"""Variance-only variational density propagation layers.

The layers in this file propagate only diagonal variances.  This is much more
memory efficient than carrying a full covariance matrix through a CNN, and is
sufficient for the experiment comparing full CNN propagation with propagation
through only the fully connected decision head.

Notation:
    mu  = predictive mean tensor
    var = diagonal predictive variance tensor, same shape as mu

For independent random variables X and W,
    Var[XW] = Var[X] Var[W] + Var[X] E[W]^2 + E[X]^2 Var[W].
The convolution and linear layers apply this identity to each summed input term.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class VDPModule(nn.Module):
    """Base class for VDP layers that expose a KL term."""

    def kl_divergence(self) -> Tensor:
        device = next(self.parameters()).device
        return torch.zeros((), device=device)


def _positive_variance(rho: Tensor, eps: float) -> Tensor:
    """Softplus reparameterization for strictly positive variances."""

    return F.softplus(rho) + eps


def _normal_kl_to_zero_mean_prior(mu: Tensor, var: Tensor, prior_var: float) -> Tensor:
    """KL[N(mu, var) || N(0, prior_var)] for diagonal Gaussian factors."""

    prior_var_t = torch.as_tensor(prior_var, dtype=mu.dtype, device=mu.device)
    return 0.5 * (torch.log(prior_var_t / var) + (var + mu.pow(2)) / prior_var_t - 1.0).sum()


class VDPConv2d(VDPModule):
    """2-D convolution that propagates a mean and diagonal variance.

    Weight and bias are Gaussian with learnable means and diagonal variances.
    The input can be deterministic by passing ``var=None``; internally that is
    treated as a zero variance tensor.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int, int],
        stride: int | Tuple[int, int] = 1,
        padding: int | Tuple[int, int] = 0,
        dilation: int | Tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_std: float = 1.0,
        rho_init: float = -8.0,
        var_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.prior_var = float(prior_std) ** 2
        self.var_eps = var_eps

        weight_shape = (out_channels, in_channels // groups, kernel_size[0], kernel_size[1])
        self.weight_mu = nn.Parameter(torch.empty(weight_shape))
        self.weight_rho = nn.Parameter(torch.empty(weight_shape))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_channels))
            self.bias_rho = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_rho", None)
        self.reset_parameters(rho_init)

    @property
    def weight_var(self) -> Tensor:
        return _positive_variance(self.weight_rho, self.var_eps)

    @property
    def bias_var(self) -> Optional[Tensor]:
        if self.bias_rho is None:
            return None
        return _positive_variance(self.bias_rho, self.var_eps)

    def reset_parameters(self, rho_init: float = -8.0) -> None:
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))
        nn.init.constant_(self.weight_rho, rho_init)
        if self.bias_mu is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_mu)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias_mu, -bound, bound)
            nn.init.constant_(self.bias_rho, rho_init)

    def forward(self, mu: Tensor, var: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if var is None:
            var = torch.zeros_like(mu)
        weight_var = self.weight_var
        mu_out = F.conv2d(
            mu,
            self.weight_mu,
            self.bias_mu,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        # Var[sum_i X_i W_i] with independent diagonal X_i, W_i.
        var_from_input = F.conv2d(
            var,
            self.weight_mu.pow(2),
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        var_from_weights = F.conv2d(
            mu.pow(2),
            weight_var,
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        var_cross = F.conv2d(
            var,
            weight_var,
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        var_out = var_from_input + var_from_weights + var_cross
        b_var = self.bias_var
        if b_var is not None:
            var_out = var_out + b_var.view(1, -1, 1, 1)
        return mu_out, var_out.clamp_min(self.var_eps)

    def kl_divergence(self) -> Tensor:
        kl = _normal_kl_to_zero_mean_prior(self.weight_mu, self.weight_var, self.prior_var)
        if self.bias_mu is not None and self.bias_var is not None:
            kl = kl + _normal_kl_to_zero_mean_prior(self.bias_mu, self.bias_var, self.prior_var)
        return kl


class VDPLinear(VDPModule):
    """Fully connected layer that propagates a mean and diagonal variance."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        prior_std: float = 1.0,
        rho_init: float = -8.0,
        var_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_var = float(prior_std) ** 2
        self.var_eps = var_eps
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_rho = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_rho", None)
        self.reset_parameters(rho_init)

    @property
    def weight_var(self) -> Tensor:
        return _positive_variance(self.weight_rho, self.var_eps)

    @property
    def bias_var(self) -> Optional[Tensor]:
        if self.bias_rho is None:
            return None
        return _positive_variance(self.bias_rho, self.var_eps)

    def reset_parameters(self, rho_init: float = -8.0) -> None:
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))
        nn.init.constant_(self.weight_rho, rho_init)
        if self.bias_mu is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_mu)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias_mu, -bound, bound)
            nn.init.constant_(self.bias_rho, rho_init)

    def forward(self, mu: Tensor, var: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if var is None:
            var = torch.zeros_like(mu)
        weight_var = self.weight_var
        mu_out = F.linear(mu, self.weight_mu, self.bias_mu)
        var_out = (
            F.linear(var, self.weight_mu.pow(2), None)
            + F.linear(mu.pow(2), weight_var, None)
            + F.linear(var, weight_var, None)
        )
        b_var = self.bias_var
        if b_var is not None:
            var_out = var_out + b_var
        return mu_out, var_out.clamp_min(self.var_eps)

    def kl_divergence(self) -> Tensor:
        kl = _normal_kl_to_zero_mean_prior(self.weight_mu, self.weight_var, self.prior_var)
        if self.bias_mu is not None and self.bias_var is not None:
            kl = kl + _normal_kl_to_zero_mean_prior(self.bias_mu, self.bias_var, self.prior_var)
        return kl


class VDPActivation(nn.Module):
    """First-order propagation through an elementwise activation."""

    def __init__(self, fn: Callable[[Tensor], Tensor], derivative: Callable[[Tensor], Tensor]) -> None:
        super().__init__()
        self.fn = fn
        self.derivative = derivative

    def forward(self, mu: Tensor, var: Tensor) -> Tuple[Tensor, Tensor]:
        mu_out = self.fn(mu)
        deriv = self.derivative(mu)
        return mu_out, (var * deriv.pow(2)).clamp_min(0.0)


class VDPELU(VDPActivation):
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        super().__init__(lambda x: F.elu(x, alpha=alpha), self._derivative)

    def _derivative(self, x: Tensor) -> Tensor:
        return torch.where(x > 0, torch.ones_like(x), self.alpha * torch.exp(x))


class VDPReLU(VDPActivation):
    def __init__(self) -> None:
        super().__init__(F.relu, lambda x: (x > 0).to(x.dtype))


class VDPMaxPool2d(nn.Module):
    """MaxPool that keeps the variance at the location selected by mean pooling."""

    def __init__(
        self,
        kernel_size: int | Tuple[int, int],
        stride: Optional[int | Tuple[int, int]] = None,
        padding: int | Tuple[int, int] = 0,
        dilation: int | Tuple[int, int] = 1,
        ceil_mode: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode

    def forward(self, mu: Tensor, var: Tensor) -> Tuple[Tensor, Tensor]:
        mu_out, indices = F.max_pool2d(
            mu,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
            return_indices=True,
        )
        n, c, _, _ = mu.shape
        var_flat = var.reshape(n, c, -1)
        var_out = torch.gather(var_flat, dim=2, index=indices.reshape(n, c, -1)).reshape_as(mu_out)
        return mu_out, var_out.clamp_min(0.0)


class VDPFlatten(nn.Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, mu: Tensor, var: Tensor) -> Tuple[Tensor, Tensor]:
        return torch.flatten(mu, self.start_dim, self.end_dim), torch.flatten(var, self.start_dim, self.end_dim)


class VDPDropout(nn.Module):
    """Dropout for mean/variance tensors.

    This uses the same Bernoulli mask for the mean and variance.  The default
    models in this repository do not use dropout; the class is here for quick
    ablations.
    """

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, mu: Tensor, var: Tensor) -> Tuple[Tensor, Tensor]:
        if not self.training or self.p == 0.0:
            return mu, var
        keep = 1.0 - self.p
        mask = torch.empty_like(mu).bernoulli_(keep) / keep
        return mu * mask, var * mask.pow(2)


class VDPSoftmax(nn.Module):
    """Softmax mean plus diagonal first-order variance approximation."""

    def __init__(self, dim: int = 1, var_eps: float = 1e-8) -> None:
        super().__init__()
        self.dim = dim
        self.var_eps = var_eps

    def forward(self, logits_mu: Tensor, logits_var: Tensor) -> Tuple[Tensor, Tensor]:
        probs = F.softmax(logits_mu, dim=self.dim)
        # With independent logit dimensions, Var[p_i] ~= sum_j J_ij^2 Var[f_j].
        # J_ij = p_i (delta_ij - p_j)
        p2v_sum = (probs.pow(2) * logits_var).sum(dim=self.dim, keepdim=True)
        prob_var = probs.pow(2) * (
            (1.0 - probs).pow(2) * logits_var + (p2v_sum - probs.pow(2) * logits_var)
        )
        return probs, prob_var.clamp_min(self.var_eps)


def module_kl_divergence(module: nn.Module) -> Tensor:
    """Sum KL divergence exposed by all VDP submodules."""

    device = next(module.parameters()).device
    kl = torch.zeros((), device=device)
    for submodule in module.modules():
        if submodule is module:
            continue
        if isinstance(submodule, VDPModule):
            kl = kl + submodule.kl_divergence()
    return kl
