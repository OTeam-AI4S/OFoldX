# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Pure-PyTorch DiffDock score normalization and sampling on :math:`SO(3)` and the torus."""

from __future__ import annotations

import math
from functools import cache

import torch
from torch import Tensor

_SO3_MIN_EPS, _SO3_MAX_EPS, _SO3_N_EPS = 0.0005, 4.0, 2000
_SO3_X_N = 2000
_SO3_ANALYTIC_THRESHOLD = 0.005
_SO3_LOG_MIN = math.log(_SO3_MIN_EPS)
_SO3_INV_SPAN = _SO3_N_EPS / (math.log(_SO3_MAX_EPS) - _SO3_LOG_MIN)
SO3_SCORE_NORM_BINS = _SO3_N_EPS

_TORUS_X_MIN, _TORUS_X_N = 1e-5, 5000
_TORUS_SIGMA_MIN, _TORUS_SIGMA_MAX, _TORUS_SIGMA_N = 3e-3, 2.0, 5000
_TORUS_LOG_MIN = math.log(_TORUS_SIGMA_MIN * math.pi)
_TORUS_INV_SPAN = _TORUS_SIGMA_N / (math.log(_TORUS_SIGMA_MAX) - math.log(_TORUS_SIGMA_MIN))
TORUS_SCORE_NORM_BINS = _TORUS_SIGMA_N + 1


# ---------------------------------------------------------------------------
# SO(3) score norms and sampling
# ---------------------------------------------------------------------------


@cache
def build_so3_score_norms() -> Tensor:
    r"""Build the SO(3) score-norm lookup table in vectorized PyTorch without small-eps NaNs."""
    omega = _so3_omegas()
    eps_arr = torch.logspace(math.log10(_SO3_MIN_EPS), math.log10(_SO3_MAX_EPS), _SO3_N_EPS, dtype=torch.float64)
    out = (math.sqrt(3.0 / math.pi) / eps_arr).to(dtype=torch.float32)
    mask = eps_arr >= _SO3_ANALYTIC_THRESHOLD
    eps_sel = eps_arr[mask]
    degrees = torch.arange(2000, dtype=torch.float64)
    terms = (torch.ceil(math.sqrt(80.0) / eps_sel).to(dtype=torch.long) + 8).clamp(2, 2000)
    outer = torch.outer(degrees + 0.5, omega)
    sin_half = torch.sin(omega / 2.0)
    cos_half = 0.5 * torch.cos(omega / 2.0)
    sin_term = torch.sin(outer)
    sin_over_half = sin_term / sin_half
    d_sin_over_half = ((degrees[:, None] + 0.5) * torch.cos(outer) * sin_half - sin_term * cos_half) / (sin_half**2)
    exponent = -0.5 * (degrees * (degrees + 1.0))[:, None] * (eps_sel**2)[None, :]
    active = degrees[:, None] < terms[None, :]
    weights = torch.where(active, (2.0 * degrees[:, None] + 1.0) * torch.exp(torch.where(active, exponent, 0.0)), 0.0)
    expansion = weights.T @ sin_over_half
    dexpansion = weights.T @ d_sin_over_half
    pdf = expansion * ((1.0 - torch.cos(omega)) / math.pi)
    valid = expansion > 1e-300
    score = torch.where(valid, dexpansion / torch.where(valid, expansion, 1.0), 0.0)
    safe_pdf = torch.where(valid, pdf, 0.0)
    num = torch.sum((score**2) * safe_pdf, dim=1).clamp_min(0.0)
    den = torch.sum(safe_pdf, dim=1).clamp_min(1e-30)
    out[mask] = torch.sqrt(num / den / math.pi).to(dtype=torch.float32)
    return out


def lookup_so3_score_norm(eps: Tensor, table: Tensor) -> Tensor:
    r"""Index a precomputed SO(3) score-norm buffer using pure tensor ops."""
    scaled = (torch.log(eps.detach().to(dtype=torch.float64)) - _SO3_LOG_MIN) * _SO3_INV_SPAN
    indices = torch.round(scaled).clamp(0, _SO3_N_EPS - 1).to(dtype=torch.long)
    return table[indices]


@cache
def so3_score_norm_value(index: int) -> float:
    return float(build_so3_score_norms()[index].item())


@cache
def so3_cdf(index: int) -> Tensor:
    _, pdf, _ = _so3_expansion_and_density(index)
    return pdf.cumsum(dim=0) / _SO3_X_N * math.pi


def so3_quantile(eps: float, probability: float) -> float:
    r"""Return the angle in radians at the given cumulative probability on the SO(3) grid."""
    eps_index = int(_so3_eps_index(torch.tensor(eps, dtype=torch.float64)).item())
    value = _interp_1d(torch.tensor(probability, dtype=torch.float64), so3_cdf(eps_index), _so3_omegas())
    return float(value.item())


def so3_sample(eps: float, generator: torch.Generator | None = None) -> float:
    r"""Sample a rotation angle in radians from the tabulated CDF."""
    if generator is None:
        uniform = float(torch.rand((), dtype=torch.float64).item())
    else:
        uniform = float(torch.rand((), device=generator.device, dtype=torch.float64, generator=generator).item())
    return so3_quantile(eps, uniform)


def so3_sample_vec(
    eps: float,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Draw an isotropic rotation vector, sampling its direction before its angle."""
    target_device = torch.device("cpu") if device is None else device
    rand_device = target_device if generator is None else generator.device
    axis = torch.randn(3, device=rand_device, dtype=torch.float64, generator=generator)
    axis = axis / torch.linalg.vector_norm(axis)
    angle = so3_sample(eps, generator=generator)
    return (axis * angle).to(device=target_device, dtype=dtype)


def so3_score_vec(eps: float, vec: Tensor) -> Tensor:
    eps_index = int(_so3_eps_index(torch.tensor(eps, dtype=torch.float64)).item())
    _, _, score = _so3_expansion_and_density(eps_index)
    vec64 = vec.detach().to(device="cpu", dtype=torch.float64)
    angle = float(torch.linalg.vector_norm(vec64).item())
    if angle == 0.0:
        return torch.zeros_like(vec)
    scale = float(_interp_1d(torch.tensor(angle, dtype=torch.float64), _so3_omegas(), score).item())
    return (scale * vec64 / angle).to(device=vec.device, dtype=vec.dtype)


def so3_score_norm(eps: Tensor | float) -> Tensor:
    r"""Vectorized SO(3) score-norm lookup returning a float32 tensor."""
    tensor = eps if isinstance(eps, Tensor) else torch.as_tensor(eps, dtype=torch.float64)
    return lookup_so3_score_norm(tensor, build_so3_score_norms().to(device=tensor.device))


# ---------------------------------------------------------------------------
# Torus score norms and sampling
# ---------------------------------------------------------------------------


@cache
def build_torus_score_norms() -> Tensor:
    r"""Build the deterministic wrapped-Gaussian squared torus score-norm lookup table in pure PyTorch."""
    tor_x = _torus_x_grid()
    tor_sigma = _torus_sigma_grid()
    count = _TORUS_SIGMA_N + 1
    out = torch.empty(count, dtype=torch.float32)
    f_eps = torch.finfo(torch.float64).eps
    gen = torch.Generator(device="cpu").manual_seed(100003)
    std_normals = torch.randn((count, 10000), generator=gen, dtype=torch.float64)
    chunk = 128
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        sig = tor_sigma[start:end]
        max_w = min(100, int(math.ceil(10.0 * float(sig[-1]) / (2.0 * math.pi))) + 1)
        windings = (2.0 * math.pi * torch.arange(-max_w, max_w + 1, dtype=torch.float64))[:, None, None]
        z = tor_x[None, None, :] + windings
        inv_var = (1.0 / (sig**2))[None, :, None]
        e = torch.exp(-0.5 * (z**2) * inv_var)
        density = e.sum(dim=0)
        neg_grad = ((z * inv_var) * e).sum(dim=0)
        neg_score_rows = neg_grad / (density + f_eps)
        samples = torch.remainder(sig[:, None] * std_normals[start:end] + math.pi, 2.0 * math.pi) - math.pi
        signs, ang_idx = _torus_x_index(samples)
        gathered = neg_score_rows.gather(1, ang_idx) * (-signs)
        out[start:end] = (gathered**2).mean(dim=1).to(dtype=torch.float32)
    return out


def lookup_torus_score_norm(sigma: Tensor, table: Tensor) -> Tensor:
    r"""Index a precomputed torus score-norm buffer using pure tensor ops."""
    scaled = (torch.log(sigma.detach().to(dtype=torch.float64)) - _TORUS_LOG_MIN) * _TORUS_INV_SPAN
    indices = torch.round(scaled).clamp(0, _TORUS_SIGMA_N).to(dtype=torch.long)
    return table[indices]


def torus_p_series(x: Tensor, sigma: Tensor, max_winding: int = 100) -> Tensor:
    r"""Sum unnormalized Gaussian weights over the requested windings."""
    x, sigma = torch.broadcast_tensors(x.to(dtype=torch.float64), sigma.to(dtype=torch.float64))
    density = torch.zeros_like(x)
    for i in range(-max_winding, max_winding + 1):
        density = density + torch.exp(-((x + 2.0 * math.pi * i) ** 2) / (2.0 * sigma**2))
    return density


def torus_grad_series(x: Tensor, sigma: Tensor, max_winding: int = 100) -> Tensor:
    r"""Return the negative angular derivative of ``torus_p_series``."""
    x, sigma = torch.broadcast_tensors(x.to(dtype=torch.float64), sigma.to(dtype=torch.float64))
    negative_gradient = torch.zeros_like(x)
    for i in range(-max_winding, max_winding + 1):
        z = x + 2.0 * math.pi * i
        negative_gradient = negative_gradient + z / (sigma**2) * torch.exp(-(z**2) / (2.0 * sigma**2))
    return negative_gradient


def torus_score(x: Tensor | float, sigma: Tensor | float) -> Tensor:
    r"""Look up the wrapped-Gaussian score on the broadcast grid of angles and scales."""
    return _torus_lookup(x, sigma, score=True)


def torus_p(x: Tensor | float, sigma: Tensor | float) -> Tensor:
    r"""Look up the unnormalized wrapped-Gaussian weights tabulated from ``torus_p_series``."""
    return _torus_lookup(x, sigma, score=False)


def torus_sample(sigma: Tensor, generator: torch.Generator | None = None) -> Tensor:
    r"""Generate wrapped-normal samples on the torus."""
    work = sigma.to(dtype=torch.float64)
    rand_device = work.device if generator is None else generator.device
    noise = torch.randn(work.shape, device=rand_device, dtype=torch.float64, generator=generator).to(work.device)
    out = work * noise
    return torch.remainder(out + math.pi, 2.0 * math.pi) - math.pi


@cache
def torus_score_norm_value(sigma_index: int) -> float:
    r"""Return the deterministic wrapped-Gaussian squared score norm for one sigma bin."""
    return float(build_torus_score_norms()[sigma_index].item())


def torus_score_norm(sigma: Tensor | float) -> Tensor:
    r"""Return the estimated squared torus score norm for mapped sigmas."""
    tensor = sigma if isinstance(sigma, Tensor) else torch.as_tensor(sigma, dtype=torch.float64)
    return lookup_torus_score_norm(tensor, build_torus_score_norms().to(device=tensor.device))


# ---------------------------------------------------------------------------
# Internal pure-PyTorch helpers
# ---------------------------------------------------------------------------


@cache
def _so3_omegas() -> Tensor:
    return torch.linspace(0.0, math.pi, _SO3_X_N + 1, dtype=torch.float64)[1:]


@cache
def _so3_eps_grid() -> Tensor:
    return torch.logspace(math.log10(_SO3_MIN_EPS), math.log10(_SO3_MAX_EPS), _SO3_N_EPS, dtype=torch.float64)


def _so3_eps_index(eps: Tensor) -> Tensor:
    scaled = (
        (torch.log10(eps.to(dtype=torch.float64)) - math.log10(_SO3_MIN_EPS))
        / (math.log10(_SO3_MAX_EPS) - math.log10(_SO3_MIN_EPS))
        * _SO3_N_EPS
    )
    return torch.round(scaled).clamp(0, _SO3_N_EPS - 1).to(dtype=torch.long)


def _so3_expansion_and_density(index: int) -> tuple[Tensor, Tensor, Tensor]:
    eps = float(_so3_eps_grid()[index].item())
    omega = _so3_omegas()
    terms = max(2, min(2000, int(math.ceil(math.sqrt(80.0) / eps)) + 8)) if eps > 0 else 2000
    degrees = torch.arange(terms, dtype=torch.float64).unsqueeze(1)
    decay = torch.exp(-degrees * (degrees + 1.0) * (eps * eps) / 2.0)
    sin_half = torch.sin(omega / 2.0)
    cos_half = 0.5 * torch.cos(omega / 2.0)
    sin_term = torch.sin((degrees + 0.5) * omega)
    dhi = (degrees + 0.5) * torch.cos((degrees + 0.5) * omega)
    expansion = ((2.0 * degrees + 1.0) * decay * sin_term / sin_half).sum(dim=0)
    pdf = expansion * (1.0 - torch.cos(omega)) / math.pi
    dexpansion = ((2.0 * degrees + 1.0) * decay * (sin_half * dhi - sin_term * cos_half) / (sin_half**2)).sum(dim=0)
    valid = expansion > 1e-300
    score = torch.where(valid, dexpansion / torch.where(valid, expansion, 1.0), 0.0)
    return expansion, pdf, score


def _interp_1d(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    r"""Linearly interpolate ``(xp, fp)`` at ``x`` with endpoint clamping."""
    indices = torch.searchsorted(xp, x, right=True).clamp(1, xp.numel() - 1)
    x0, x1 = xp[indices - 1], xp[indices]
    y0, y1 = fp[indices - 1], fp[indices]
    t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return y0 + t * (y1 - y0)


@cache
def _torus_x_grid() -> Tensor:
    return (10.0 ** torch.linspace(math.log10(_TORUS_X_MIN), 0.0, _TORUS_X_N + 1, dtype=torch.float64)) * math.pi


@cache
def _torus_sigma_grid() -> Tensor:
    return (
        10.0
        ** torch.linspace(
            math.log10(_TORUS_SIGMA_MIN),
            math.log10(_TORUS_SIGMA_MAX),
            _TORUS_SIGMA_N + 1,
            dtype=torch.float64,
        )
    ) * math.pi


def _torus_sigma_index(sigma: Tensor) -> Tensor:
    scaled = (
        (torch.log(sigma.to(dtype=torch.float64) / math.pi) - math.log(_TORUS_SIGMA_MIN))
        / (math.log(_TORUS_SIGMA_MAX) - math.log(_TORUS_SIGMA_MIN))
        * _TORUS_SIGMA_N
    )
    return torch.round(scaled).clamp(0, _TORUS_SIGMA_N).to(dtype=torch.long)


def _torus_x_index(x: Tensor) -> tuple[Tensor, Tensor]:
    wrapped = torch.remainder(x.to(dtype=torch.float64) + math.pi, 2.0 * math.pi) - math.pi
    signs = torch.sign(wrapped)
    abs_x = wrapped.abs()
    x_log = torch.where(abs_x > 0, torch.log(abs_x / math.pi), -math.inf)
    scaled = (x_log - math.log(_TORUS_X_MIN)) / (0.0 - math.log(_TORUS_X_MIN)) * _TORUS_X_N
    indices = torch.round(scaled).clamp(0, _TORUS_X_N).to(dtype=torch.long)
    return signs, indices


def _torus_lookup(x: Tensor | float, sigma: Tensor | float, *, score: bool) -> Tensor:
    x_tensor = x if isinstance(x, Tensor) else torch.as_tensor(x, dtype=torch.float64)
    s_tensor = sigma if isinstance(sigma, Tensor) else torch.as_tensor(sigma, dtype=torch.float64)
    device = x_tensor.device
    signs, angle_indices = _torus_x_index(x_tensor.detach().to(device="cpu", dtype=torch.float64))
    sigma_indices = _torus_sigma_index(s_tensor.detach().to(device="cpu", dtype=torch.float64))
    angle_indices, sigma_indices, signs = torch.broadcast_tensors(angle_indices, sigma_indices, signs)
    if angle_indices.numel() == 0:
        return torch.empty(angle_indices.shape, dtype=torch.float64, device=device)
    tor_x = _torus_x_grid()
    f_eps = torch.finfo(torch.float64).eps
    unique_sigma, inverse = torch.unique(sigma_indices.reshape(-1), return_inverse=True)
    sig_vals = _torus_sigma_grid()[unique_sigma]
    max_w = min(100, int(math.ceil(10.0 * float(sig_vals.max().item()) / (2.0 * math.pi))) + 1)
    windings = (2.0 * math.pi * torch.arange(-max_w, max_w + 1, dtype=torch.float64))[:, None, None]
    flat_x = tor_x[angle_indices.reshape(-1)]
    flat_s = sig_vals[inverse]
    z = flat_x[None, :] + windings.squeeze(2)
    inv_var = (1.0 / (flat_s**2))[None, :]
    e = torch.exp(-0.5 * (z**2) * inv_var)
    density = e.sum(dim=0)
    if not score:
        return density.reshape(angle_indices.shape).to(device=device)
    neg_grad = ((z * inv_var) * e).sum(dim=0)
    values = -signs.reshape(-1) * (neg_grad / (density + f_eps))
    return values.reshape(angle_indices.shape).to(device=device)
