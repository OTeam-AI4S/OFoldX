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

r"""DiffDock score normalization and sampling on :math:`SO(3)` and the torus."""

from __future__ import annotations

import math
from functools import cache
from typing import Any

import numpy as np
import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Lazily computed SO(3) score norms
# ---------------------------------------------------------------------------

_SO3_MIN_EPS, _SO3_MAX_EPS, _SO3_N_EPS = 0.0005, 4, 2000
_SO3_X_N = 2000
_SO3_OMEGAS = np.linspace(0.0, np.pi, _SO3_X_N + 1)[1:]


@cache
def so3_score_norm_value(index: int) -> float:
    _, pdf, score = _so3_expansion_and_density(index)
    return float(np.sqrt(np.sum(score**2 * pdf, axis=0) / max(float(np.sum(pdf, axis=0)), 1e-30) / np.pi))


@cache
def so3_cdf(index: int) -> np.ndarray:
    _, pdf, _ = _so3_expansion_and_density(index)
    return pdf.cumsum() / _SO3_X_N * np.pi


def so3_quantile(eps: float, probability: float) -> float:
    r"""Return the angle in radians at the given cumulative probability on the SO(3) grid."""
    eps_index = int(_so3_eps_index(np.asarray(eps))[()])
    return float(np.interp(probability, so3_cdf(eps_index), _SO3_OMEGAS))


def so3_sample(eps: float, rng: np.random.Generator | None = None) -> float:
    r"""Sample a rotation angle in radians from the tabulated CDF."""
    uniform = (rng if rng is not None else np.random).random()
    return so3_quantile(eps, uniform)


def so3_sample_vec(eps: float, rng: np.random.Generator | None = None) -> np.ndarray:
    r"""Draw an isotropic rotation vector, sampling its direction before its angle."""
    axis = (rng if rng is not None else np.random).standard_normal(3)
    axis = axis / np.linalg.norm(axis)
    return axis * so3_sample(eps, rng)


def so3_score_vec(eps: float, vec: np.ndarray) -> np.ndarray:
    eps_index = int(_so3_eps_index(np.asarray(eps))[()])
    _, _, score = _so3_expansion_and_density(eps_index)
    angle = float(np.linalg.norm(vec))
    if angle == 0:
        return np.zeros_like(vec)
    return float(np.interp(angle, _SO3_OMEGAS, score)) * vec / angle


def so3_score_norm(eps: Tensor | np.ndarray | float) -> Tensor:
    r"""Vectorized SO(3) score-norm lookup returning a float32 tensor."""
    if isinstance(eps, Tensor):
        eps_np = eps.detach().to(device="cpu", dtype=torch.float64).numpy()
        device = eps.device
    else:
        eps_np = np.asarray(eps, dtype=np.float64)
        device = torch.device("cpu")
    indices = _so3_eps_index(eps_np.reshape(-1))
    values = np.asarray([so3_score_norm_value(int(i)) for i in indices], dtype=np.float32)
    return torch.from_numpy(values).to(device=device).reshape(eps_np.shape)


# ---------------------------------------------------------------------------
# Lazily computed torus score norms
# ---------------------------------------------------------------------------

_TORUS_X_MIN, _TORUS_X_N = 1e-5, 5000
_TORUS_SIGMA_MIN, _TORUS_SIGMA_MAX, _TORUS_SIGMA_N = 3e-3, 2.0, 5000
_TORUS_X = 10 ** np.linspace(np.log10(_TORUS_X_MIN), 0, _TORUS_X_N + 1) * np.pi
_TORUS_SIGMA = 10 ** np.linspace(np.log10(_TORUS_SIGMA_MIN), np.log10(_TORUS_SIGMA_MAX), _TORUS_SIGMA_N + 1) * np.pi


def torus_p_series(x: np.ndarray, sigma: np.ndarray, max_winding: int = 100) -> np.ndarray:
    r"""Sum unnormalized Gaussian weights over the requested windings."""
    x, sigma = np.broadcast_arrays(x, sigma)
    density = np.zeros_like(x, dtype=np.float64)
    for i in range(-max_winding, max_winding + 1):
        density += np.exp(-((x + 2 * np.pi * i) ** 2) / 2 / sigma**2)
    return density


def torus_grad_series(x: np.ndarray, sigma: np.ndarray, max_winding: int = 100) -> np.ndarray:
    r"""Return the negative angular derivative of ``torus_p_series``."""
    x, sigma = np.broadcast_arrays(x, sigma)
    negative_gradient = np.zeros_like(x, dtype=np.float64)
    for i in range(-max_winding, max_winding + 1):
        z = x + 2 * np.pi * i
        negative_gradient += z / sigma**2 * np.exp(-(z**2) / 2 / sigma**2)
    return negative_gradient


def torus_score(x: Any, sigma: Any) -> np.ndarray:
    r"""Look up the wrapped-Gaussian score on the broadcast grid of angles and scales."""
    return _torus_lookup(x, sigma, score=True)


def torus_p(x: Any, sigma: Any) -> np.ndarray:
    r"""Look up the unnormalized wrapped-Gaussian weights tabulated from ``torus_p_series``."""
    return _torus_lookup(x, sigma, score=False)


def torus_sample(sigma: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    r"""Generate wrapped-normal samples for estimating the tabulated torus score norms."""
    random_source = rng if rng is not None else np.random
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    out = sigma_arr * random_source.standard_normal(sigma_arr.shape)
    return (out + np.pi) % (2 * np.pi) - np.pi


@cache
def torus_score_norm_value(sigma_index: int) -> float:
    r"""Estimate ``mean(score(x, sigma)^2)`` with a deterministic sample."""
    rng = np.random.default_rng(100003 + int(sigma_index))
    sigma_value = float(_TORUS_SIGMA[sigma_index])
    # Estimate with 10000 wrapped-normal samples per sigma column.
    samples = torus_sample(np.full(10000, sigma_value), rng=rng)
    scores = torus_score(samples, sigma_value)
    return float(np.mean(scores**2))


def torus_score_norm(sigma: Any) -> Any:
    r"""Return the estimated squared torus score norm for mapped sigmas."""
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    if sigma_arr.ndim == 0:
        sigma_index = int(_torus_sigma_index(sigma_arr.reshape(1))[0])
        return np.float64(torus_score_norm_value(sigma_index))
    sigma_indices = _torus_sigma_index(sigma_arr)
    flat = sigma_indices.reshape(-1)
    values = np.asarray([torus_score_norm_value(int(i)) for i in flat], dtype=np.float64)
    return values.reshape(sigma_arr.shape)


def _so3_eps_index(eps: np.ndarray) -> np.ndarray:
    eps_index = (
        (np.log10(eps) - np.log10(_SO3_MIN_EPS)) / (np.log10(_SO3_MAX_EPS) - np.log10(_SO3_MIN_EPS)) * _SO3_N_EPS
    )
    return np.clip(np.around(eps_index).astype(int), a_min=0, a_max=_SO3_N_EPS - 1)


def _so3_effective_eps(index: int) -> float:
    eps_array = 10 ** np.linspace(np.log10(_SO3_MIN_EPS), np.log10(_SO3_MAX_EPS), _SO3_N_EPS)
    return float(eps_array[index])


def _so3_expansion_and_density(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute expansion, normalized density and score for one epsilon index."""
    eps = _so3_effective_eps(index)
    omega = _SO3_OMEGAS
    # Terms decay as exp(-l(l+1)eps^2/2); truncate safely for large eps.
    if eps > 0:
        terms_needed = int(math.ceil(math.sqrt(80.0) / eps)) + 8
    else:
        terms_needed = 2000
    num_terms = max(2, min(2000, terms_needed))
    degrees = np.arange(num_terms, dtype=np.float64).reshape(-1, 1)
    decay = np.exp(-degrees * (degrees + 1) * eps * eps / 2.0)
    sin_half = np.sin(omega / 2.0)
    sin_term = np.sin((degrees + 0.5) * omega)
    expansion = ((2 * degrees + 1) * decay * sin_term / sin_half).sum(0)
    pdf = expansion * (1 - np.cos(omega)) / np.pi
    hi = sin_term
    dhi = (degrees + 0.5) * np.cos((degrees + 0.5) * omega)
    lo = sin_half
    dlo = 0.5 * np.cos(omega / 2.0)
    expansion_derivative = ((2 * degrees + 1) * decay * (lo * dhi - hi * dlo) / lo**2).sum(0)
    score = expansion_derivative / expansion
    return expansion, pdf, score


def _torus_sigma_index(sigma: np.ndarray) -> np.ndarray:
    s = np.log(sigma / np.pi)
    s = (s - np.log(_TORUS_SIGMA_MIN)) / (np.log(_TORUS_SIGMA_MAX) - np.log(_TORUS_SIGMA_MIN)) * _TORUS_SIGMA_N
    return np.round(np.clip(s, 0, _TORUS_SIGMA_N)).astype(int)


def _torus_x_index(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_wrapped = (x + np.pi) % (2 * np.pi) - np.pi
    sign = np.sign(x_wrapped)
    abs_x = np.abs(x_wrapped)
    # log(0) -> -inf is clipped to index 0, matching the continuous limit.
    with np.errstate(divide="ignore"):
        x_log = np.log(abs_x / np.pi)
    angle_index = (x_log - np.log(_TORUS_X_MIN)) / (0 - np.log(_TORUS_X_MIN)) * _TORUS_X_N
    angle_index = np.round(np.clip(angle_index, 0, _TORUS_X_N)).astype(int)
    return sign, angle_index


def _torus_lookup(x: Any, sigma: Any, *, score: bool) -> np.ndarray:
    signs, angle_indices = _torus_x_index(np.asarray(x, dtype=np.float64))
    sigma_indices = _torus_sigma_index(np.asarray(sigma, dtype=np.float64))
    angle_indices, sigma_indices = np.broadcast_arrays(angle_indices, sigma_indices)
    values = np.empty(angle_indices.shape, dtype=np.float64)
    for index in np.unique(sigma_indices):
        mask = sigma_indices == index
        density, negative_score = _torus_rows(int(index))
        row = negative_score if score else density
        values[mask] = row[angle_indices[mask]]
    if score:
        values *= -signs
    return values


@cache
def _torus_rows(sigma_index: int) -> tuple[np.ndarray, np.ndarray]:
    sigma_value = float(_TORUS_SIGMA[sigma_index])
    x = _TORUS_X
    # Vectorized wrapped-Gaussian sums over the x grid for one sigma.
    density = np.zeros_like(x, dtype=np.float64)
    negative_gradient = np.zeros_like(x, dtype=np.float64)
    inverse_variance = 1.0 / (sigma_value**2)
    for i in range(-100, 101):
        z = x + 2 * np.pi * i
        e = np.exp(-(z**2) / 2.0 * inverse_variance)
        density += e
        negative_gradient += z * inverse_variance * e
    eps = np.finfo(density.dtype).eps
    return density, negative_gradient / (density + eps)
