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

r"""Normalized linear projection of canonical features with checkpoint-defined feature moments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...errors import RequestRef, fail

_FP32_MOMENT_BUFFERS: tuple[str, ...] = ("feature_sum", "feature_gram", "feature_origin")


class NormalizedFeatureProjection(nn.Linear):
    r"""
    Normalize and project canonical features with checkpoint-defined feature moments.

    Parameters and initialization of ``weight`` and ``bias`` are identical to
    [`nn.Linear`][torch.nn.Linear]. The leading columns are ordinary features; for the trailing
    columns, buffers store the column sums, Gram matrix and common origin of the feature basis used
    by normalization so the same moments and affine projection are evaluated directly on the
    canonical axis.

    Args:
        input_size: Total width of the canonical input.
        output_size: Output width of the affine projection.
        feature_size: Width of the trailing feature block with checkpoint-defined moments.
        bias: Whether to learn an output bias.
        eps: Stability term added to the variance before taking the inverse square root.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.embedding import NormalizedFeatureProjection
        >>> layer = NormalizedFeatureProjection(10, 6, feature_size=4)
        >>> layer(torch.randn(2, 5, 10)).shape
        torch.Size([2, 5, 6])
    """

    feature_sum: Tensor
    feature_gram: Tensor
    feature_origin: Tensor
    normalization_width: Tensor

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        feature_size: int,
        bias: bool = True,
        eps: float = 1e-5,
    ) -> None:
        if not 0 < feature_size <= input_size:
            fail("value_invalid", RequestRef("feature_size", str(feature_size)), input_size=input_size)
        super().__init__(input_size, output_size, bias=bias)
        self.prefix_size = input_size - feature_size
        self.eps = eps
        device = self.weight.device
        self.register_buffer("feature_sum", torch.ones(feature_size, device=device))
        self.register_buffer("feature_gram", torch.eye(feature_size, device=device))
        self.register_buffer("feature_origin", torch.ones(feature_size, device=device))
        self.register_buffer("normalization_width", torch.tensor(input_size, dtype=torch.int64, device=device))

    def forward(self, input: Tensor) -> Tensor:
        r"""
        Normalize and project canonical input features.

        Args:
            input: Input features with shape ``[..., input_size]``.

        Returns:
            Normalized affine projection with shape ``[..., output_size]``.
        """
        dtype = torch.float64 if input.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=input.device.type, enabled=False):
            prefix, tail = input.to(dtype=dtype).split((self.prefix_size, self.feature_sum.shape[0]), dim=-1)
            feature_sum = (tail * self.feature_sum.to(dtype)).sum(dim=-1, keepdim=True)
            mean = (prefix.sum(dim=-1, keepdim=True) + feature_sum) / self.normalization_width
            prefix = prefix - mean
            tail = tail - mean * self.feature_origin.to(dtype)
            tail_square = (tail * (tail @ self.feature_gram.to(dtype))).sum(dim=-1, keepdim=True).clamp_min(0)
            variance = (prefix.square().sum(dim=-1, keepdim=True) + tail_square) / self.normalization_width
            normalized = torch.cat((prefix, tail), dim=-1) * torch.rsqrt(variance + self.eps)
        if torch.is_autocast_enabled(input.device.type):
            return super().forward(normalized.to(input.dtype))
        projection_dtype = torch.promote_types(input.dtype, self.weight.dtype)
        bias = None if self.bias is None else self.bias.to(projection_dtype)
        return F.linear(normalized.to(projection_dtype), self.weight.to(projection_dtype), bias)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        for name in _FP32_MOMENT_BUFFERS:
            current = getattr(self, name, None)
            if current is not None and current.is_floating_point() and current.element_size() < 4:
                setattr(self, name, current.to(dtype=torch.float32))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> NormalizedFeatureProjection:
        preserved = {name: getattr(self, name, None) for name in _FP32_MOMENT_BUFFERS}
        result = cast(NormalizedFeatureProjection, super()._apply(fn, recurse=recurse))
        for name, old in preserved.items():
            if old is None:
                continue
            current = getattr(self, name)
            if current.is_floating_point() and current.element_size() < 4:
                restored = (
                    current.to(dtype=torch.float32)
                    if old.is_meta
                    else old.to(device=current.device, dtype=torch.float32)
                )
                setattr(self, name, restored)
        return result
