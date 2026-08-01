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

r"""Backend dispatch for LayerNorm."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ..functions.backend import resolve_config_backend
from ..functions.normalization import layer_norm


class LayerNorm(nn.LayerNorm):
    r"""
    Layer normalization with a selectable backend.

    Parameter layout and normalized dimensions match [`torch.nn.LayerNorm`][torch.nn.LayerNorm].
    The default backend preserves the input dtype under autocast and when normalizing half-precision
    activations with float32 affine parameters.

    Args:
        normalized_shape: Sizes of the trailing dimensions to normalize.
        eps: Value added to the variance for numerical stability.
        elementwise_affine: Whether to learn per-element affine parameters.
        bias: Whether to learn an additive bias when affine parameters are enabled.
        device: Device of newly created parameters.
        dtype: Dtype of newly created parameters.
        backend: Backend used for normalization.
    """

    backend: str

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            normalized_shape,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.backend = resolve_config_backend(backend)

    def forward(self, input: Tensor) -> Tensor:
        r"""
        Normalize the configured trailing dimensions.

        Args:
            input: Tensor whose trailing dimensions match ``normalized_shape``.

        Returns:
            A normalized tensor with the same shape as ``input``.
        """
        return layer_norm(
            input,
            self.normalized_shape,
            self.weight,
            self.bias,
            self.eps,
            backend=self.backend,
        )
