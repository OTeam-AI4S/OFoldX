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

r"""SE(3) bases, spherical harmonics, and CSR segment operators."""

from __future__ import annotations

from torch import Tensor, nn

from ...functions.backend import resolve_config_backend
from ...functions.equivariant import (
    SE3_NORM_EPS,
    _validate_spherical_harmonics,
    se3_basis,
    segment_softmax_csr,
    segment_sum_csr,
    spherical_harmonics_up_to,
    weighted_tensor_product,
)


class Se3Basis(nn.Module):
    r"""
    Build real SE(3) bases for edge displacement vectors.

    Args:
        max_degree: Nonnegative maximum input and output representation degree.
        use_pad_trick: Add one zero-filled column to pairwise and ``out*_fused`` bases.
        fully_fused: Include the packed ``fully_fused`` basis.
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    backend: str

    def __init__(
        self,
        max_degree: int,
        *,
        use_pad_trick: bool = False,
        fully_fused: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if isinstance(max_degree, bool) or not isinstance(max_degree, int) or max_degree < 0:
            raise ValueError(f"max_degree must be a nonnegative integer, got {max_degree!r}")
        self.max_degree = max_degree
        self.use_pad_trick = bool(use_pad_trick)
        self.fully_fused = bool(fully_fused)
        self.backend = resolve_config_backend(backend)

    def forward(self, relative_positions: Tensor) -> dict[str, Tensor]:
        r"""
        Construct pair and fused bases for edge displacement vectors.

        Args:
            relative_positions: Edge displacement vectors with shape ``(..., 3)``.

        Returns:
            Pairwise bases ``"i,j"`` and their ``out*_fused``, ``in*_fused``, and
            optional ``fully_fused`` layouts.
        """
        return se3_basis(
            relative_positions,
            self.max_degree,
            use_pad_trick=self.use_pad_trick,
            fully_fused=self.fully_fused,
            backend=self.backend,
        )


class SphericalHarmonics(nn.Module):
    r"""
    Evaluate real spherical harmonics of Cartesian vectors.

    Args:
        max_degree: Nonnegative maximum harmonic degree.
        normalize: Normalize inputs to unit length before evaluation.
        normalization: Normalization convention, one of ``"integral"``, ``"component"``, or ``"norm"``.
        eps: Clamp applied to input vector length when ``normalize`` is true.
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    backend: str

    def __init__(
        self,
        max_degree: int,
        *,
        normalize: bool = True,
        normalization: str = "integral",
        eps: float = SE3_NORM_EPS,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        _validate_spherical_harmonics(max_degree, normalization, eps)
        self.max_degree = max_degree
        self.normalize = bool(normalize)
        self.normalization = normalization
        self.eps = float(eps)
        self.backend = resolve_config_backend(backend)

    def forward(self, vectors: Tensor) -> Tensor:
        r"""
        Evaluate spherical harmonics in degree-major block layout.

        Args:
            vectors: Cartesian vectors with shape ``(..., 3)``.

        Returns:
            Harmonics with shape ``(..., (max_degree + 1) ** 2)`` ordered by degree
            ``0 .. max_degree`` and component order ``m = -l .. l`` within each block.
        """
        return spherical_harmonics_up_to(
            vectors,
            self.max_degree,
            normalize=self.normalize,
            normalization=self.normalization,
            eps=self.eps,
            backend=self.backend,
        )


class SegmentSumCsr(nn.Module):
    r"""
    Sum edge-leading values within destination-sorted CSR segments.

    Args:
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    backend: str

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)

    def forward(
        self,
        values: Tensor,
        row_offsets: Tensor,
        *,
        num_segments: int | None = None,
    ) -> Tensor:
        r"""
        Reduce one CSR edge tensor.

        Args:
            values: Edge-leading values with shape ``(E, ...)``.
            row_offsets: CSR offsets with shape ``(N + 1,)``.
            num_segments: Optional output row count including trailing empty rows.

        Returns:
            Segment sums with shape ``(N, ...)``.
        """
        return segment_sum_csr(values, row_offsets, num_segments=num_segments, backend=self.backend)


class SegmentSoftmaxCsr(nn.Module):
    r"""
    Apply a numerically stable softmax within CSR segments.

    Args:
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    backend: str

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)

    def forward(self, logits: Tensor, row_offsets: Tensor) -> Tensor:
        r"""
        Normalize one CSR edge tensor.

        Args:
            logits: Edge-leading logits with shape ``(E, ...)``.
            row_offsets: CSR offsets with shape ``(N + 1,)``.

        Returns:
            Per-segment softmax values with the same shape and dtype as ``logits``.
        """
        return segment_softmax_csr(logits, row_offsets, backend=self.backend)


class WeightedTensorProduct(nn.Module):
    r"""
    Apply edge-wise basis projection and radial channel mixing.

    Args:
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    backend: str

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)

    def forward(
        self,
        features: Tensor,
        basis: Tensor,
        radial_weights: Tensor,
    ) -> Tensor:
        r"""
        Mix representation components and learned radial channels.

        Args:
            features: Input features with shape ``(..., C_in, D_in)``.
            basis: Basis values with shape ``(..., D_in, F, D_out)``.
            radial_weights: Radial weights with shape ``(..., C_out, C_in * F)``.

        Returns:
            Output features with shape ``(..., C_out, D_out)`` with broadcast leading axes.
        """
        return weighted_tensor_product(features, basis, radial_weights, backend=self.backend)
