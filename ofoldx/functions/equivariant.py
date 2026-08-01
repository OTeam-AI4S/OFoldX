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

r"""Real spherical harmonics, Clebsch-Gordan coefficients and tensor-product operations."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, cast

import torch
from torch import Tensor

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_backend, resolve_tensor_backend

_oops_clebsch_gordan = oops_kernel("clebsch_gordan")
_oops_se3_basis = oops_kernel("se3_basis")
_oops_segment_softmax_csr = oops_kernel("segment_softmax_csr")
_oops_segment_sum_csr = oops_kernel("segment_sum_csr")
_oops_spherical_harmonics = oops_kernel("spherical_harmonics")
_oops_tensor_product = oops_kernel("tensor_product")
_oops_weighted_tensor_product = oops_kernel("weighted_tensor_product")

_LOW_PRECISION_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_BACKENDS = ("oops", "eager")
_SH_NORMALIZATIONS = ("integral", "component", "norm")
SE3_NORM_EPS = 1e-12
_TENSOR_PRODUCT_MODES = ("uvw", "uvu", "uvv", "uuw", "uuu", "uvuv")
_TENSOR_PRODUCT_NORMALIZATIONS = ("component", "norm", "none")


def spherical_harmonics_up_to(
    vectors: Tensor,
    max_degree: int,
    *,
    normalize: bool = True,
    normalization: str = "integral",
    eps: float = SE3_NORM_EPS,
    backend: str = "auto",
) -> Tensor:
    r"""
    Evaluate real spherical harmonics of Cartesian vectors.

    Args:
        vectors: Cartesian vectors with shape ``(..., 3)``.
        max_degree: Nonnegative maximum harmonic degree.
        normalize: Normalize inputs to unit length before evaluation.
        normalization: Normalization convention, one of ``"integral"``, ``"component"``, or ``"norm"``.
        eps: Clamp applied to input vector length when ``normalize`` is true.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Harmonics with shape ``(..., (max_degree + 1) ** 2)`` ordered by degree
        ``0 .. max_degree`` and component order ``m = -l .. l`` within each block.
    """
    _validate_spherical_harmonics(max_degree, normalization, eps)
    if vectors.ndim == 0 or vectors.shape[-1] != 3:
        raise ValueError("vectors must have shape (..., 3)")
    if not vectors.is_floating_point():
        raise TypeError(f"vectors must be floating point, got {vectors.dtype}")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(vectors,),
        supported=_SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_spherical_harmonics,
    )
    if resolved == "oops":
        try:
            return cast(
                Tensor,
                _oops_spherical_harmonics(
                    vectors,
                    max_degree=max_degree,
                    normalize=normalize,
                    normalization=normalization,
                    eps=float(eps),
                ),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _spherical_harmonics(
        vectors,
        max_degree,
        normalize=bool(normalize),
        normalization=normalization,
        eps=float(eps),
    )


def spherical_harmonics(
    degrees: int | Sequence[int],
    vectors: Tensor,
    normalize: bool = True,
    normalization: str = "integral",
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Select harmonic blocks by degree, in order and with repetitions. An integer selects one degree."""
    selected = [degrees] if isinstance(degrees, int) else list(degrees)
    if not selected:
        return vectors.new_zeros(*vectors.shape[:-1], 0)
    if any(degree < 0 for degree in selected):
        raise ValueError("harmonic degrees must be nonnegative")
    max_degree = max(selected)
    harmonics = spherical_harmonics_up_to(
        vectors, max_degree, normalize=normalize, normalization=normalization, backend=backend
    )
    if selected == list(range(max_degree + 1)):
        return harmonics
    return torch.cat([harmonics[..., degree**2 : (degree + 1) ** 2] for degree in selected], dim=-1)


def clebsch_gordan(
    degree_in1: int,
    degree_in2: int,
    degree_out: int,
    *,
    parity: tuple[int, int, int] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return normalized real Clebsch-Gordan coefficients.

    Args:
        degree_in1: Nonnegative degree of the first operand.
        degree_in2: Nonnegative degree of the second operand.
        degree_out: Nonnegative degree of the output.
        parity: Optional inversion parities ``(p1, p2, p3)``, each ``+1`` or ``-1``.
        dtype: Floating output dtype. Defaults to the PyTorch default floating dtype.
        device: Optional output device.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Coefficients with shape ``(2 * degree_in1 + 1, 2 * degree_in2 + 1, 2 * degree_out + 1)``.
    """
    degrees = (degree_in1, degree_in2, degree_out)
    if not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in degrees):
        raise ValueError("Clebsch-Gordan degrees must be nonnegative integers")
    if not abs(degree_in1 - degree_in2) <= degree_out <= degree_in1 + degree_in2:
        raise ValueError(f"invalid Clebsch-Gordan degrees {(degree_in1, degree_in2, degree_out)}")
    if parity is not None and (len(parity) != 3 or any(sign not in (-1, 1) for sign in parity)):
        raise ValueError("parity must contain three signs, each +1 or -1")
    if dtype is not None and not dtype.is_floating_point:
        raise TypeError("clebsch_gordan requires a floating dtype")
    resolved = resolve_backend(
        backend, supported=_SUPPORTED_BACKENDS, public_default="eager", oops=_oops_clebsch_gordan
    )
    output_dtype = torch.get_default_dtype() if dtype is None else dtype
    if resolved == "oops":
        return cast(
            Tensor,
            _oops_clebsch_gordan(
                degree_in1,
                degree_in2,
                degree_out,
                parity=parity,
                dtype=output_dtype,
                device=device,
            ),
        )
    if parity is not None and parity[0] * parity[1] != parity[2]:
        return torch.zeros(
            (2 * degree_in1 + 1, 2 * degree_in2 + 1, 2 * degree_out + 1),
            dtype=output_dtype,
            device=device,
        )
    tensor = _clebsch_gordan_tensor(degree_in1, degree_in2, degree_out)
    return tensor.to(dtype=output_dtype, device=device, copy=True)


def tensor_product(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None = None,
    normalization: str = "component",
    backend: str = "auto",
) -> Tensor:
    r"""
    Couple two blocks of real irreducible representations along one path.

    Args:
        left: First input with shape ``(..., U, I)``.
        right: Second input with shape ``(..., V, J)``.
        coefficients: Coupling block with shape ``(I, J, K)``.
        connection_mode: Channel contraction, one of ``"uvw"``, ``"uvu"``, ``"uvv"``,
            ``"uuw"``, ``"uuu"``, or ``"uvuv"``.
        weights: Optional path weights with trailing channel shape matching the mode.
        normalization: Representation normalization, one of ``"component"``, ``"norm"``, or ``"none"``.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Coupled features shaped ``(..., channels, K)``.
    """
    if connection_mode not in _TENSOR_PRODUCT_MODES:
        raise ValueError(f"unknown connection mode {connection_mode!r}")
    if normalization not in _TENSOR_PRODUCT_NORMALIZATIONS:
        raise ValueError(f"unknown tensor product normalization {normalization!r}")
    operands = (left, right, coefficients) if weights is None else (left, right, coefficients, weights)
    resolved = resolve_tensor_backend(
        backend,
        tensors=operands,
        supported=_SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_tensor_product,
    )
    if resolved == "oops":
        try:
            return cast(
                Tensor,
                _oops_tensor_product(
                    left,
                    right,
                    coefficients,
                    connection_mode=connection_mode,
                    weights=weights,
                    normalization=normalization,
                ),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _tensor_product(
        left,
        right,
        coefficients,
        connection_mode=connection_mode,
        weights=weights,
        normalization=normalization,
    )


def se3_basis(
    relative_positions: Tensor,
    max_degree: int,
    *,
    use_pad_trick: bool = False,
    fully_fused: bool = False,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""Build pairwise and fused real SE(3) bases for input displacements of shape ``(..., 3)``."""
    if isinstance(max_degree, bool) or not isinstance(max_degree, int) or max_degree < 0:
        raise ValueError(f"max_degree must be a nonnegative integer, got {max_degree!r}")
    if relative_positions.ndim == 0 or relative_positions.shape[-1] != 3:
        raise ValueError("relative_positions must have shape (..., 3)")
    if not relative_positions.is_floating_point():
        raise TypeError(f"relative_positions must be floating point, got {relative_positions.dtype}")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(relative_positions,),
        supported=_SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_se3_basis,
    )
    if resolved == "oops":
        try:
            return cast(
                dict[str, Tensor],
                _oops_se3_basis(
                    relative_positions, max_degree=max_degree, use_pad_trick=use_pad_trick, fully_fused=fully_fused
                ),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    with torch.autocast(device_type=relative_positions.device.type, enabled=False):
        return _se3_basis_impl(
            relative_positions,
            max_degree,
            use_pad_trick=use_pad_trick,
            fully_fused=fully_fused,
        )


def segment_sum_csr(
    values: Tensor,
    row_offsets: Tensor,
    *,
    num_segments: int | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""Sum edge-leading values in CSR segments, optionally padding trailing empty segments."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(values, row_offsets),
        supported=_SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_segment_sum_csr,
    )
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_segment_sum_csr(values, row_offsets, num_segments=num_segments))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    num_inferred_segments = row_offsets.shape[0] - 1
    num_output_segments = num_inferred_segments if num_segments is None else num_segments
    work = values.float() if values.device.type == "cpu" and values.dtype in _LOW_PRECISION_DTYPES else values
    reduced = torch.segment_reduce(work, reduce="sum", offsets=row_offsets, axis=0).to(values.dtype)
    if num_output_segments == num_inferred_segments:
        return reduced
    trailing = reduced.new_zeros((num_output_segments - num_inferred_segments, *values.shape[1:]))
    return torch.cat((reduced, trailing), dim=0)


def segment_softmax_csr(logits: Tensor, row_offsets: Tensor, *, backend: str = "auto") -> Tensor:
    r"""Normalize edge-leading logits independently within each CSR segment."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(logits, row_offsets),
        supported=_SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_segment_softmax_csr,
    )
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_segment_softmax_csr(logits, row_offsets))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    num_segments = row_offsets.shape[0] - 1
    work = logits.float() if logits.dtype in _LOW_PRECISION_DTYPES else logits
    lengths = row_offsets[1:] - row_offsets[:-1]
    segment_ids = torch.repeat_interleave(
        torch.arange(num_segments, device=logits.device, dtype=torch.long),
        lengths,
        output_size=logits.shape[0],
    )
    maxima = torch.segment_reduce(work, reduce="max", offsets=row_offsets, axis=0)
    shifted = work - maxima.index_select(0, segment_ids)
    exponentials = shifted.exp()
    denominators = torch.segment_reduce(exponentials, reduce="sum", offsets=row_offsets, axis=0)
    output = exponentials / denominators.index_select(0, segment_ids)
    return output.to(dtype=logits.dtype) if output.dtype != logits.dtype else output


def weighted_tensor_product(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Project representation components through a basis and contract the radial channels."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(features, basis, radial_weights),
        supported=_SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_weighted_tensor_product,
    )
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_weighted_tensor_product(features, basis, radial_weights))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _weighted_tensor_product(features, basis, radial_weights)


def _weighted_tensor_product(features: Tensor, basis: Tensor, radial_weights: Tensor) -> Tensor:
    input_size, input_representation_size = features.shape[-2:]
    num_basis, output_representation_size = basis.shape[-2:]
    basis_view = basis.reshape(*basis.shape[:-3], input_representation_size, num_basis * output_representation_size)
    projected = torch.matmul(features, basis_view)
    projected = projected.reshape(
        *projected.shape[:-2],
        input_size * num_basis,
        output_representation_size,
    )
    return torch.matmul(radial_weights, projected)


def _se3_basis_impl(
    relative_positions: Tensor,
    max_degree: int,
    *,
    use_pad_trick: bool = False,
    fully_fused: bool = False,
) -> dict[str, Tensor]:
    output_dtype = relative_positions.dtype
    work_dtype = torch.promote_types(output_dtype, torch.float32)
    work = relative_positions.to(dtype=work_dtype)
    leading = relative_positions.shape[:-1]
    harmonics = _spherical_harmonics(
        work,
        2 * max_degree,
        normalize=True,
        normalization="integral",
        eps=SE3_NORM_EPS,
    )
    harmonic_blocks = [
        harmonics[..., degree * degree : (degree + 1) * (degree + 1)] for degree in range(2 * max_degree + 1)
    ]
    basis: dict[str, Tensor] = {}
    for incoming in range(max_degree + 1):
        for outgoing in range(max_degree + 1):
            factors = []
            for harmonic_degree in range(abs(incoming - outgoing), incoming + outgoing + 1):
                coupling = _clebsch_gordan_tensor(harmonic_degree, incoming, outgoing).to(
                    device=work.device,
                    dtype=work_dtype,
                )
                term = torch.matmul(
                    harmonic_blocks[harmonic_degree],
                    coupling.reshape(2 * harmonic_degree + 1, -1),
                )
                factors.append(term.reshape(*leading, 2 * incoming + 1, 2 * outgoing + 1))
            pair = torch.stack(factors, dim=-2)
            if use_pad_trick:
                pair = torch.cat(
                    (
                        pair,
                        pair.new_zeros((*leading, 2 * incoming + 1, len(factors), 1)),
                    ),
                    dim=-1,
                )
            basis[f"{incoming},{outgoing}"] = pair

    width = (max_degree + 1) ** 2
    out_fused: dict[int, Tensor] = {}
    for outgoing in range(max_degree + 1):
        columns = 2 * outgoing + 1 + int(use_pad_trick)
        bands = []
        for incoming in range(max_degree + 1):
            band = basis[f"{incoming},{outgoing}"]
            frequencies = band.shape[-2]
            offset = incoming * incoming
            prefix = band.new_zeros((*leading, offset, frequencies, columns))
            suffix = band.new_zeros((*leading, width - offset - (2 * incoming + 1), frequencies, columns))
            bands.append(torch.cat((prefix, band, suffix), dim=-3))
        out_fused[outgoing] = torch.cat(bands, dim=-2)
        basis[f"out{outgoing}_fused"] = out_fused[outgoing]

    for incoming in range(max_degree + 1):
        bands = []
        for outgoing in range(max_degree + 1):
            band = basis[f"{incoming},{outgoing}"][..., : 2 * outgoing + 1]
            frequencies = band.shape[-2]
            offset = outgoing * outgoing
            prefix = band.new_zeros((*leading, 2 * incoming + 1, frequencies, offset))
            suffix = band.new_zeros((*leading, 2 * incoming + 1, frequencies, width - offset - (2 * outgoing + 1)))
            bands.append(torch.cat((prefix, band, suffix), dim=-1))
        basis[f"in{incoming}_fused"] = torch.cat(bands, dim=-2)

    if fully_fused:
        bands = []
        for outgoing in range(max_degree + 1):
            band = out_fused[outgoing][..., : 2 * outgoing + 1]
            frequencies = band.shape[-2]
            offset = outgoing * outgoing
            prefix = band.new_zeros((*leading, width, frequencies, offset))
            suffix = band.new_zeros((*leading, width, frequencies, width - offset - (2 * outgoing + 1)))
            bands.append(torch.cat((prefix, band, suffix), dim=-1))
        basis["fully_fused"] = torch.cat(bands, dim=-2)

    if output_dtype == work_dtype:
        return basis
    return {key: value.to(dtype=output_dtype) for key, value in basis.items()}


def _validate_spherical_harmonics(max_degree: int, normalization: str, eps: float) -> None:
    if isinstance(max_degree, bool) or not isinstance(max_degree, int) or max_degree < 0:
        raise ValueError(f"max_degree must be a nonnegative integer, got {max_degree!r}")
    if normalization not in _SH_NORMALIZATIONS:
        raise ValueError(f"unknown spherical harmonic normalization: {normalization!r}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be a finite nonnegative scalar, got {eps!r}")


def _spherical_harmonics(
    vectors: Tensor,
    max_degree: int,
    *,
    normalize: bool,
    normalization: str,
    eps: float,
) -> Tensor:
    output_dtype = vectors.dtype
    work_dtype = torch.promote_types(output_dtype, torch.float32)
    work = vectors.to(dtype=work_dtype)
    x, y, z = work.unbind(dim=-1)
    if normalize:
        length = torch.linalg.vector_norm(work, dim=-1).clamp_min(eps)
        x, y, z = x / length, y / length, z / length
    radius_squared = x * x + y * y + z * z
    initial = torch.full_like(x, 0.28209479177387814) + x * 0.0
    real_values = [[initial] * (max_degree + 1) for _ in range(max_degree + 1)]
    imag_values = [[initial] * (max_degree + 1) for _ in range(max_degree + 1)]
    diagonal_real = initial
    diagonal_imag = torch.zeros_like(initial)
    for order in range(max_degree + 1):
        if order > 0:
            scale = math.sqrt(3.0) if order == 1 else math.sqrt((2.0 * order + 1.0) / (2.0 * order))
            diagonal_real, diagonal_imag = (
                scale * (z * diagonal_real - x * diagonal_imag),
                scale * (x * diagonal_real + z * diagonal_imag),
            )
        current_real, current_imag = diagonal_real, diagonal_imag
        previous_real = torch.zeros_like(initial)
        previous_imag = torch.zeros_like(initial)
        for degree in range(order, max_degree + 1):
            real_values[degree][order] = current_real
            imag_values[degree][order] = current_imag
            if degree == max_degree:
                break
            next_degree = degree + 1
            twice_degree = 2.0 * next_degree
            first = next_degree - order
            second = next_degree + order
            denominator = first * second
            scale = twice_degree + 1.0
            linear = math.sqrt(scale * (twice_degree - 1.0) / denominator)
            quadratic = (
                math.sqrt(scale * (first - 1.0) * (second - 1.0) / ((twice_degree - 3.0) * denominator))
                if first > 1
                else 0.0
            )
            next_real = linear * y * current_real - quadratic * radius_squared * previous_real
            next_imag = linear * y * current_imag - quadratic * radius_squared * previous_imag
            previous_real, previous_imag = current_real, current_imag
            current_real, current_imag = next_real, next_imag

    if normalization == "component":
        scale = math.sqrt(4.0 * math.pi)
        blocks = [scale * torch.stack(entries, dim=-1) for entries in _harmonic_block_entries(real_values, imag_values)]
    elif normalization == "norm":
        blocks = [
            math.sqrt(4.0 * math.pi / (2.0 * degree + 1.0)) * torch.stack(entries, dim=-1)
            for degree, entries in enumerate(_harmonic_block_entries(real_values, imag_values))
        ]
    else:
        blocks = [torch.stack(entries, dim=-1) for entries in _harmonic_block_entries(real_values, imag_values)]
    output = torch.cat(blocks, dim=-1)
    return output.to(dtype=output_dtype) if output.dtype != output_dtype else output


def _harmonic_block_entries(
    real_values: list[list[Tensor]],
    imag_values: list[list[Tensor]],
) -> list[list[Tensor]]:
    max_degree = len(real_values) - 1
    return [
        [imag_values[degree][order] for order in range(degree, 0, -1)]
        + [real_values[degree][order] for order in range(degree + 1)]
        for degree in range(max_degree + 1)
    ]


def _change_basis_real_to_complex(degree: int) -> Tensor:
    q = torch.zeros((2 * degree + 1, 2 * degree + 1), dtype=torch.complex128)
    for m in range(-degree, 0):
        q[degree + m, degree + abs(m)] = 1 / 2**0.5
        q[degree + m, degree - abs(m)] = cast(Any, -1j / 2**0.5)
    q[degree, degree] = 1
    for m in range(1, degree + 1):
        q[degree + m, degree + abs(m)] = (-1) ** m / 2**0.5
        q[degree + m, degree - abs(m)] = 1j * (-1) ** m / 2**0.5
    return (-1j) ** degree * q


def _su2_clebsch_gordan_coeff(
    idx1: tuple[float, float],
    idx2: tuple[float, float],
    idx3: tuple[float, float],
) -> float:
    j1, m1 = idx1
    j2, m2 = idx2
    j3, m3 = idx3
    if m3 != m1 + m2:
        return 0.0
    vmin = int(max([-j1 + j2 + m3, -j1 + m1, 0]))
    vmax = int(min([j2 + j3 + m1, j3 - j1 + j2, j3 + m3]))

    def f(n: float) -> int:
        assert n == round(n)
        return math.factorial(round(n))

    prefactor = (2.0 * j3 + 1.0) * Fraction(
        f(j3 + j1 - j2) * f(j3 - j1 + j2) * f(j1 + j2 - j3) * f(j3 + m3) * f(j3 - m3),
        f(j1 + j2 + j3 + 1) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2),
    )
    total = 0
    for v in range(vmin, vmax + 1):
        total += (-1) ** int(v + j2 + m2) * Fraction(
            f(j2 + j3 + m1 - v) * f(j1 - m1 + v),
            f(v) * f(j3 - j1 + j2 - v) * f(j3 + m3 - v) * f(v + j1 - j2 - m3),
        )
    return (prefactor**0.5) * total


def _su2_clebsch_gordan(degree_in1: int, degree_in2: int, degree_out: int) -> Tensor:
    matrix = torch.zeros((2 * degree_in1 + 1, 2 * degree_in2 + 1, 2 * degree_out + 1), dtype=torch.float64)
    for m1 in range(-degree_in1, degree_in1 + 1):
        for m2 in range(-degree_in2, degree_in2 + 1):
            if abs(m1 + m2) <= degree_out:
                matrix[degree_in1 + m1, degree_in2 + m2, degree_out + m1 + m2] = _su2_clebsch_gordan_coeff(
                    (degree_in1, m1), (degree_in2, m2), (degree_out, m1 + m2)
                )
    return matrix


@functools.lru_cache(maxsize=None)
def _clebsch_gordan_tensor(degree_in1: int, degree_in2: int, degree_out: int) -> Tensor:
    with torch.inference_mode(False):
        q1 = _change_basis_real_to_complex(degree_in1)
        q2 = _change_basis_real_to_complex(degree_in2)
        q3 = _change_basis_real_to_complex(degree_out)
        c = _su2_clebsch_gordan(degree_in1, degree_in2, degree_out).to(dtype=torch.complex128)
        c = torch.einsum("ij,kl,mn,ikn->jlm", q1, q2, torch.conj(q3.T), c)
        c = torch.real(c)
        return c / torch.linalg.vector_norm(c)


def _tensor_product(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None,
    normalization: str,
) -> Tensor:
    if left.ndim < 2 or right.ndim < 2 or coefficients.ndim != 3:
        raise ValueError("tensor_product requires left(..., U, I), right(..., V, J) and coefficients(I, J, K)")
    first_channels, first_size = left.shape[-2:]
    right_channels, right_size = right.shape[-2:]
    if coefficients.shape[:2] != (first_size, right_size):
        raise ValueError("coefficient axes must match the input representations")
    if connection_mode == "uvw":
        if weights is None:
            raise ValueError("uvw requires weights")
        if weights.ndim < 3 or tuple(weights.shape[-3:-1]) != (first_channels, right_channels):
            raise ValueError("uvw weight channels must match inputs")
    elif connection_mode in ("uvu", "uvv", "uvuv"):
        if weights is not None and (weights.ndim < 2 or tuple(weights.shape[-2:]) != (first_channels, right_channels)):
            raise ValueError(f"{connection_mode} weight channels must match inputs")
    elif connection_mode in ("uuw", "uuu"):
        if first_channels != right_channels:
            raise ValueError(f"{connection_mode} requires equal input channel counts")
        if connection_mode == "uuu":
            if weights is not None and (weights.ndim < 1 or weights.shape[-1] != first_channels):
                raise ValueError("uuu weight channels must match inputs")
        elif weights is not None and (weights.ndim < 2 or weights.shape[-2] != first_channels):
            raise ValueError("uuw weight channels must match inputs")
    if normalization == "component":
        scale = math.sqrt(coefficients.shape[-1])
    elif normalization == "norm":
        scale = math.sqrt(first_size * right_size)
    else:
        scale = 1.0
    if scale != 1.0:
        coefficients = coefficients * scale
    if connection_mode in ("uvw", "uvuv"):
        basis = torch.einsum("...vj,ijk->...ivk", right, coefficients)
        if connection_mode == "uvw" and weights is not None:
            return _weighted_tensor_product(left, basis, weights.movedim(-1, -3).flatten(-2))
        output = torch.einsum("...ui,...ivk->...uvk", left, basis)
        if weights is not None:
            output = output * weights.unsqueeze(-1)
        return output.flatten(-3, -2)
    if connection_mode == "uvu":
        right = right.sum(-2, keepdim=True) if weights is None else weights @ right
    elif connection_mode == "uvv":
        left = left.sum(-2, keepdim=True) if weights is None else weights.mT @ left
    products = left.unsqueeze(-1) * right.unsqueeze(-2)
    output = products.flatten(-2) @ coefficients.flatten(0, 1)
    if connection_mode == "uuw":
        return output.sum(-2, keepdim=True) if weights is None else weights.mT @ output
    if connection_mode == "uuu" and weights is not None:
        return output * weights.unsqueeze(-1)
    return output
