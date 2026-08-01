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

r"""Backend-dispatched smooth atom lDDT loss."""

from __future__ import annotations

from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_smooth_lddt = oops_kernel("smooth_lddt_loss")
_OOPS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def oops_smooth_lddt_loss_with_counts(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    target_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    dtype: torch.dtype,
    backend: str,
) -> tuple[Tensor, Tensor] | None:
    r"""Run OOps smooth-lDDT when supported, returning ``None`` when ``"auto"`` or ``"eager"`` selects PyTorch."""
    batch_size, num_samples, num_atoms, _ = predicted_coordinates.shape
    operands = (predicted_coordinates, target_coordinates, target_mask, atom_is_nucleotide)
    layout = tuple(
        (operand.batch_first, operand.ragged_dims) if isinstance(operand, NestedTensor) else None
        for operand in operands
    )
    dense = layout == (None, None, None, None)
    packed = layout == ((True, (1,)), (True, (1,)), (True, (0,)), (True, (0,)))
    supported: tuple[str, ...] = ("oops", "eager")
    if backend == "auto" and (
        predicted_coordinates.dtype not in _OOPS_DTYPES
        or target_coordinates.dtype not in _OOPS_DTYPES
        or batch_size == 0
        or not (dense or packed)
    ):
        supported = ("eager",)
    provider = resolve_tensor_backend(
        backend,
        tensors=operands,
        supported=supported,
        public_default="eager",
        oops=_oops_smooth_lddt,
    )
    if provider != "oops":
        return None
    try:
        value, weight = cast(
            tuple[Tensor, Tensor],
            _oops_smooth_lddt(
                predicted_coordinates.flatten(0, 1) if dense else predicted_coordinates,
                target_coordinates.flatten(0, 1) if dense else target_coordinates,
                atom_is_nucleotide.bool(),
                target_mask.bool(),
                nucleic_acid_cutoff=nucleic_acid_cutoff,
                other_cutoff=other_cutoff,
                multiplicity=num_samples if dense else 1,
                reduction="none",
                return_pair_counts=True,
            ),
        )
    except OOpsUnsupportedError:
        if backend != "auto":
            raise
        return None
    counts = weight.reshape(batch_size, num_samples).to(torch.long)
    losses = value.reshape(batch_size, num_samples).to(dtype)
    return torch.where(counts > 0, losses, losses.new_full((), float("nan"))), counts
