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

r"""Backend-dispatched structural evaluation metric kernels."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_inter_residue_lddt_counts = oops_kernel("inter_residue_lddt_counts")
_oops_gdt_paths = oops_kernel("gdt_paths")
_oops_affine_gap_alignment = oops_kernel("affine_gap_alignment")
_oops_tm_fit_weights = oops_kernel("tm_fit_weights")
_oops_tm_search = oops_kernel("tm_search")

_SUPPORTED = ("oops", "eager")


def inter_residue_lddt_counts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    cutoff: float = 15.0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor] | None:
    r"""Count preserved inter-residue lDDT thresholds on OOps when supported, else return ``None``."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(predicted, reference, residue_index),
        supported=_SUPPORTED,
        public_default="eager",
        oops=_oops_inter_residue_lddt_counts,
    )
    if resolved != "oops":
        return None
    try:
        return cast(
            tuple[Tensor, Tensor],
            _oops_inter_residue_lddt_counts(
                predicted,
                reference,
                residue_index,
                cutoff=cutoff,
            ),
        )
    except OOpsUnsupportedError:
        if backend != "auto":
            raise
        return None


def gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int = 32,
    *,
    width: int = 7,
    iterations: int = 16,
    backend: str = "auto",
) -> tuple[Tensor, Tensor] | None:
    r"""Refine GDT fragment superpositions on OOps when supported, else return ``None``."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(predicted, reference, paired),
        supported=_SUPPORTED,
        public_default="eager",
        oops=_oops_gdt_paths,
    )
    if resolved != "oops":
        return None
    try:
        return cast(
            tuple[Tensor, Tensor],
            _oops_gdt_paths(predicted, reference, paired, seeds, width=width, iterations=iterations),
        )
    except OOpsUnsupportedError:
        if backend != "auto":
            raise
        return None


def tm_search_counts(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    *,
    search_cutoff: Tensor | None = None,
    backend: str = "auto",
) -> tuple[Tensor, Tensor] | None:
    r"""Run OOps TM-score fragment search or fit-weight selection when supported, else return ``None``."""
    kernel = _oops_tm_search if search_cutoff is None else _oops_tm_fit_weights
    resolved = resolve_tensor_backend(
        backend,
        tensors=(predicted, reference, paired, scale, search_cutoff),
        supported=_SUPPORTED,
        public_default="eager",
        oops=kernel,
    )
    if resolved != "oops":
        return None
    try:
        return cast(
            tuple[Tensor, Tensor],
            (
                kernel(predicted, reference, paired, scale)
                if search_cutoff is None
                else kernel(predicted, reference, paired, scale, search_cutoff)
            ),
        )
    except OOpsUnsupportedError:
        if backend != "auto":
            raise
        return None


def affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Trace the optimal monotone correspondence for a match score and gap opening penalty."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(similarity, predicted_length, reference_length),
        supported=_SUPPORTED,
        public_default="eager",
        oops=_oops_affine_gap_alignment,
    )
    if resolved == "oops":
        try:
            return cast(
                Tensor,
                _oops_affine_gap_alignment(similarity, predicted_length, reference_length, gap),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _torch_affine_gap_alignment(similarity, predicted_length, reference_length, gap)


def _torch_affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    model_count, ref_count = similarity.shape[-2:]
    cell_shape = (*similarity.shape[:-2], model_count + 1, ref_count + 1)
    matches = similarity.new_empty(cell_shape)
    gaps = similarity.new_empty(cell_shape)
    routes = torch.zeros(cell_shape, device=similarity.device, dtype=torch.uint8)
    rows = torch.arange(model_count + 1, device=similarity.device)
    matches[..., :, 0] = -float("inf")
    matches[..., 0, :] = -float("inf")
    gaps[..., :, 0] = rows.to(similarity) * gap
    gaps[..., 0, :] = torch.arange(ref_count + 1, device=similarity.device, dtype=similarity.dtype) * gap
    penalty = torch.full((), gap, device=similarity.device, dtype=similarity.dtype)

    for diagonal in range(2, model_count + ref_count + 1):
        i = rows[max(1, diagonal - ref_count) : min(model_count, diagonal - 1) + 1]
        j = diagonal - i
        previous = torch.maximum(matches[..., i - 1, j - 1], gaps[..., i - 1, j - 1])
        match = previous + similarity[..., i - 1, j - 1]
        open_left = matches[..., i, j - 1] + penalty
        open_up = matches[..., i - 1, j] + penalty
        extend_left = gaps[..., i, j - 1]
        extend_up = gaps[..., i - 1, j]
        left = torch.maximum(open_left, extend_left)
        up = torch.maximum(open_up, extend_up)
        gap_score = torch.maximum(left, up)
        gap_left = left >= up
        gap_opened = torch.where(gap_left, open_left >= extend_left, open_up >= extend_up)
        matches[..., i, j] = match
        gaps[..., i, j] = gap_score
        routes[..., i, j] = (match >= gap_score).byte() | (gap_left.byte() << 1) | (gap_opened.byte() << 2)

    steps = routes.flatten(-2)
    mapping = torch.full((*reference_length.shape, ref_count + 1), -1, dtype=torch.long, device=steps.device)
    i, j = predicted_length, reference_length
    best_state, match_state, gap_state = 0, 1, 2
    state = torch.zeros_like(i, dtype=torch.uint8)
    for _ in range(model_count + ref_count):
        route = steps.take_along_dim((i * (ref_count + 1) + j)[..., None], dim=-1).squeeze(-1)
        inside = (i > 0) & (j > 0)
        take_match = (state == match_state) | ((state == best_state) & ((route & 1) != 0))
        left = (route & 2) != 0
        slot = torch.where(inside & take_match, j, 0)
        mapping.scatter_(-1, slot[..., None], (i - 1)[..., None])
        i = i - (inside & (take_match | ~left)).to(i)
        j = j - (inside & (take_match | left)).to(j)
        state = torch.where(take_match, best_state, torch.where((route & 4) != 0, match_state, gap_state))
    return mapping[..., 1:]
